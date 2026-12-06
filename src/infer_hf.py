"""Run one model with several prompting strategies using Hugging Face transformers.

vLLM's attention kernels need more GPU shared memory than a T4 has for Gemma 3
(head size 256), so inference uses transformers with PyTorch SDPA attention.

    python src/infer_hf.py --model mamay --strategies cot,pot --split val
    python src/infer_hf.py --model gemma --model-path /kaggle/input/... --split test --shard 0/2

Greedy decoding. One JSONL per strategy in $HW4_RESULTS/raw/:
<model>__<strategy>__<split>[__<tag>][__shard<i>of<n>].jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    MAX_TOKENS,
    MODELS,
    RESULTS,
    STRATEGIES,
    SUBMISSION_MODELS,
    build_prompt,
    get_split,
    load_test,
    pick_shots,
    predict,
)

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
# Weight budget per GPU when a model is split over GPUs. Without a cap, the first
# GPU is filled with layers and has no room left for the KV cache during generation.
WEIGHT_BUDGET_PER_GPU = "9GiB"


@dataclass
class RunConfig:
    model: str
    model_path: str
    strategies: list[str]
    split: str
    dtype: str
    split_over_gpus: bool
    batch_size: int
    limit: int
    tag: str
    shard_index: int
    shard_count: int
    adapter: str

    @property
    def file_suffix(self) -> str:
        suffix = f"__{self.tag}" if self.tag else ""
        if self.shard_count > 1:
            suffix += f"__shard{self.shard_index}of{self.shard_count}"
        return suffix


@dataclass
class GenerationStats:
    seconds: float
    new_tokens: int
    hit_max_tokens: int


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--model-path", default=None, help="local path; default is the HF id")
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--split-over-gpus", action="store_true", help="spread layers over all visible GPUs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="first N rows only")
    parser.add_argument("--tag", default="")
    parser.add_argument("--adapter", default="", help="LoRA adapter directory to merge into the base model")
    parser.add_argument("--shard", default="0/1", help="i/n: run the i-th of n equal parts of the rows")
    args = parser.parse_args()
    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    return RunConfig(
        model=args.model,
        model_path=args.model_path or MODELS[args.model],
        strategies=args.strategies.split(","),
        split=args.split,
        dtype=args.dtype,
        split_over_gpus=args.split_over_gpus,
        batch_size=args.batch_size,
        limit=args.limit,
        tag=args.tag,
        adapter=args.adapter,
        shard_index=shard_index,
        shard_count=shard_count,
    )


def select_rows(config: RunConfig) -> pd.DataFrame:
    if config.split == "test" and config.model not in SUBMISSION_MODELS:
        raise SystemExit(f"{config.model} is a teacher: competition rules forbid it from answering test problems")
    _, validation = get_split()
    rows = validation if config.split == "val" else load_test()
    if config.limit:
        rows = rows.head(config.limit)
    return rows.iloc[config.shard_index :: config.shard_count].reset_index(drop=True)


def device_placement(config: RunConfig) -> dict:
    """Either the whole model on one GPU, or its layers spread evenly over all GPUs."""
    if not config.split_over_gpus:
        return {"device_map": "cuda:0"}
    budget = {gpu: WEIGHT_BUDGET_PER_GPU for gpu in range(torch.cuda.device_count())}
    return {"device_map": "auto", "max_memory": budget}


def load_model(config: RunConfig):
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    tokenizer.padding_side = "left"  # decoder-only batching pads on the left
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        dtype=DTYPES[config.dtype],
        attn_implementation="sdpa",
        **device_placement(config),
    )
    if config.adapter:
        model = merge_adapter(model, config.adapter)
    model.eval()
    return model, tokenizer


def merge_adapter(model, adapter_dir: str):
    """Fold the LoRA weights into the base model so generation runs at full speed."""
    from peft import PeftModel

    print(f"merging adapter {adapter_dir}", flush=True)
    return PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()


def build_chat_texts(tokenizer, strategy: str, rows: pd.DataFrame) -> list[str]:
    """Prompts wrapped in the model's chat template; few-shot examples come from the pool only."""
    pool, _ = get_split()
    texts = []
    for row in rows.itertuples():
        shots = pick_shots(pool, row) if "fewshot" in strategy else None
        messages = [{"role": "user", "content": build_prompt(strategy, row, shots)}]
        texts.append(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
    return texts


def stop_token_ids(tokenizer) -> list[int]:
    """Gemma ends a reply with <end_of_turn>, not only with the tokenizer's eos."""
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")}
    return sorted(token_id for token_id in ids if token_id is not None)


@torch.inference_mode()
def generate_batch(model, tokenizer, texts: list[str], max_new_tokens: int) -> tuple[list[str], int, int]:
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    inputs = inputs.to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=stop_token_ids(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
    )
    new_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    replies = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    new_tokens = int((new_ids != tokenizer.pad_token_id).sum())
    hit_max = int((new_ids[:, -1] != tokenizer.pad_token_id).sum())
    return replies, new_tokens, hit_max


def generate_all(model, tokenizer, texts: list[str], max_new_tokens: int, batch_size: int):
    """Generate in batches of similar prompt length; return replies in input order."""
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    replies = [""] * len(texts)
    stats = GenerationStats(seconds=0.0, new_tokens=0, hit_max_tokens=0)
    started = time.time()
    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        batch_texts = [texts[index] for index in batch_indices]
        batch_replies, new_tokens, hit_max = generate_batch(model, tokenizer, batch_texts, max_new_tokens)
        for index, reply in zip(batch_indices, batch_replies):
            replies[index] = reply
        stats.new_tokens += new_tokens
        stats.hit_max_tokens += hit_max
        print(f"    batch {start // batch_size + 1}: {start + len(batch_indices)}/{len(texts)} "
              f"in {time.time() - started:.0f}s", flush=True)
    stats.seconds = time.time() - started
    return replies, stats


def score_replies(strategy: str, rows: pd.DataFrame, replies: list[str], split: str) -> list[dict]:
    with ThreadPoolExecutor(8) as executor:
        predictions = list(executor.map(predict, [strategy] * len(rows), replies, rows.statement))
    records = []
    for row, reply, (prediction, status) in zip(rows.itertuples(), replies, predictions):
        record = {"id": row.id, "skill": row.skill, "pred": prediction, "status": status, "output": reply}
        if split == "val":
            record["gold"] = row.answer
            record["correct"] = prediction == row.answer
        records.append(record)
    return records


def save_records(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def report(config: RunConfig, strategy: str, records: list[dict], stats: GenerationStats) -> None:
    empty = sum(not record["output"].strip() for record in records)
    accuracy = ""
    if config.split == "val":
        accuracy = f"acc {sum(record['correct'] for record in records) / len(records):.4f}"
    print(
        f"[{config.model}] {strategy:12s} {config.split} n={len(records)} {accuracy}  "
        f"{stats.seconds:.0f}s  {stats.new_tokens / max(stats.seconds, 1):.0f} tok/s  "
        f"hit_max_tokens={stats.hit_max_tokens}  empty={empty}",
        flush=True,
    )


def run_strategy(config: RunConfig, strategy: str, model, tokenizer, rows: pd.DataFrame) -> None:
    texts = build_chat_texts(tokenizer, strategy, rows)
    replies, stats = generate_all(model, tokenizer, texts, MAX_TOKENS[strategy], config.batch_size)
    records = score_replies(strategy, rows, replies, config.split)
    save_records(records, RESULTS / "raw" / f"{config.model}__{strategy}__{config.split}{config.file_suffix}.jsonl")
    report(config, strategy, records, stats)


def print_gpu_memory() -> None:
    for gpu in range(torch.cuda.device_count()):
        used_gib = torch.cuda.memory_allocated(gpu) / 2**30
        total_gib = torch.cuda.get_device_properties(gpu).total_memory / 2**30
        print(f"    GPU {gpu}: {used_gib:.1f} of {total_gib:.1f} GiB allocated", flush=True)


def main() -> None:
    config = parse_args()
    rows = select_rows(config)
    started = time.time()
    model, tokenizer = load_model(config)
    print(f"[{config.model}] loaded {config.dtype} in {time.time() - started:.0f}s; {len(rows)} rows", flush=True)
    print_gpu_memory()
    for strategy in config.strategies:
        run_strategy(config, strategy, model, tokenizer, rows)


if __name__ == "__main__":
    main()
