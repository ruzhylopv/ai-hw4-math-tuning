"""Generate teacher solutions for fine-tuning (option A: plain CE distillation).

Qwen3-4B, in non-thinking mode, writes several Python solutions for every problem
in the training pool. Each solution is executed and checked against the gold
answer, so the training set can later keep only verified solutions.

The teacher never sees validation or test problems (competition rules: teachers
may produce training data but may not answer test problems).

    python src/teacher_generate.py --shard 0/2      # on GPU 0 (Kaggle T4: float16)
    python src/teacher_generate.py --shard 1/2      # on GPU 1, in parallel
    python src/teacher_generate.py --shard 0/4 --dtype bfloat16 --problems-per-batch 32   # GH200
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

from common import RESULTS, build_prompt, get_split, predict

TEACHER_ID = "Qwen/Qwen3-4B"
# The student's Python-code prompt plus a hint sentence (see TEACHER_CODE_HINTS in common.py).
# The solutions keep the student's format; the student is trained on its own prompt, without the hint.
STRATEGY = "pot_hints"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class TeacherConfig:
    model_id: str
    dtype: str
    samples_per_problem: int
    problems_per_batch: int
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    limit: int
    shard_index: int
    shard_count: int

    @property
    def output_path(self) -> Path:
        suffix = f"__shard{self.shard_index}of{self.shard_count}" if self.shard_count > 1 else ""
        limit = f"__limit{self.limit}" if self.limit else ""
        return RESULTS / "teacher" / f"qwen3-4b__pool{limit}{suffix}.jsonl"


@dataclass
class TeacherSample:
    id: str
    skill: str
    sample_index: int
    output: str
    pred: str
    status: str
    gold: str
    correct: bool


def parse_args() -> TeacherConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=4, help="solutions per problem")
    parser.add_argument("--dtype", choices=list(DTYPES), default="float16", help="bfloat16 where the GPU has it")
    parser.add_argument("--problems-per-batch", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="first N pool problems only")
    parser.add_argument("--shard", default="0/1", help="i/n: the i-th of n equal parts of the pool")
    args = parser.parse_args()
    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    return TeacherConfig(
        model_id=TEACHER_ID,
        dtype=args.dtype,
        samples_per_problem=args.samples,
        problems_per_batch=args.problems_per_batch,
        temperature=0.7,  # Qwen3's recommended non-thinking sampling settings
        top_p=0.8,
        top_k=20,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        shard_index=shard_index,
        shard_count=shard_count,
    )


def load_pool_shard(config: TeacherConfig) -> pd.DataFrame:
    """Training problems outside the validation split; never validation or test rows."""
    pool, validation = get_split()
    assert not set(pool.id) & set(validation.id), "validation rows leaked into the teacher pool"
    if config.limit:
        pool = pool.head(config.limit)
    return pool.iloc[config.shard_index :: config.shard_count].reset_index(drop=True)


def load_teacher(config: TeacherConfig):
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, dtype=DTYPES[config.dtype], device_map="cuda:0", attn_implementation="sdpa"
    )
    model.eval()
    return model, tokenizer


def chat_text(tokenizer, row) -> str:
    messages = [{"role": "user", "content": build_prompt(STRATEGY, row)}]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )


@torch.inference_mode()
def sample_solutions(model, tokenizer, rows: pd.DataFrame, config: TeacherConfig) -> list[list[str]]:
    """`samples_per_problem` sampled replies for each row, grouped per row."""
    texts = [chat_text(tokenizer, row) for row in rows.itertuples()]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    output_ids = model.generate(
        **inputs,
        do_sample=True,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        max_new_tokens=config.max_new_tokens,
        num_return_sequences=config.samples_per_problem,
        pad_token_id=tokenizer.pad_token_id,
    )
    replies = tokenizer.batch_decode(output_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    per_row = []
    for row_index in range(len(rows)):
        start = row_index * config.samples_per_problem
        per_row.append(replies[start : start + config.samples_per_problem])
    return per_row


def verify(rows: pd.DataFrame, replies_per_row: list[list[str]]) -> list[TeacherSample]:
    """Run every solution's code and compare its answer with the gold answer."""
    jobs = []
    for row, replies in zip(rows.itertuples(), replies_per_row):
        for sample_index, reply in enumerate(replies):
            jobs.append((row, sample_index, reply))

    def check(job) -> TeacherSample:
        row, sample_index, reply = job
        prediction, status = predict(STRATEGY, reply, row.statement)
        return TeacherSample(row.id, row.skill, sample_index, reply, prediction, status, row.answer, prediction == row.answer)

    with ThreadPoolExecutor(8) as executor:
        return list(executor.map(check, jobs))


def append_samples(samples: list[TeacherSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as file:
        for sample in samples:
            file.write(json.dumps(sample.__dict__, ensure_ascii=False) + "\n")


def report_progress(done: int, total: int, samples_so_far: list[TeacherSample], started: float) -> None:
    correct_share = sum(sample.correct for sample in samples_so_far) / len(samples_so_far)
    solved = len({sample.id for sample in samples_so_far if sample.correct})
    problems = len({sample.id for sample in samples_so_far})
    print(f"    {done}/{total} problems in {time.time() - started:.0f}s; samples correct {correct_share:.3f}; "
          f"problems solved {solved}/{problems}", flush=True)


def main() -> None:
    config = parse_args()
    torch.manual_seed(1000 + config.shard_index)
    rows = load_pool_shard(config)
    config.output_path.unlink(missing_ok=True)
    model, tokenizer = load_teacher(config)
    print(f"[teacher] {config.model_id} {config.dtype}; {len(rows)} problems x {config.samples_per_problem}", flush=True)
    started = time.time()
    all_samples: list[TeacherSample] = []
    for start in range(0, len(rows), config.problems_per_batch):
        batch = rows.iloc[start : start + config.problems_per_batch]
        samples = verify(batch, sample_solutions(model, tokenizer, batch, config))
        append_samples(samples, config.output_path)
        all_samples += samples
        report_progress(start + len(batch), len(rows), all_samples, started)
    print(f"[teacher] wrote {config.output_path}", flush=True)


if __name__ == "__main__":
    main()
