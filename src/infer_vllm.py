"""Run one model with several prompting strategies on the validation split or the
test set with vLLM (GPU). Used by the Kaggle kernel in kaggle/kernel.py.

    python src/infer_vllm.py --model mamay --strategies cot,pot --split val
    python src/infer_vllm.py --model mamay --model-path /kaggle/input/... --strategies pot_fewshot --split test

Greedy decoding. One JSONL per strategy in $HW4_RESULTS/raw/:
<model>__<strategy>__<split>[__<tag>].jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from common import (
    MAX_TOKENS,
    MODELS,
    RESULTS,
    STRATEGIES,
    build_prompt,
    get_split,
    load_test,
    pick_shots,
    predict,
)


def allow_float16_for_gemma3() -> None:
    """vLLM blocks float16 for Gemma 3 because activations can overflow. The T4
    has no bfloat16, so this lifts the block; check outputs for empty or garbled text."""
    from vllm.config import model as model_config

    for model_type in ("gemma3", "gemma3_text"):
        model_config._FLOAT16_NOT_SUPPORTED_MODELS.pop(model_type, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--model-path", default=None, help="local path; default is the HF id")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--dtype", default="float32", help="vLLM refuses float16 for Gemma 3")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--attention-backend",
        default="FLEX_ATTENTION",
        help="TRITON_ATTN needs more shared memory than a T4 has for float32 Gemma 3",
    )
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    if args.dtype == "float16":
        allow_float16_for_gemma3()

    pool, val = get_split()
    rows = val if args.split == "val" else load_test()
    if args.limit:
        rows = rows.head(args.limit)

    t0 = time.time()
    llm = LLM(
        model=args.model_path or MODELS[args.model],
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 0},
        attention_backend=args.attention_backend,
        seed=0,
    )
    print(f"[{args.model}] loaded in {time.time() - t0:.0f}s", flush=True)

    out_dir = RESULTS / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    for strategy in args.strategies.split(","):
        convs = []
        for r in rows.itertuples():
            shots = pick_shots(pool, r) if "fewshot" in strategy else None
            convs.append([{"role": "user", "content": build_prompt(strategy, r, shots)}])
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[strategy])
        t0 = time.time()
        outs = llm.chat(convs, sp, use_tqdm=False)
        gen_s = time.time() - t0
        texts = [o.outputs[0].text for o in outs]
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        n_cut = sum(o.outputs[0].finish_reason == "length" for o in outs)

        with ThreadPoolExecutor(8) as ex:
            preds = list(ex.map(lambda a: predict(strategy, *a), zip(texts, rows.statement)))

        tag = f"__{args.tag}" if args.tag else ""
        path = out_dir / f"{args.model}__{strategy}__{args.split}{tag}.jsonl"
        n_ok = 0
        with open(path, "w") as f:
            for r, text, (pred, status) in zip(rows.itertuples(), texts, preds):
                rec = {"id": r.id, "skill": r.skill, "pred": pred, "status": status, "output": text}
                if args.split == "val":
                    rec["gold"] = r.answer
                    rec["correct"] = pred == r.answer
                    n_ok += rec["correct"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        acc = f"acc {n_ok / len(rows):.4f}" if args.split == "val" else ""
        print(
            f"[{args.model}] {strategy:12s} {args.split} n={len(rows)} {acc}  "
            f"{gen_s:.0f}s  {n_tok / gen_s:.0f} tok/s  cut_at_max={n_cut}  "
            f"empty={sum(not t.strip() for t in texts)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
