"""Turn verified teacher solutions into the supervised fine-tuning set (CPU only).

Keeps a teacher solution only if its code ran and produced the gold answer, drops
duplicate programs, caps solutions per problem, and holds out a few problems for
the validation loss during training. The 306 validation problems never appear:
the teacher only ever saw the training pool.

    python src/build_sft_dataset.py
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common import RESULTS, build_prompt, extract_code, get_split, read_jsonl

TEACHER_FILES = "qwen3-4b__pool__shard*of*.jsonl"  # 2 shards on Kaggle, 4 on JUPITER
SOLUTIONS_PER_PROBLEM = 2
HOLDOUT_SHARE = 0.05  # of problems, for the validation loss during training
SEED = 42
OUTPUT_DIR = RESULTS / "sft"
CODE_RAN_STATUSES = {"ok", "ok-str"}  # the program itself produced the answer
THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


@dataclass
class SftExample:
    id: str
    skill: str
    prompt: str
    response: str


def load_teacher_samples() -> list[dict]:
    paths = sorted((RESULTS / "teacher").glob(TEACHER_FILES))
    assert paths, f"no teacher files matching {TEACHER_FILES}"
    samples = []
    for path in paths:
        samples += read_jsonl(path)
    return samples


def is_verified(sample: dict) -> bool:
    """Correct answer computed by the code itself, not by the fallback to the text."""
    return sample["correct"] and sample["status"] in CODE_RAN_STATUSES


def clean_response(text: str) -> str:
    """Qwen3 in non-thinking mode may still print an empty <think></think> block."""
    return THINK_BLOCK.sub("", text).strip()


def normalized_code(response: str) -> str:
    code = extract_code(response) or ""
    return re.sub(r"\s+", " ", code).strip()


def pick_solutions(samples: list[dict]) -> dict[str, list[dict]]:
    """Up to SOLUTIONS_PER_PROBLEM verified, distinct programs per problem."""
    picked: dict[str, list[dict]] = {}
    seen_code: dict[str, set[str]] = {}
    for sample in samples:
        if not is_verified(sample):
            continue
        code = normalized_code(sample["output"])
        problem_seen = seen_code.setdefault(sample["id"], set())
        problem_picked = picked.setdefault(sample["id"], [])
        if code in problem_seen or len(problem_picked) >= SOLUTIONS_PER_PROBLEM:
            continue
        problem_seen.add(code)
        problem_picked.append(sample)
    return picked


def to_examples(picked: dict[str, list[dict]]) -> list[SftExample]:
    pool, _ = get_split()
    rows_by_id = {row.id: row for row in pool.itertuples()}
    examples = []
    for problem_id, samples in picked.items():
        row = rows_by_id[problem_id]
        prompt = build_prompt("pot", row)  # exactly the prompt used at inference time
        for sample in samples:
            examples.append(SftExample(row.id, row.skill, prompt, clean_response(sample["output"])))
    return examples


def split_holdout(examples: list[SftExample]) -> tuple[list[SftExample], list[SftExample]]:
    """Hold out whole problems, so no solution of a held-out problem is trained on."""
    problem_ids = sorted({example.id for example in examples})
    random.Random(SEED).shuffle(problem_ids)
    holdout_ids = set(problem_ids[: max(1, round(len(problem_ids) * HOLDOUT_SHARE))])
    train = [example for example in examples if example.id not in holdout_ids]
    holdout = [example for example in examples if example.id in holdout_ids]
    return train, holdout


def save_examples(examples: list[SftExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        for example in examples:
            file.write(json.dumps(example.__dict__, ensure_ascii=False) + "\n")


def print_report(samples: list[dict], picked: dict[str, list[dict]], train: list, holdout: list) -> None:
    pool, _ = get_split()
    verified_share = sum(is_verified(sample) for sample in samples) / len(samples)
    unsolved = sorted(set(pool.id) - {problem_id for problem_id, chosen in picked.items() if chosen})
    print(f"teacher samples: {len(samples)}, verified: {verified_share:.3f}")
    print(f"problems with a verified solution: {len(pool) - len(unsolved)}/{len(pool)}")
    print(f"examples: train {len(train)}, holdout {len(holdout)}")
    unsolved_skills = Counter(pool.set_index("id").loc[unsolved, "skill"])
    print(f"unsolved problems by skill: {dict(unsolved_skills.most_common())}")


def main() -> None:
    samples = load_teacher_samples()
    picked = pick_solutions(samples)
    train, holdout = split_holdout(to_examples(picked))
    save_examples(train, OUTPUT_DIR / "train.jsonl")
    save_examples(holdout, OUTPUT_DIR / "holdout.jsonl")
    print_report(samples, picked, train, holdout)


if __name__ == "__main__":
    main()
