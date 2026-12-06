"""Build submission.csv from a saved test run, re-parsing the model's replies with
the current answer-extraction code (CPU only; no model is loaded).

    python src/make_submission.py --run results/raw/gemma__pot__test.jsonl
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from common import DATA, RESULTS, load_test, predict, read_jsonl

TEST_SIZE = 3561


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="a <model>__<strategy>__test.jsonl file")
    parser.add_argument("--out", type=Path, default=RESULTS / "submission.csv")
    return parser.parse_args()


def repredict(run_path: Path) -> dict[str, str]:
    """Answer per test id, parsed again from the saved replies."""
    strategy = run_path.stem.split("__")[1]
    statements = dict(zip(load_test().id, load_test().statement))
    records = read_jsonl(run_path)

    def answer_for(record: dict) -> str:
        prediction, _ = predict(strategy, record["output"], statements[record["id"]])
        return prediction

    with ThreadPoolExecutor(8) as executor:
        answers = list(executor.map(answer_for, records))
    return {record["id"]: answer for record, answer in zip(records, answers)}


def write_submission(answers: dict[str, str], out_path: Path) -> None:
    submission = pd.read_csv(DATA / "sample_submission.csv", dtype=str)
    missing = submission["id"].map(answers).isna()
    assert not missing.any(), f"{missing.sum()} test ids have no prediction"
    submission["answer"] = submission["id"].map(answers)
    assert len(submission) == TEST_SIZE and submission["id"].is_unique
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(submission)} rows)")


def main() -> None:
    args = parse_args()
    write_submission(repredict(args.run), args.out)


if __name__ == "__main__":
    main()
