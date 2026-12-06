"""Print the accuracy of every validation result file in a results folder.

    python src/report_accuracy.py --raw-dir <results>/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in sorted(args.raw_dir.glob("*__val*.jsonl")):
        records = read_jsonl(path)
        correct = sum(record["correct"] for record in records)
        print(f"ACCURACY {path.stem:40s} {correct / len(records):.4f}  ({correct}/{len(records)})")


if __name__ == "__main__":
    main()
