"""Re-parse saved validation outputs with the current answer-extraction code.

Runs on CPU in seconds: no model is loaded. The models' saved replies are parsed
again (and their Python code re-executed), so fixes to parsing apply to past runs.

    python src/rescore.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import RESULTS, get_split, predict, read_jsonl, write_jsonl


def rescore_file(path: Path, statements: dict[str, str]) -> tuple[float, float]:
    """Re-predict every record in one run file; return accuracy before and after."""
    strategy = path.stem.split("__")[1]
    records = read_jsonl(path)
    accuracy_before = sum(record["correct"] for record in records) / len(records)

    def repredict(record: dict) -> tuple[str, str]:
        return predict(strategy, record["output"], statements[record["id"]])

    with ThreadPoolExecutor(8) as executor:
        predictions = list(executor.map(repredict, records))
    for record, (prediction, status) in zip(records, predictions):
        record["pred"] = prediction
        record["status"] = status
        record["correct"] = prediction == record["gold"]
    write_jsonl(path, records)
    accuracy_after = sum(record["correct"] for record in records) / len(records)
    return accuracy_before, accuracy_after


def main() -> None:
    _, validation = get_split()
    statements = dict(zip(validation.id, validation.statement))
    for path in sorted((RESULTS / "raw").glob("*__val.jsonl")):
        before, after = rescore_file(path, statements)
        print(f"{path.stem:28s} {before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    main()
