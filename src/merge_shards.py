"""Merge the per-GPU shard files of one inference run into a single result file.

On a 4-GPU node every GPU runs `infer_hf.py --shard i/4` on a quarter of the
problems; this joins `<name>__shard0of4.jsonl` ... `<name>__shard3of4.jsonl` into
`<name>.jsonl` and checks that every problem appears exactly once.

    python src/merge_shards.py --raw-dir <results>/raw --shards 4
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from common import read_jsonl, write_jsonl

SHARD_FILE = re.compile(r"^(?P<name>.+)__shard(?P<index>\d+)of(?P<count>\d+)\.jsonl$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    return parser.parse_args()


def group_shard_files(raw_dir: Path, shard_count: int) -> dict[str, list[Path]]:
    """Shard files per run name, only for runs split into `shard_count` parts."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(raw_dir.glob("*__shard*of*.jsonl")):
        match = SHARD_FILE.match(path.name)
        if match and int(match["count"]) == shard_count:
            groups[match["name"]].append(path)
    return groups


def merge_group(name: str, paths: list[Path], shard_count: int, raw_dir: Path) -> None:
    assert len(paths) == shard_count, f"{name}: found {len(paths)} of {shard_count} shards"
    records = []
    for path in paths:
        records += read_jsonl(path)
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids)), f"{name}: a problem appears in more than one shard"
    write_jsonl(raw_dir / f"{name}.jsonl", records)
    for path in paths:
        path.unlink()
    print(f"merged {name}: {len(records)} rows from {shard_count} shards")


def main() -> None:
    args = parse_args()
    groups = group_shard_files(args.raw_dir, args.shards)
    assert groups, f"no shard files with {args.shards} shards in {args.raw_dir}"
    for name, paths in groups.items():
        merge_group(name, paths, args.shards, args.raw_dir)


if __name__ == "__main__":
    main()
