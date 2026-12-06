"""Tests for joining per-GPU shard files into one result file."""

from pathlib import Path

import pytest

from common import read_jsonl, write_jsonl
from merge_shards import group_shard_files, merge_group


def write_shards(raw_dir: Path, name: str, ids_per_shard: list[list[str]]) -> None:
    count = len(ids_per_shard)
    for index, ids in enumerate(ids_per_shard):
        write_jsonl(raw_dir / f"{name}__shard{index}of{count}.jsonl", [{"id": problem_id} for problem_id in ids])


def test_merge_joins_all_shards_and_removes_them(tmp_path: Path) -> None:
    write_shards(tmp_path, "gemma__pot__val", [["a", "b"], ["c"], ["d"], ["e"]])
    groups = group_shard_files(tmp_path, 4)
    merge_group("gemma__pot__val", groups["gemma__pot__val"], 4, tmp_path)
    merged = read_jsonl(tmp_path / "gemma__pot__val.jsonl")
    assert sorted(record["id"] for record in merged) == ["a", "b", "c", "d", "e"]
    assert not list(tmp_path.glob("*__shard*"))


def test_merge_refuses_a_missing_shard(tmp_path: Path) -> None:
    write_shards(tmp_path, "gemma__pot__val", [["a"], ["b"], ["c"], ["d"]])
    (tmp_path / "gemma__pot__val__shard3of4.jsonl").unlink()
    groups = group_shard_files(tmp_path, 4)
    with pytest.raises(AssertionError, match="3 of 4 shards"):
        merge_group("gemma__pot__val", groups["gemma__pot__val"], 4, tmp_path)


def test_merge_refuses_duplicate_problems(tmp_path: Path) -> None:
    write_shards(tmp_path, "gemma__pot__val", [["a"], ["a"]])
    groups = group_shard_files(tmp_path, 2)
    with pytest.raises(AssertionError, match="more than one shard"):
        merge_group("gemma__pot__val", groups["gemma__pot__val"], 2, tmp_path)
