from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from matrix_core.atomic_io import (
    atomic_copy,
    atomic_json_write,
    atomic_output_path,
    atomic_write_text,
)


def test_atomic_writers_leave_complete_results_without_temporary_files(tmp_path: Path) -> None:
    target = tmp_path / "state" / "record.json"
    payloads = [{"writer": writer, "values": [writer] * 200} for writer in range(16)]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda payload: atomic_json_write(target, payload), payloads))

    assert json.loads(target.read_text()) in payloads
    assert list(target.parent.glob(f".{target.name}.*.tmp")) == []


def test_atomic_text_and_copy_replace_complete_files(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    target = tmp_path / "nested" / "target.txt"
    atomic_write_text(source, "first")
    atomic_copy(source, target)
    atomic_write_text(target, "second")

    assert source.read_text() == "first"
    assert target.read_text() == "second"


def test_atomic_output_path_publishes_only_after_success(tmp_path: Path) -> None:
    target = tmp_path / "archive.npz"
    with atomic_output_path(target) as temporary:
        temporary.write_bytes(b"complete archive")
        assert not target.exists()

    assert target.read_bytes() == b"complete archive"
