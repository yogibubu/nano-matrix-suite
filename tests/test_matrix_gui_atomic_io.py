"""Regression coverage for cross-process MATRIX state persistence."""

from __future__ import annotations

import json
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import pytest

from matrix_gui.atomic_io import atomic_json_write


def _writer(path_text: str, writer_id: int, iterations: int) -> None:
    path = Path(path_text)
    for index in range(iterations):
        atomic_json_write(path, {"schema": "stress.v1", "writer": writer_id, "index": index})


@pytest.mark.filterwarnings("ignore:.*use of fork.*:DeprecationWarning")
def test_atomic_json_write_survives_concurrent_processes(tmp_path: Path) -> None:
    target = tmp_path / "shared-state.json"
    method = "fork" if "fork" in get_all_start_methods() else "spawn"
    context = get_context(method)
    processes = [
        context.Process(target=_writer, args=(str(target), writer_id, 20))
        for writer_id in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["schema"] == "stress.v1"
    assert payload["writer"] in range(4)
    assert payload["index"] in range(20)
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_json_write_preserves_previous_state_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_text('{"generation": 1}\n', encoding="utf-8")

    def fail_replace(_source: Path, _target: Path) -> Path:
        raise OSError("injected replace failure")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="injected replace failure"):
        atomic_json_write(target, {"generation": 2})

    assert json.loads(target.read_text(encoding="utf-8")) == {"generation": 1}
    assert not list(tmp_path.glob(".*.tmp"))
