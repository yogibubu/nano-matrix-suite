"""Only successful, complete three-mode controls release the dependency queue."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'benchmarks').exists():ROOT=ROOT.parent
SPEC=importlib.util.spec_from_file_location('native_mode_queue',ROOT/'benchmarks/sati_4pyrone_composite/run_native_all_mode_queue.py')
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


def test_missing_dependency_cannot_release_queue(tmp_path):
    with pytest.raises(RuntimeError,match='without successful'):
        MODULE.dependency_status(tmp_path,999999999)


def test_running_dependency_keeps_queue_waiting(tmp_path,monkeypatch):
    monkeypatch.setattr(Path,'read_bytes',lambda self:b'python run_native_weekend_controls.py')
    assert MODULE.dependency_status(tmp_path,999999999) is False


def test_final_marker_without_rate_reports_is_insufficient(tmp_path):
    directory=tmp_path/'controls';directory.mkdir()
    (directory/'complete.json').write_text(json.dumps(dict(completed=True)))
    with pytest.raises(FileNotFoundError):MODULE.dependency_status(tmp_path,999999999)


def test_successful_reports_release_queue(tmp_path):
    directory=tmp_path/'controls';directory.mkdir()
    (directory/'complete.json').write_text(json.dumps(dict(completed=True)))
    for name in ('basis-rate-42000-46000.json','basis-rate-46000-50000.json'):
        (directory/name).write_text(json.dumps(dict(rates=dict(reference=dict(rate_s_1=1.),expanded=dict(rate_s_1=2.)))))
    assert MODULE.dependency_status(tmp_path,999999999) is True
