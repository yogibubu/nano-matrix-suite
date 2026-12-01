from __future__ import annotations

import json

import pytest

from matrix_core import read_remote_job_state


def test_remote_job_state_reader_accepts_the_persisted_contract(tmp_path):
    path = tmp_path / "job-state.json"
    path.write_text(json.dumps({
        "schema": "matrix.remote_job_state.v1",
        "job": "job-1",
        "engine": "gdv32",
        "status": "RUNNING",
        "pid": 123,
        "workdir": "/tmp/job-1",
        "input": "/tmp/job-1/input.gjf",
        "updated_epoch": 1,
    }), encoding="utf-8")
    assert read_remote_job_state(path)["status"] == "RUNNING"


@pytest.mark.parametrize("field", ["schema", "status", "updated_epoch"])
def test_remote_job_state_reader_rejects_corrupted_contract(tmp_path, field):
    payload = {
        "schema": "matrix.remote_job_state.v1",
        "job": "job-1",
        "engine": "gdv32",
        "status": "RUNNING",
        "pid": 123,
        "workdir": "/tmp/job-1",
        "input": "/tmp/job-1/input.gjf",
        "updated_epoch": 1,
    }
    payload[field] = "bad" if field != "updated_epoch" else -1
    path = tmp_path / "job-state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        read_remote_job_state(path)
