from __future__ import annotations

import json
from pathlib import Path
import subprocess

from matrix_gui.simulation_remote import recover_remote_products


def test_remote_recovery_reconnects_to_running_job(tmp_path: Path) -> None:
    status = tmp_path / "simulation-job.json"
    status.write_text(
        json.dumps({
            "status": "running",
            "remote_host": "mac-studio",
            "remote_job_directory": "/tmp/keymaker-job",
        }),
        encoding="utf-8",
    )

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps({"status": "running", "step": 17}),
            stderr="",
        )

    recovered = recover_remote_products(status, runner=runner)
    assert recovered["remote_recovered"] is True
    assert recovered["step"] == 17
    assert json.loads(status.read_text(encoding="utf-8"))["remote_recovered"] is True


def test_remote_recovery_persists_unreachable_state_idempotently(tmp_path: Path) -> None:
    status = tmp_path / "simulation-job.json"
    status.write_text(
        json.dumps(
            {
                "status": "running",
                "remote_host": "oracle",
                "remote_job_directory": "/tmp/keymaker-job",
            }
        ),
        encoding="utf-8",
    )

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 255, stdout="", stderr="offline")

    first = recover_remote_products(status, runner=runner)
    second = recover_remote_products(status, runner=runner)

    assert first == second
    assert second["status"] == "running"
    assert second["remote_recovery_status"] == "unreachable"
    assert json.loads(status.read_text(encoding="utf-8")) == second


def test_remote_recovery_quarantines_malformed_remote_status(tmp_path: Path) -> None:
    status = tmp_path / "simulation-job.json"
    status.write_text(
        json.dumps(
            {
                "status": "running",
                "remote_host": "oracle",
                "remote_job_directory": "/tmp/keymaker-job",
            }
        ),
        encoding="utf-8",
    )

    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="{partial", stderr="")

    recovered = recover_remote_products(status, runner=runner)

    assert recovered["status"] == "running"
    assert recovered["remote_recovery_status"] == "invalid-status"


def test_remote_recovery_requires_the_declared_final_product(tmp_path: Path) -> None:
    status = tmp_path / "simulation-job.json"
    status.write_text(
        json.dumps(
            {
                "status": "running",
                "remote_host": "oracle",
                "remote_job_directory": "/tmp/keymaker-job",
            }
        ),
        encoding="utf-8",
    )

    def runner(command, **kwargs):
        if command[0] == "ssh":
            return subprocess.CompletedProcess(
                command, 0, stdout=json.dumps({"status": "complete"}), stderr=""
            )
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="missing")

    recovered = recover_remote_products(status, runner=runner)

    assert recovered["status"] == "complete"
    assert recovered["output"] == ""
    assert recovered["remote_recovery_status"] == "incomplete"
