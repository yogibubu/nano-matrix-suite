"""Persistent execution wrapper for KEYMAKER GA/MC/MD adapters."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

from .atomic_io import atomic_json_write


JOB_SCHEMA = "matrix.keymaker.simulation_job.v1"
PROGRESS_PREFIX = "MATRIX_PROGRESS "


def launch_simulation_job(
    request_path: Path | str,
    adapter_command: Sequence[str],
    *,
    foreground: bool,
    attempt: int = 1,
    authorization: object | None = None,
) -> dict[str, Any]:
    """Launch one real adapter behind a sampler-neutral persistent job."""

    request = Path(request_path).expanduser().resolve()
    payload = json.loads(request.read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.keymaker.simulation_request.v1":
        raise ValueError("unsupported KEYMAKER simulation request")
    command = tuple(str(item) for item in adapter_command)
    if not command:
        raise ValueError("a simulation adapter command is required")
    run_dir = request.parent
    from .calculation_gateway import AuthorizedGatewayEnvironment

    protocol_id = str(payload.get("calculation_protocol", "")).strip()
    if not protocol_id or not isinstance(authorization, AuthorizedGatewayEnvironment):
        raise PermissionError(
            "simulation launch requires an explicit protocol and exact gateway authorization"
        )
    authorization.validate_launch(
        protocol_id=protocol_id,
        command=command,
        input_path=request,
        workdir=run_dir,
    )
    environment = {**os.environ, **authorization.as_environment()}
    status = run_dir / "simulation-job.json"
    log = run_dir / "simulation-job.log"
    wrapper = (
        sys.executable,
        "-m",
        "matrix_gui.simulation_execution",
        "run",
        str(request),
        str(status),
        str(log),
        "--",
        *command,
    )
    initial = {
        "schema": JOB_SCHEMA,
        "sampler": payload["sampler"],
        "status": "queued",
        "request": str(request),
        "adapter_command": list(command),
        "attempt": int(attempt),
        "calculation_protocol": protocol_id,
        "authorized_plan_sha256": authorization.launch_plan.sha256,
        "structures_produced": 0,
        "accepted": 0,
        "best_energy": None,
        "progress_current": 0,
        "progress_total": int(
            payload["parameters"].get(
                "maximum_evaluations",
                payload["parameters"].get("steps", 0),
            )
        ),
        "notification_pending": False,
        "updated_at_utc": _now(),
    }
    _write_json(status, initial)
    if foreground:
        completed = subprocess.run(wrapper, check=False, env=environment)
        result = read_simulation_job(status)
        result["returncode"] = completed.returncode
        return result
    process = subprocess.Popen(
        wrapper,
        cwd=run_dir,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    initial.update({"status": "running", "pid": process.pid, "updated_at_utc": _now()})
    _write_json(status, initial)
    return initial


def read_simulation_job(path: Path | str) -> dict[str, Any]:
    status = Path(path).expanduser().resolve()
    payload = json.loads(status.read_text(encoding="utf-8"))
    if payload.get("schema") != JOB_SCHEMA:
        raise ValueError("unsupported KEYMAKER simulation job")
    return payload


def recover_simulation_job(path: Path | str) -> dict[str, Any]:
    """Reconcile a persisted background record after KEYMAKER restarts."""

    status = Path(path).expanduser().resolve()
    record = read_simulation_job(status)
    if record.get("remote_host") and record.get("remote_job_directory"):
        from .simulation_remote import recover_remote_products

        try:
            record = recover_remote_products(status)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError):
            pass
    if record.get("status") not in {"queued", "running"}:
        return record
    pid = int(record.get("pid", 0) or 0)
    if pid > 0 and _pid_alive(pid):
        record["recovered_after_restart"] = True
        record["updated_at_utc"] = _now()
        # Do not overwrite a terminal worker update with a stale running
        # snapshot. A later restart can derive this marker again from the PID.
        return record
    output = Path(str(record.get("output") or status.parent / "ensemble.npz"))
    if output.is_file():
        record.update(
            {
                "status": "complete",
                "output": str(output),
                "notification_pending": True,
                "recovered_after_restart": True,
                "updated_at_utc": _now(),
            }
        )
        _write_json(status, record)
        return record
    record.update(
        {
            "status": "interrupted",
            "recovered_after_restart": True,
            "notification_pending": True,
            "message": (
                "il processo persistito non è più attivo e non ha prodotto "
                "ensemble.npz; è possibile rilanciarlo dal checkpoint del backend"
            ),
            "updated_at_utc": _now(),
        }
    )
    _write_json(status, record)
    return record


def run_adapter(
    request: Path,
    status: Path,
    log: Path,
    adapter_command: Sequence[str],
) -> int:
    started = time.monotonic()
    record = read_simulation_job(status)
    record.update(
        {
            "status": "running",
            "started_at_utc": _now(),
            "updated_at_utc": _now(),
        }
    )
    _write_json(status, record)
    environment = os.environ.copy()
    environment["MATRIX_SIMULATION_REQUEST"] = str(request)
    environment["MATRIX_SIMULATION_STATUS"] = str(status)
    request_payload = json.loads(request.read_text(encoding="utf-8"))
    target = request_payload.get("execution", {}).get("target", {})
    if (
        isinstance(target, dict)
        and target.get("kind") == "remote"
        and os.environ.get("MATRIX_KEYMAKER_REMOTE_WORKER") != "1"
    ):
        from .simulation_remote import run_remote_simulation

        matrix_root = str(
            target.get("remote_root")
            or os.environ.get("MATRIX_REMOTE_ROOT")
            or "~/MATRIX"
        ).rstrip("/")
        return run_remote_simulation(
            request,
            status,
            log,
            adapter_command,
            host=str(target.get("host", "")),
            remote_root=os.environ.get(
                "MATRIX_KEYMAKER_REMOTE_JOB_ROOT",
                f"{matrix_root}/keymaker-jobs",
            ),
        )
    if isinstance(target, dict):
        environment["MATRIX_EXECUTION_TARGET"] = str(target.get("kind", "local"))
        environment["MATRIX_EXECUTION_HOST"] = str(target.get("host", ""))
        environment["MATRIX_REPORT_LOCATION_POLICY"] = str(
            target.get(
                "report_location",
                "keymaker-execution-host-local-desktop",
            )
        )
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(
            tuple(adapter_command),
            cwd=request.parent,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            progress = _progress_record(line)
            if progress is not None:
                record.update(progress)
                record["updated_at_utc"] = _now()
                _write_json(status, record)
        returncode = process.wait()
    output = request.parent / "ensemble.npz"
    record.update(
        {
            "status": "complete" if returncode == 0 and output.is_file() else "failed",
            "returncode": returncode,
            "output": str(output) if output.is_file() else "",
            "notification_pending": returncode == 0 and output.is_file(),
            "message": (
                ""
                if returncode == 0 and output.is_file()
                else "adapter did not produce ensemble.npz"
                if returncode == 0
                else f"adapter exited with status {returncode}"
            ),
            "elapsed_seconds": time.monotonic() - started,
            "finished_at_utc": _now(),
            "updated_at_utc": _now(),
        }
    )
    _write_json(status, record)
    return 0 if record["status"] == "complete" else 1


def acknowledge_notification(path: Path | str) -> dict[str, Any]:
    status = Path(path).expanduser().resolve()
    record = read_simulation_job(status)
    record["notification_pending"] = False
    record["updated_at_utc"] = _now()
    _write_json(status, record)
    return record


def _progress_record(line: str) -> dict[str, Any] | None:
    if not line.startswith(PROGRESS_PREFIX):
        return None
    try:
        payload = json.loads(line[len(PROGRESS_PREFIX) :])
        current = int(payload["current"])
        total = int(payload["total"])
        structures = int(payload.get("structures_produced", current))
        accepted = int(payload.get("accepted", 0))
        best = payload.get("best_energy")
        best_energy = None if best is None else float(best)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if current < 0 or total < current or structures < 0 or accepted < 0:
        return None
    return {
        "progress_current": current,
        "progress_total": total,
        "structures_produced": structures,
        "accepted": accepted,
        "best_energy": best_energy,
        "progress_detail": str(payload.get("detail", "")),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_json_write(path, payload)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a KEYMAKER simulation adapter")
    parser.add_argument("action", choices=("run", "remote-run"))
    parser.add_argument("request", type=Path)
    parser.add_argument("status", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("adapter", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    adapter = args.adapter[1:] if args.adapter[:1] == ["--"] else args.adapter
    if args.action == "remote-run":
        os.environ["MATRIX_KEYMAKER_REMOTE_WORKER"] = "1"
        if not args.status.is_file():
            payload = json.loads(args.request.read_text(encoding="utf-8"))
            _write_json(
                args.status,
                {
                    "schema": JOB_SCHEMA,
                    "sampler": payload["sampler"],
                    "status": "queued",
                    "request": str(args.request),
                    "adapter_command": list(adapter),
                    "attempt": 1,
                    "structures_produced": 0,
                    "accepted": 0,
                    "best_energy": None,
                    "progress_current": 0,
                    "progress_total": int(
                        payload["parameters"].get(
                            "maximum_evaluations",
                            payload["parameters"].get("steps", 0),
                        )
                    ),
                    "notification_pending": False,
                    "updated_at_utc": _now(),
                },
            )
    return run_adapter(args.request, args.status, args.log, adapter)


if __name__ == "__main__":
    raise SystemExit(main())
