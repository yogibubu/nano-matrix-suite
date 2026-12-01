"""Persistent staging, execution and retrieval for remote MATRIX simulations."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import time
from typing import Any, Callable, Mapping, Sequence

from .atomic_io import atomic_json_write
import uuid


Runner = Callable[..., subprocess.CompletedProcess[str]]


def stage_remote_request(
    request_path: Path | str,
    staging_directory: Path | str,
    remote_job_directory: str,
) -> Path:
    """Copy every request dependency and rewrite it for the remote job root."""

    source = Path(request_path).resolve()
    staging = Path(staging_directory).resolve()
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    request = json.loads(source.read_text(encoding="utf-8"))
    molecules = []
    for index, raw in enumerate(request.get("molecules", []), start=1):
        molecule = dict(raw)
        species = staging / "inputs" / f"species-{index:03d}"
        species.mkdir(parents=True)
        for field in (
            "xyz_path",
            "svg_path",
            "preparation_path",
            "observables_path",
        ):
            value = str(molecule.get(field, "")).strip()
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_file():
                if field in {"observables_path"}:
                    molecule[field] = ""
                    continue
                raise FileNotFoundError(path)
            target = species / path.name
            shutil.copy2(path, target)
            molecule[field] = (
                f"{remote_job_directory}/inputs/species-{index:03d}/{path.name}"
            )
        molecules.append(molecule)
    request["molecules"] = molecules
    request["remote_staging"] = {
        "schema": "matrix.keymaker.remote_staging.v1",
        "source_request": str(source),
        "remote_job_directory": remote_job_directory,
        "dependency_count": sum(
            1 for path in (staging / "inputs").rglob("*") if path.is_file()
        ),
    }
    target = staging / "simulation-request.json"
    atomic_json_write(target, request)
    return target


def run_remote_simulation(
    request_path: Path,
    status_path: Path,
    log_path: Path,
    adapter_command: Sequence[str],
    *,
    host: str,
    remote_root: str,
    runner: Runner = subprocess.run,
    poll_seconds: float = 5.0,
) -> int:
    """Stage, launch under nohup, monitor, and retrieve a remote simulation."""

    if not host:
        raise ValueError("remote simulation target lacks a host")
    run_dir = request_path.resolve().parent
    identifier = f"keymaker-{uuid.uuid4().hex[:12]}"
    remote_job = f"{remote_root.rstrip('/')}/{identifier}"
    staging = run_dir / "remote-stage"
    stage_remote_request(request_path, staging, remote_job)
    archive = run_dir / "remote-stage.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(staging.rglob("*")):
            stream.add(path, arcname=str(path.relative_to(staging)))
    _checked(
        ("ssh", "-o", "BatchMode=yes", "-o", "WarnWeakCrypto=no", host, f"mkdir -p {shlex.quote(remote_job)}"),
        runner,
        "create remote simulation directory",
    )
    _checked(
        ("scp", str(archive), f"{host}:{remote_job}/stage.tar.gz"),
        runner,
        "stage remote simulation archive",
    )
    remote_adapter = _remote_adapter_command(adapter_command)
    remote_request = f"{remote_job}/simulation-request.json"
    remote_status = f"{remote_job}/simulation-job.json"
    remote_log = f"{remote_job}/simulation-job.log"
    worker = (
        "python3",
        "-m",
        "matrix_gui.simulation_execution",
        "remote-run",
        remote_request,
        remote_status,
        remote_log,
        "--",
        *remote_adapter,
    )
    launch_script = (
        f"cd {shlex.quote(remote_job)} && "
        "tar -xzf stage.tar.gz && "
        f"nohup {shlex.join(worker)} </dev/null >>remote-monitor.log 2>&1 & echo $!"
    )
    launched = _checked(
        ("ssh", "-o", "BatchMode=yes", "-o", "WarnWeakCrypto=no", host, launch_script),
        runner,
        "launch remote simulation",
    )
    remote_pid = int(launched.stdout.strip().splitlines()[-1])
    local_record = json.loads(status_path.read_text(encoding="utf-8"))
    local_record.update(
        {
            "remote_host": host,
            "remote_job_directory": remote_job,
            "remote_pid": remote_pid,
            "remote_status_path": remote_status,
            "remote_log_path": remote_log,
            "dispatch_status": "remote-running",
        }
    )
    _write_json(status_path, local_record)
    while True:
        probe = runner(
            ("ssh", "-o", "BatchMode=yes", "-o", "WarnWeakCrypto=no", host, f"cat {shlex.quote(remote_status)}"),
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if probe.returncode == 0:
            try:
                remote_record = json.loads(probe.stdout)
            except json.JSONDecodeError:
                remote_record = {}
            if remote_record:
                remote_record.update(
                    {
                        "remote_host": host,
                        "remote_job_directory": remote_job,
                        "remote_pid": remote_pid,
                        "remote_status_path": remote_status,
                        "remote_log_path": remote_log,
                    }
                )
                _write_json(status_path, remote_record)
                if remote_record.get("status") in {
                    "complete",
                    "failed",
                    "interrupted",
                }:
                    break
        time.sleep(max(0.25, float(poll_seconds)))
    _retrieve_remote_products(host, remote_job, run_dir, runner=runner)
    final = json.loads(status_path.read_text(encoding="utf-8"))
    output = run_dir / "ensemble.npz"
    final["output"] = str(output) if output.is_file() else ""
    final["dispatch_status"] = "retrieved"
    _write_json(status_path, final)
    return 0 if final.get("status") == "complete" and output.is_file() else 1


def recover_remote_products(
    status_path: Path | str,
    *,
    runner: Runner = subprocess.run,
) -> dict[str, Any]:
    """Reconnect to a remote job after a local monitor restart."""

    status = Path(status_path).resolve()
    record = json.loads(status.read_text(encoding="utf-8"))
    host = str(record.get("remote_host", ""))
    remote_job = str(record.get("remote_job_directory", ""))
    if not host or not remote_job:
        return record
    probe = runner(
        (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "WarnWeakCrypto=no",
            host,
            f"cat {shlex.quote(remote_job + '/simulation-job.json')}",
        ),
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if probe.returncode != 0:
        record["remote_recovery_message"] = probe.stderr.strip()
        record["remote_recovery_status"] = "unreachable"
        _write_json(status, record)
        return record
    try:
        remote = json.loads(probe.stdout)
        if not isinstance(remote, dict):
            raise ValueError("remote status must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        record["remote_recovery_message"] = f"invalid remote status: {exc}"
        record["remote_recovery_status"] = "invalid-status"
        _write_json(status, record)
        return record
    remote.update(
        {
            "remote_host": host,
            "remote_job_directory": remote_job,
            "remote_recovered": True,
            "remote_recovery_status": "connected",
        }
    )
    if remote.get("status") == "complete":
        _retrieve_remote_products(host, remote_job, status.parent, runner=runner)
        output = status.parent / "ensemble.npz"
        remote["output"] = str(output) if output.is_file() else ""
        remote["remote_recovery_status"] = (
            "retrieved" if output.is_file() else "incomplete"
        )
    _write_json(status, remote)
    return remote


def _retrieve_remote_products(
    host: str,
    remote_job: str,
    local_run: Path,
    *,
    runner: Runner,
) -> None:
    for name in (
        "ensemble.npz",
        "simulation-job.log",
        "sentinel-checkpoint.json",
        "mifune-checkpoint.json",
        "mifune-trajectory.npz",
        "mifune-config.json",
    ):
        runner(
            ("scp", f"{host}:{remote_job}/{name}", str(local_run / name)),
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )


def _remote_adapter_command(command: Sequence[str]) -> tuple[str, ...]:
    values = tuple(str(value) for value in command)
    if "-m" in values and "matrix_gui.owner_engines.owner_bridge" in values:
        module = values.index("-m")
        return ("python3", *values[module:])
    return values


def _checked(
    command: Sequence[str],
    runner: Runner,
    context: str,
) -> subprocess.CompletedProcess[str]:
    completed = runner(
        tuple(command),
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{context} failed: {completed.stderr.strip() or completed.returncode}"
        )
    return completed


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_json_write(path, payload)


__all__ = [
    "recover_remote_products",
    "run_remote_simulation",
    "stage_remote_request",
]
