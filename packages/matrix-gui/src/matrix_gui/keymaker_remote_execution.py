"""Persistent generic SSH execution for qualified Keymaker targets."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from matrix_core import write_delegated_calculation_authorization_bundle
from matrix_core.artifact_integrity import artifact_digest
from matrix_core._scientific_records import fingerprint

from .atomic_io import atomic_json_write
import uuid


REMOTE_KEYMAKER_EXECUTION_SCHEMA = "matrix.keymaker.remote-execution.v1"
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


class RemoteKeymakerError(RuntimeError):
    """Raised when a qualified Keymaker remote launch cannot be completed."""


@dataclass(frozen=True)
class RemoteKeymakerResult:
    host: str
    target: str
    job: str
    remote_root: str
    remote_job_dir: str
    local_request: str
    local_result: str
    exit_code: int
    schema: str = REMOTE_KEYMAKER_EXECUTION_SCHEMA

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_remote_keymaker_job(
    request_path: Path | str,
    command: Sequence[str],
    *,
    target: Mapping[str, Any],
    poll_seconds: float = 10.0,
    max_wait_seconds: float = 0.0,
    ssh_executable: str = "ssh",
    scp_executable: str = "scp",
    runner: SubprocessRunner = subprocess.run,
    sleeper: Callable[[float], None] = time.sleep,
    persistent_identity: bool = True,
) -> RemoteKeymakerResult:
    """Stage one request, run it under remote nohup, and retrieve its job tree."""

    request = Path(request_path).expanduser().resolve()
    if not request.is_file():
        raise FileNotFoundError(request)
    parts = tuple(str(value) for value in command)
    if not parts:
        raise ValueError("remote Keymaker execution requires a command")
    if poll_seconds <= 0.0:
        raise ValueError("remote Keymaker polling interval must be positive")
    host = str(target.get("host", "")).strip()
    target_name = str(target.get("name", "")).strip()
    remote_root = str(target.get("remote_root", "~/MATRIX")).strip()
    runtime_venv = str(target.get("runtime_venv", "~/.venvs/matrix")).strip()
    runtime_config_dir = str(
        target.get("runtime_config_dir", "~/.config/matrix")
    ).strip()
    if not host or not target_name:
        raise ValueError("remote Keymaker target requires name and host")
    if not target.get("qualified", False):
        raise RemoteKeymakerError(f"execution target {target_name} is not qualified")

    request_bytes = request.read_bytes()
    request_sha256 = hashlib.sha256(request_bytes).hexdigest()
    payload = json.loads(request_bytes)
    if not isinstance(payload, dict):
        raise ValueError("Keymaker request must be a JSON object")
    expected = Path(str(payload.get("expected_result", ""))).expanduser()
    if not expected.is_absolute():
        expected = (request.parent / expected).resolve()
    checkout = _resolve_remote_root(
        host,
        remote_root,
        ssh_executable=ssh_executable,
        runner=runner,
    )
    job = f"keymaker-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    remote_job = f"{checkout.rstrip('/')}/keymaker-jobs/{job}"
    remote_inputs = f"{remote_job}/inputs"
    _run_checked(
        _ssh(
            ssh_executable,
            host,
            f"mkdir -p {shlex.quote(remote_inputs)} {shlex.quote(remote_job + '/outputs')}",
        ),
        runner=runner,
        context="create remote Keymaker job directory",
    )

    source_files = list(_existing_request_files(payload, base=request.parent))
    authorization_source = Path(
        os.environ.get("MATRIX_CALCULATION_AUTHORIZATION_BUNDLE", "")
    ).expanduser()
    remote_authorization = ""
    if authorization_source.is_file():
        authorization_source = authorization_source.resolve()
        remote_authorized_input = f"{remote_job}/authorized-parent-request.json"
        _run_checked(
            (scp_executable, str(request), f"{host}:{remote_authorized_input}"),
            runner=runner,
            context="stage byte-identical authorized Keymaker request",
        )
        delegated = request.parent / "remote-calculation-authorization-bundle.json"
        write_delegated_calculation_authorization_bundle(
            delegated,
            authorization_source,
            delegated_host=host,
            delegated_input_path=remote_authorized_input,
        )
        remote_authorization = f"{remote_job}/calculation-authorization-bundle.json"
        _run_checked(
            (scp_executable, str(delegated), f"{host}:{remote_authorization}"),
            runner=runner,
            context="stage delegated Keymaker authorization",
        )
    path_map: dict[str, str] = {}
    for index, source in enumerate(source_files, start=1):
        remote_path = f"{remote_inputs}/{index:04d}-{source.name}"
        _run_checked(
            (scp_executable, str(source), f"{host}:{remote_path}"),
            runner=runner,
            context=f"stage Keymaker input {source.name}",
        )
        path_map[str(source)] = remote_path

    remote_request = f"{remote_job}/request.json"
    remote_result = f"{remote_job}/result.json"
    rewritten = _rewrite_paths(payload, path_map, base=request.parent)
    rewritten["expected_result"] = remote_result
    rewritten["execution_target"] = {
        "name": target_name,
        "kind": "local",
        "host": "",
        "execution_node": dict(target),
    }
    rewritten["remote_execution"] = {
        "schema": REMOTE_KEYMAKER_EXECUTION_SCHEMA,
        "job": job,
        "host": host,
        "target": target_name,
        "remote_job_dir": remote_job,
    }
    staged_request = request.parent / "remote-keymaker-request.json"
    staged_request.write_text(
        json.dumps(rewritten, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    staged_request_sha256 = artifact_digest(staged_request)
    job_token = uuid.uuid4().hex
    command_identity_sha256 = fingerprint(list(parts))
    _run_checked(
        (scp_executable, str(staged_request), f"{host}:{remote_request}"),
        runner=runner,
        context="stage Keymaker request",
    )
    remote_command = tuple(
        path_map.get(str(Path(value).expanduser().resolve()), value) for value in parts
    )
    if Path(parts[0]).expanduser().resolve() == Path(sys.executable).resolve():
        remote_command_line = '"$runtime_venv/bin/python"'
        if len(remote_command) > 1:
            remote_command_line += " " + shlex.join(remote_command[1:])
    else:
        remote_command_line = shlex.join(remote_command)
    expand_path = shlex.quote(
        "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    )
    script = "\n".join(
        (
            f"runtime_venv=$(python3 -c {expand_path} {shlex.quote(runtime_venv)})",
            f"config_dir=$(python3 -c {expand_path} {shlex.quote(runtime_config_dir)})",
            f"cd {shlex.quote(checkout)}",
            f"export MATRIX_HOME={shlex.quote(checkout)}",
            'export MATRIX_VENV="$runtime_venv"',
            'export MATRIX_CONFIG_DIR="$config_dir"',
            "source scripts/matrix_env.sh",
            f"matrix-runtime-set > {shlex.quote(remote_job + '/environment.log')} 2>&1",
            f"export MATRIX_HOME={shlex.quote(checkout)}",
            'package_path="$(matrix-package-path)"',
            'export PYTHONPATH="$package_path"',
            f"cd {shlex.quote(remote_job)}",
            f"export MATRIX_KEYMAKER_REQUEST={shlex.quote(remote_request)}",
            f"export MATRIX_KEYMAKER_OUTPUT_DIR={shlex.quote(remote_job + '/outputs')}",
            *(
                (
                    "export MATRIX_CALCULATION_AUTHORIZATION_BUNDLE="
                    + shlex.quote(remote_authorization),
                )
                if remote_authorization
                else ()
            ),
            *(
                (f'exec "$runtime_venv/bin/python" -m matrix_core.persistent_job run '
                 f'--directory {shlex.quote(remote_job)} --token {job_token} '
                 f'--request-sha256 {staged_request_sha256} '
                 f'--command-identity-sha256 {command_identity_sha256} -- {remote_command_line}',)
                if persistent_identity else (
                    "set +e", f"{remote_command_line} > {shlex.quote(remote_job + '/job.log')} 2>&1",
                    "code=$?", f"printf '%s\n' \"$code\" > {shlex.quote(remote_job + '/exitcode')}", "exit 0",
                )
            ),
        )
    )
    if artifact_digest(request) != request_sha256:
        raise RemoteKeymakerError("scientific request changed during remote staging")
    submitted = _run_checked(
        _ssh(
            ssh_executable,
            host,
            (
                f"nohup bash -lc {shlex.quote(script)} "
                f"> {shlex.quote(remote_job + '/supervisor.log')} 2>&1 < /dev/null & "
                "printf '%s\n' \"$!\""
            ),
        ),
        runner=runner,
        context="submit remote Keymaker job",
    )
    pid = submitted.stdout.strip().splitlines()[-1].strip()
    if not pid.isdigit():
        raise RemoteKeymakerError(
            f"remote Keymaker submission did not return a PID: {submitted.stdout!r}"
        )
    metadata_path = request.parent / "remote-keymaker.json"
    metadata = {
        "schema": REMOTE_KEYMAKER_EXECUTION_SCHEMA,
        "request_sha256": request_sha256,
        "remote_request_sha256": staged_request_sha256,
        "command": list(parts),
        "persistent_identity": persistent_identity,
        "job_token": job_token if persistent_identity else None,
        "command_identity_sha256": command_identity_sha256,
        "job": job,
        "host": host,
        "target": target_name,
        "remote_root": checkout,
        "remote_job_dir": remote_job,
        "pid": pid,
        "status": "running",
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "path_map": path_map,
    }
    _write_json(metadata_path, metadata)

    started = time.monotonic()
    try:
        while True:
            if max_wait_seconds > 0.0 and time.monotonic() - started > max_wait_seconds:
                raise RemoteKeymakerError(
                    f"monitor timeout for {job}; the remote process was not cancelled"
                )
            if persistent_identity:
                state = _persistent_status(host, remote_job, token=job_token,
                    request_sha256=staged_request_sha256, command_identity_sha256=command_identity_sha256,
                    remote_python=runtime_venv+'/bin/python',
                    module_search_paths=(checkout+'/packages/matrix-core/src',),
                    ssh_executable=ssh_executable, runner=runner)
                if state['status'] in {'finished', 'failed'}:
                    status = 'FINISHED '+str(state['completion']['exit_code'])
                elif state['status'] in {'unknown', 'stale'}:
                    raise RemoteKeymakerError('persistent job identity or heartbeat is unresolved; do not resubmit')
                else:
                    status = 'RUNNING'
            else:
                status = _remote_status(
                host,
                remote_job,
                pid,
                ssh_executable=ssh_executable,
                runner=runner,
                )
            if status.startswith("FINISHED"):
                try:
                    exit_code = int(status.partition(" ")[2])
                except ValueError as exc:
                    raise RemoteKeymakerError(
                        f"invalid remote exit status for {job}: {status!r}"
                    ) from exc
                break
            if status == "LOST":
                raise RemoteKeymakerError(
                    f"remote Keymaker process {pid} disappeared without exit status"
                )
            sleeper(poll_seconds)
    except RemoteKeymakerError as exc:
        metadata.update(
            status="interrupted",
            interrupted_at_utc=datetime.now(timezone.utc).isoformat(),
            recovery_message=str(exc),
            recoverable=True,
        )
        _write_json(metadata_path, metadata)
        raise

    fetched = request.parent / "remote-keymaker-artifacts"
    fetched.mkdir(parents=True, exist_ok=True)
    _run_checked(
        (scp_executable, "-r", f"{host}:{remote_job}/.", str(fetched)),
        runner=runner,
        context="fetch remote Keymaker job directory",
    )
    metadata.update(
        status="complete" if exit_code == 0 else "failed",
        exit_code=exit_code,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        fetched_directory=str(fetched),
    )
    _write_json(metadata_path, metadata)
    if exit_code:
        raise RemoteKeymakerError(
            f"remote Keymaker job exited with status {exit_code}; inspect {fetched / 'job.log'}"
        )
    fetched_result = fetched / "result.json"
    if not fetched_result.is_file():
        raise RemoteKeymakerError("remote Keymaker job produced no result.json")
    expected.parent.mkdir(parents=True, exist_ok=True)
    result_payload = json.loads(fetched_result.read_text(encoding="utf-8"))
    localized = _localize_remote_paths(result_payload, remote_job=remote_job, fetched=fetched)
    expected.write_text(
        json.dumps(localized, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result = RemoteKeymakerResult(
        host=host,
        target=target_name,
        job=job,
        remote_root=checkout,
        remote_job_dir=remote_job,
        local_request=str(request),
        local_result=str(expected),
        exit_code=exit_code,
    )
    _write_json(request.parent / "remote-keymaker-result.json", result.to_dict())
    return result


def remote_keymaker_monitor_command(
    request_path: Path | str,
    command: Sequence[str],
    *,
    target: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return the local monitor command used by the persistent job wrapper."""

    import sys

    return (
        sys.executable,
        "-m",
        "matrix_gui.keymaker_remote_execution",
        "--target-json",
        json.dumps(dict(target), sort_keys=True),
        str(Path(request_path).expanduser().resolve()),
        "--",
        *(str(value) for value in command),
    )


def _existing_request_files(value: object, *, base: Path) -> tuple[Path, ...]:
    paths: dict[str, Path] = {}

    def visit(item: object) -> None:
        if isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif isinstance(item, str) and item.strip():
            candidate = Path(item).expanduser()
            if not candidate.is_absolute():
                candidate = base / candidate
            try:
                resolved = candidate.resolve()
            except OSError:
                return
            if resolved.is_file():
                paths[str(resolved)] = resolved

    visit(value)
    return tuple(paths[key] for key in sorted(paths))


def _rewrite_paths(value: object, mapping: Mapping[str, str], *, base: Path) -> Any:
    if isinstance(value, Mapping):
        return {key: _rewrite_paths(child, mapping, base=base) for key, child in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(child, mapping, base=base) for child in value]
    if isinstance(value, tuple):
        return [_rewrite_paths(child, mapping, base=base) for child in value]
    if isinstance(value, str):
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        try:
            return mapping.get(str(candidate.resolve()), value)
        except OSError:
            return value
    return value


def _localize_remote_paths(value: object, *, remote_job: str, fetched: Path) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _localize_remote_paths(child, remote_job=remote_job, fetched=fetched)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            _localize_remote_paths(child, remote_job=remote_job, fetched=fetched) for child in value
        ]
    if isinstance(value, str) and value.startswith(remote_job.rstrip("/") + "/"):
        relative = value[len(remote_job.rstrip("/")) + 1 :]
        candidate = (fetched / relative).resolve()
        if candidate.is_file():
            return str(candidate)
    return value


def _resolve_remote_root(
    host: str,
    remote_root: str,
    *,
    ssh_executable: str,
    runner: SubprocessRunner,
) -> str:
    command = (
        "python3 -c "
        + shlex.quote("import os,sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))")
        + " "
        + shlex.quote(remote_root)
    )
    completed = _run_checked(
        _ssh(ssh_executable, host, command),
        runner=runner,
        context="resolve remote MATRIX checkout",
    )
    resolved = completed.stdout.strip().splitlines()[-1].strip()
    if not resolved.startswith("/"):
        raise RemoteKeymakerError(f"remote MATRIX root is not absolute: {resolved}")
    return resolved


def _persistent_status(host, remote_job, *, token, request_sha256, command_identity_sha256,
                       remote_python, module_search_paths=(), ssh_executable='ssh', runner=subprocess.run):
    program = (
        'import json,sys; from pathlib import Path; sys.path[:0]=json.loads(sys.argv[1]); '
        'from matrix_core.persistent_job import inspect_job; p=json.loads(sys.argv[2]); '
        'print(json.dumps(inspect_job(**p) if (Path(p["directory"])/"identity.json").exists() '
        'else {"status":"starting"},sort_keys=True))'
    )
    arguments = dict(directory=remote_job, token=token, request_sha256=request_sha256,
                     command_identity_sha256=command_identity_sha256)
    launcher = 'import os,sys; p=os.path.expanduser(sys.argv[1]); os.execv(p,[p,"-c",*sys.argv[2:]])'
    script = shlex.join(('python3', '-c', launcher, remote_python, program,
                         json.dumps(list(module_search_paths)), json.dumps(arguments)))
    result = _run_checked(_ssh(ssh_executable, host, script), runner=runner,
                           context='inspect persistent remote job identity')
    return json.loads(result.stdout)


def _remote_status(
    host: str,
    remote_job: str,
    pid: str,
    *,
    ssh_executable: str,
    runner: SubprocessRunner,
) -> str:
    exitcode = shlex.quote(f"{remote_job}/exitcode")
    script = (
        f"if test -f {exitcode}; then printf 'FINISHED '; cat {exitcode}; "
        f"elif kill -0 {shlex.quote(pid)} 2>/dev/null; then printf 'RUNNING\\n'; "
        "else printf 'LOST\\n'; fi"
    )
    completed = _run_checked(
        _ssh(ssh_executable, host, script),
        runner=runner,
        context="monitor remote Keymaker job",
    )
    return completed.stdout.strip()


def _ssh(executable: str, host: str, script: str) -> tuple[str, ...]:
    return (
        executable,
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        host,
        script,
    )


def _run_checked(
    command: Sequence[str],
    *,
    runner: SubprocessRunner,
    context: str,
) -> subprocess.CompletedProcess[str]:
    try:
        completed = runner(
            tuple(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RemoteKeymakerError(f"{context}: {exc}") from exc
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RemoteKeymakerError(f"{context} failed: {detail or completed.returncode}")
    return completed


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_json_write(path, payload, ensure_ascii=False)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Keymaker request on a qualified node")
    parser.add_argument("request", type=Path)
    parser.add_argument("--target-json", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = tuple(args.command)
    if command and command[0] == "--":
        command = command[1:]
    try:
        run_remote_keymaker_job(
            args.request,
            command,
            target=json.loads(args.target_json),
        )
    except (OSError, ValueError, json.JSONDecodeError, RemoteKeymakerError) as exc:
        print(f"remote Keymaker execution failed: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "REMOTE_KEYMAKER_EXECUTION_SCHEMA",
    "RemoteKeymakerError",
    "RemoteKeymakerResult",
    "remote_keymaker_monitor_command",
    "run_remote_keymaker_job",
]
