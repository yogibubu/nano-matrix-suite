#!/usr/bin/env python3
"""Exercise the consolidated cutover rollback without changing remote checkouts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import Callable

from matrix_core import DEFAULT_CONFIG_PATH
from matrix_core.environment import load_runtime_environment

try:
    from .remote_execution import run_ssh
except ImportError:
    from remote_execution import run_ssh


ROLLBACK_DRILL_SCHEMA = "matrix.cutover_rollback_drill.v1"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def rollback_roots(current: Path, backup: Path) -> dict[str, dict[str, str]]:
    """Compare current and pre-cutover routing by stable machine name."""

    current_environment = load_runtime_environment(current)
    backup_environment = load_runtime_environment(backup)
    current_machines = {item.name: item for item in current_environment.remote_machines}
    backup_machines = {item.name: item for item in backup_environment.remote_machines}
    if set(current_machines) != set(backup_machines):
        raise RuntimeError("current and rollback configurations describe different hosts")
    return {
        name: {
            "host": current_machines[name].host,
            "current_root": current_machines[name].remote_root,
            "rollback_root": backup_machines[name].remote_root,
        }
        for name in sorted(current_machines)
    }


def exercise_atomic_config_switch(current: Path, backup: Path) -> dict[str, object]:
    """Load the rollback configuration briefly and restore the exact original bytes."""

    original = current.read_bytes()
    candidate = backup.read_bytes()
    before = _sha256(original)
    restored = False
    temporary_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            dir=current.parent,
            prefix=".matrix-rollback-drill-",
            delete=False,
        ) as stream:
            stream.write(candidate)
            temporary_name = stream.name
        os.replace(temporary_name, current)
        temporary_name = ""
        loaded = load_runtime_environment(current)
        rollback_hosts = tuple(machine.name for machine in loaded.remote_machines)
    finally:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=current.parent,
            prefix=".matrix-rollback-restore-",
            delete=False,
        ) as stream:
            stream.write(original)
            restore_name = stream.name
        os.replace(restore_name, current)
        restored = current.read_bytes() == original
    if not restored:
        raise RuntimeError("rollback drill failed to restore the active environment")
    return {
        "active_sha256_before": before,
        "active_sha256_after": _sha256(current.read_bytes()),
        "rollback_configuration_loaded": True,
        "rollback_hosts": rollback_hosts,
        "active_configuration_restored": restored,
    }


def inspect_remote_roots(
    record: dict[str, str],
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    script = "\n".join(
        (
            "set -eu",
            f"current={shlex.quote(record['current_root'])}",
            f"rollback={shlex.quote(record['rollback_root'])}",
            'current=$(python3 -c \'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))\' "$current")',
            'rollback=$(python3 -c \'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))\' "$rollback")',
            'test -d "$current"',
            'test -d "$rollback"',
            'printf "current_head=%s\\n" "$(git -C "$current" rev-parse HEAD)"',
            'printf "current_dirty=%s\\n" "$(git -C "$current" status --porcelain | wc -l | tr -d " ")"',
            'printf "rollback_head=%s\\n" "$(git -C "$rollback" rev-parse HEAD)"',
            'printf "rollback_dirty=%s\\n" "$(git -C "$rollback" status --porcelain | wc -l | tr -d " ")"',
        )
    )
    result = run_ssh(record["host"], script, runner=runner)
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if values.get("current_dirty") != "0":
        raise RuntimeError(f"active consolidated worktree is dirty on {record['host']}")
    return {
        **record,
        "current_head": values["current_head"],
        "current_clean": True,
        "rollback_head": values["rollback_head"],
        "rollback_dirty_entries": int(values["rollback_dirty"]),
    }


def verify_oracle_archive(
    host: str,
    archive: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    script = (
        f"archive={shlex.quote(archive)}; "
        "archive=$(python3 -c 'import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' \"$archive\"); "
        'cd "$archive"; sha256sum -c SHA256SUMS'
    )
    result = run_ssh(host, script, runner=runner)
    return {
        "host": host,
        "archive": archive,
        "status": "PASS",
        "verified_files": len([line for line in result.stdout.splitlines() if line.endswith(": OK")]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--backup-environment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--oracle-archive",
        default="~/nano-MATRIX-cutover-archives/20260922T120000-oracle",
    )
    arguments = parser.parse_args()
    environment = arguments.environment.expanduser().resolve()
    backup = (
        arguments.backup_environment.expanduser().resolve()
        if arguments.backup_environment
        else environment.with_name(environment.name + ".pre-consolidated-cutover-20260922")
    )
    roots = rollback_roots(environment, backup)
    hosts = {
        name: inspect_remote_roots(record)
        for name, record in roots.items()
    }
    oracle_name = next(name for name in hosts if name.casefold() == "oracle")
    archive = verify_oracle_archive(
        hosts[oracle_name]["host"],
        arguments.oracle_archive,
    )
    switch = exercise_atomic_config_switch(environment, backup)
    payload = {
        "schema": ROLLBACK_DRILL_SCHEMA,
        "status": "PASS",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_environment": str(environment),
        "rollback_environment": str(backup),
        "hosts": hosts,
        "archive": archive,
        "atomic_switch": switch,
        "remote_mutations": False,
    }
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
