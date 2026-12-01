#!/usr/bin/env python3
"""Compare architecture-independent MATRIX artifacts across configured nodes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from typing import Callable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from matrix_core import DEFAULT_CONFIG_PATH, MatrixEnvironment, RemoteMachine
from matrix_core.environment import load_runtime_environment
from tools.release.remote_execution import run_ssh


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
DEFAULT_DATA_PATH = PurePosixPath("data/lcb26/enriched")


def _validated_data_path(value: PurePosixPath | str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact data path must stay relative to the MATRIX checkout")
    return path


def local_snapshot(
    root: Path,
    relative_data_path: PurePosixPath = DEFAULT_DATA_PATH,
) -> dict[str, object]:
    relative_data_path = _validated_data_path(relative_data_path)
    data_root = root.joinpath(*relative_data_path.parts)
    files = sorted(data_root.glob("**/*.cm5_mayer.json"))
    digest = hashlib.sha256()
    schemas: dict[str, int] = {}
    complete = 0
    for path in files:
        digest.update(path.relative_to(data_root).as_posix().encode())
        digest.update(path.read_bytes())
        data = json.loads(path.read_text(encoding="utf-8"))
        schema = str(data.get("schema", "UNKNOWN"))
        schemas[schema] = schemas.get(schema, 0) + 1
        complete += all(
            key in data for key in ("cm5_charges_e", "mayer_bond_orders")
        )
    return {
        "name": "local",
        "host": "local",
        "records": len(files),
        "artifact_sha256": digest.hexdigest(),
        "schemas": schemas,
        "complete_cm5_mayer": complete,
    }


def remote_snapshot(
    machine: RemoteMachine,
    relative_data_path: PurePosixPath = DEFAULT_DATA_PATH,
    *,
    runner: CommandRunner = subprocess.run,
) -> dict[str, object]:
    relative_data_path = _validated_data_path(relative_data_path)
    expand = shlex.quote(
        "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    )
    script = "\n".join(
        (
            f"root=$(python3 -c {expand} {shlex.quote(machine.remote_root)})",
            f"venv=$(python3 -c {expand} {shlex.quote(machine.runtime_venv)})",
            'cd "$root"',
            '"$venv/bin/python" tools/audit/check_cross_architecture_parity.py '
            '--snapshot-only --local-root "$root" '
            f"--data-path {shlex.quote(relative_data_path.as_posix())}",
        )
    )
    result = run_ssh(machine.host, script, runner=runner)
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    payload.update(name=machine.name, host=machine.host)
    return payload


def collect(
    environment: MatrixEnvironment,
    local_root: Path,
    *,
    relative_data_path: PurePosixPath = DEFAULT_DATA_PATH,
    runner: CommandRunner = subprocess.run,
) -> dict[str, object]:
    rows = [local_snapshot(local_root, relative_data_path)]
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        try:
            rows.append(
                remote_snapshot(machine, relative_data_path, runner=runner)
            )
        except (OSError, RuntimeError, json.JSONDecodeError) as exc:
            rows.append(
                {
                    "name": machine.name,
                    "host": machine.host,
                    "error": str(exc),
                }
            )
    available = [row for row in rows if not row.get("error")]
    artifact_signatures = {
        (
            row["records"],
            row["artifact_sha256"],
            json.dumps(row["schemas"], sort_keys=True),
            row["complete_cm5_mayer"],
        )
        for row in available
    }
    complete_observation = len(available) == len(rows)
    complete_artifacts = complete_observation and all(
        int(row["records"]) > 0
        and int(row["complete_cm5_mayer"]) > 0
        for row in available
    )
    parity = (
        complete_observation
        and complete_artifacts
        and len(artifact_signatures) == 1
    )
    return {
        "schema": "matrix.cross_architecture.parity.v2",
        "snapshots": rows,
        "artifact_parity": (
            complete_observation
            and complete_artifacts
            and len(artifact_signatures) == 1
        ),
        "complete_artifacts": complete_artifacts,
        "parity": parity,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH.as_posix())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--snapshot-only", action="store_true")
    args = parser.parse_args()
    relative_data_path = _validated_data_path(args.data_path)
    if args.snapshot_only:
        root = (args.local_root or Path.cwd()).expanduser().resolve()
        print(json.dumps(local_snapshot(root, relative_data_path), sort_keys=True))
        return 0
    environment = load_runtime_environment(args.environment)
    local_root = (args.local_root or Path(environment.matrix_root)).expanduser().resolve()
    payload = collect(
        environment,
        local_root,
        relative_data_path=relative_data_path,
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0 if payload["parity"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
