#!/usr/bin/env python3
"""Preflight every enabled release host with classified SSH retries."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from matrix_core import DEFAULT_CONFIG_PATH
from matrix_core.environment import load_runtime_environment

try:
    from .remote_execution import run_ssh
except ImportError:
    from remote_execution import run_ssh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    environment = load_runtime_environment(arguments.environment)
    hosts = {}
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        result = run_ssh(
            machine.host,
            "printf 'matrix-release-preflight\\n'",
            command_timeout=30,
        )
        hosts[machine.name] = {
            "host": machine.host,
            "status": "PASS",
            "response": result.stdout.strip(),
        }
    payload = {
        "schema": "matrix.release-remote-preflight.v1",
        "status": "PASS",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "hosts": hosts,
    }
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
