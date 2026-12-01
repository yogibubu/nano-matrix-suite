#!/usr/bin/env python3
"""Qualify every node configured in one MATRIX environment."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from matrix_core import DEFAULT_CONFIG_PATH, qualify_environment_hosts
from matrix_core.environment import load_runtime_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    environment = load_runtime_environment(args.environment)
    if args.local_root is not None:
        environment = replace(
            environment,
            matrix_root=str(args.local_root.expanduser().resolve()),
        )
    payload = qualify_environment_hosts(environment)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
