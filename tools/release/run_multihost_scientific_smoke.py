#!/usr/bin/env python3
"""Run the deterministic scientific ownership smoke on every qualified runtime."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from matrix_core import DEFAULT_CONFIG_PATH
from matrix_core.environment import load_runtime_environment

try:
    from .remote_execution import run_ssh
except ImportError:
    from remote_execution import run_ssh


def _run_local(root: Path, python: Path, output: Path) -> dict[str, object]:
    environment = os.environ.copy()
    environment["MATRIX_SMOKE_INSTALLED_RUNTIME"] = "1"
    subprocess.run(
        (
            str(python),
            "tools/benchmarks/run_golden_matrix_workflow.py",
            "--output",
            str(output),
        ),
        cwd=root,
        env=environment,
        check=True,
    )
    return json.loads((output / "matrix-golden-workflow.json").read_text(encoding="utf-8"))


def _run_remote(machine, *, tag: str, revision: str, python: str) -> dict[str, object]:
    expand = "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    slug = machine.name.casefold().replace("-", "_")
    script = "\n".join(
        (
            "set -eu",
            f"root=$(python3 -c {shlex.quote(expand)} {shlex.quote(machine.remote_root)})",
            f'base="$HOME/matrix-release-gates/{tag}/{slug}"',
            'test "$(git -C "$root" rev-parse HEAD)" = ' + shlex.quote(revision),
            'run=$(mktemp -d "$base/scientific-smoke.XXXXXX")',
            "MATRIX_SMOKE_INSTALLED_RUNTIME=1 "
            + shlex.quote(python)
            + ' "$root/tools/benchmarks/run_golden_matrix_workflow.py" --output "$run" '
            + '>"$run.log"',
            'cat "$run/matrix-golden-workflow.json"',
        )
    )
    result = run_ssh(machine.host, script)
    return json.loads(result.stdout[result.stdout.find("{") :])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--local-python", type=Path, required=True)
    parser.add_argument("--local-output", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9._-]+", arguments.tag) is None:
        raise ValueError(f"unsafe release tag: {arguments.tag!r}")
    root = Path(__file__).resolve().parents[2]
    qualification = json.loads(arguments.qualification.read_text(encoding="utf-8"))
    environment = load_runtime_environment(arguments.environment)
    manifests = {"local": _run_local(root, arguments.local_python, arguments.local_output)}
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        remote_python = qualification["hosts"][machine.name]["qualification"]["runtime"][
            "python_executable"
        ]
        manifests[machine.name] = _run_remote(
            machine,
            tag=arguments.tag,
            revision=arguments.revision,
            python=remote_python,
        )
    if not all(manifest.get("passed") is True for manifest in manifests.values()):
        raise RuntimeError("scientific smoke failed on one or more hosts")
    payload = {
        "schema": "matrix.multihost-scientific-smoke.v1",
        "status": "PASS",
        "tag": arguments.tag,
        "revision": arguments.revision,
        "hosts": manifests,
    }
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
