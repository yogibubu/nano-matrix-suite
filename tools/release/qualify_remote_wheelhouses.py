#!/usr/bin/env python3
"""Build and clean-install architecture-native MATRIX wheels on every node."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex

from matrix_core import DEFAULT_CONFIG_PATH
from matrix_core.environment import load_runtime_environment

try:
    from .remote_execution import run_ssh
except ImportError:
    from remote_execution import run_ssh


def _remote_script(machine, tag: str, revision: str) -> str:
    """Return the remote script for a tag-pinned, clean qualification checkout."""

    expand = "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    slug = machine.name.casefold().replace("-", "_")
    return "\n".join(
        (
            "set -eu",
            f"repository=$(python3 -c {shlex.quote(expand)} {shlex.quote(machine.remote_root)})",
            f"builder=$(python3 -c {shlex.quote(expand)} {shlex.quote(machine.runtime_venv)})",
            f'base="$HOME/matrix-release-gates/{tag}/{slug}"',
            'source="$base/source"',
            'manifest="$base/wheelhouse/matrix-wheelhouse-manifest.json"',
            'mkdir -p "$base"',
            'if test ! -e "$source/.git"; then git -C "$repository" worktree add --detach "$source" '
            + shlex.quote(tag)
            + "; fi",
            'test "$(git -C "$source" rev-parse HEAD)" = ' + shlex.quote(revision),
            'test -z "$(git -C "$source" status --porcelain)"',
            'git -C "$source" verify-tag ' + shlex.quote(tag),
            'if test -f "$manifest"; then grep -q '
            + shlex.quote(revision)
            + ' "$manifest" || { echo "cached wheelhouse revision mismatch" >&2; exit 1; }; '
            'else cd "$source"; "$builder/bin/python" tools/build/build_matrix_wheelhouse.py "$base/wheelhouse" >"$base/build.log" 2>&1; fi',
            'install=$(mktemp -d "$base/clean-install.XXXXXX")',
            'rmdir "$install"',
            'cd "$source"',
            '"$builder/bin/python" tools/release/validate_wheelhouse_install.py "$base/wheelhouse" "$install" >"$install.log" 2>&1',
            'python3 - "$manifest" "$install/qualification.json" <<\'PY\'',
            "import json,sys",
            "w=json.load(open(sys.argv[1])); q=json.load(open(sys.argv[2]))",
            "print(json.dumps({'wheelhouse':w,'qualification':q},sort_keys=True))",
            "PY",
        )
    )


def _remote(machine, tag: str, revision: str) -> dict[str, object]:
    if re.fullmatch(r"[A-Za-z0-9._-]+", tag) is None:
        raise ValueError(f"unsafe release tag for remote path: {tag!r}")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(f"expected a full Git revision, got: {revision!r}")
    script = _remote_script(machine, tag, revision)
    result = run_ssh(machine.host, script)
    payload = json.loads(result.stdout[result.stdout.find("{") :])
    if payload["wheelhouse"]["matrix_revision"] != revision:
        raise RuntimeError(f"wheelhouse revision mismatch on {machine.name}")
    if payload["qualification"]["status"] != "PASS":
        raise RuntimeError(f"clean install failed on {machine.name}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    environment = load_runtime_environment(arguments.environment)
    hosts = {
        machine.name: _remote(machine, arguments.tag, arguments.revision)
        for machine in environment.remote_machines
        if machine.enabled
    }
    payload = {
        "schema": "matrix.remote_wheelhouse_qualification.v1",
        "status": "PASS",
        "tag": arguments.tag,
        "revision": arguments.revision,
        "hosts": hosts,
    }
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
