#!/usr/bin/env python3
"""Collect runtime manifests from every node in one MATRIX environment."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable

# This file is intentionally executable as ``python tools/audit/...py`` from
# the repository root.  In that mode Python puts ``tools/audit`` on sys.path,
# not the checkout root, so the sibling ``tools.audit`` package is otherwise
# unavailable even though the installed MATRIX packages are healthy.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from matrix_core import (
    DEFAULT_CONFIG_PATH,
    MatrixEnvironment,
    RemoteMachine,
)
from matrix_core.environment import load_runtime_environment
from matrix_core.runtime_manifest import build_runtime_manifest
from tools.audit.check_runtime_parity import compare
from tools.release.remote_execution import run_ssh


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


def _remote_manifest(
    machine: RemoteMachine,
    *,
    runner: CommandRunner = subprocess.run,
) -> dict[str, object]:
    expand = shlex.quote(
        "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    )
    script = "\n".join(
        (
            f"root=$(python3 -c {expand} {shlex.quote(machine.remote_root)})",
            f"venv=$(python3 -c {expand} {shlex.quote(machine.runtime_venv)})",
            'cd "$root"',
            '"$venv/bin/python" -m matrix_core.runtime_manifest --output -',
        )
    )
    result = run_ssh(machine.host, script, runner=runner)
    start = result.stdout.find("{")
    if start < 0:
        raise RuntimeError("remote runtime probe returned no JSON manifest")
    payload = json.loads(result.stdout[start:])
    if not isinstance(payload, dict):
        raise RuntimeError("remote runtime probe returned an invalid manifest")
    return payload


def collect(
    environment: MatrixEnvironment | None,
    *,
    include_remotes: bool = True,
    local_manifest: dict[str, object] | None = None,
    runner: CommandRunner = subprocess.run,
) -> dict[str, dict[str, object]]:
    """Collect local and configured remote manifests without changing a node."""

    manifests = {"local": dict(local_manifest or build_runtime_manifest())}
    if not include_remotes:
        return manifests
    if environment is None:
        return manifests
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        try:
            manifests[machine.name] = _remote_manifest(machine, runner=runner)
        except (OSError, RuntimeError) as exc:
            manifests[machine.name] = {
                "schema": "matrix.runtime-manifest.unavailable.v1",
                "packages": {},
                "error": str(exc),
            }
    return manifests


def report(manifests: dict[str, dict[str, object]]) -> dict[str, object]:
    comparisons: dict[str, dict[str, object]] = {}
    names = list(manifests)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            left_error = str(manifests[left].get("error", ""))
            right_error = str(manifests[right].get("error", ""))
            if left_error or right_error:
                comparisons[f"{left}__{right}"] = {
                    "schema": "matrix.runtime-parity.v1",
                    "status": "UNAVAILABLE",
                    "errors": {
                        left: left_error,
                        right: right_error,
                    },
                }
            else:
                comparisons[f"{left}__{right}"] = compare(
                    manifests[left], manifests[right]
                )
    nodes_qualified = all(
        bool(manifest.get("qualified", False)) for manifest in manifests.values()
    )
    status = (
        "PASS"
        if nodes_qualified
        and all(item["status"] == "PASS" for item in comparisons.values())
        else "MISMATCH"
    )
    return {
        "schema": "matrix.runtime-parity-report.v1",
        "status": status,
        "nodes": manifests,
        "nodes_qualified": nodes_qualified,
        "comparisons": comparisons,
    }


def write_html(payload: dict[str, object], destination: Path) -> None:
    rows = []
    for name, manifest in payload["nodes"].items():  # type: ignore[union-attr]
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                escape(name),
                escape(str(manifest.get("python", ""))),
                escape(str(manifest.get("architecture", ""))),
                escape(str(manifest.get("operating_system", ""))),
                escape(str(manifest.get("error", manifest.get("manifest_sha256", "")))),
            )
        )
    comparison_rows = []
    for name, item in payload["comparisons"].items():  # type: ignore[union-attr]
        details = item.get("package_mismatches", item.get("errors", {}))
        comparison_rows.append(
            "<li><code>{}</code>: <strong>{}</strong> — {}</li>".format(
                escape(name),
                escape(str(item["status"])),
                escape(json.dumps(details, sort_keys=True)),
            )
        )
    html = """<!doctype html><meta charset='utf-8'><title>MATRIX runtime parity</title>
<style>body{{font:15px system-ui;margin:2rem}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:.4rem}}code{{font-size:.85em}}</style>
<h1>MATRIX runtime parity: {status}</h1><table><tr><th>Node</th><th>Python</th><th>Arch</th><th>OS</th><th>Manifest/error</th></tr>{rows}</table>
<h2>Comparisons</h2><ul>{comparisons}</ul>
""".format(
        status=escape(str(payload["status"])),
        rows="".join(rows),
        comparisons="".join(comparison_rows),
    )
    destination.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tmp/runtime-parity-report.json"),
    )
    parser.add_argument("--skip-remote", action="store_true")
    args = parser.parse_args()
    environment = (
        None if args.skip_remote else load_runtime_environment(args.environment)
    )
    manifests = collect(environment, include_remotes=not args.skip_remote)
    payload = report(manifests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_html(payload, args.output.with_suffix(".html"))
    print(args.output)
    print(args.output.with_suffix(".html"))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
