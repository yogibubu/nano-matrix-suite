"""Safe, non-scientific MATRIX maintenance orchestration."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess

from matrix_core import load_runtime_environment, qualify_environment_hosts
from matrix_core.runtime_manifest import write_runtime_manifest


def run_maintenance(root: Path, *, output: Path | None = None, check_nodes: bool = True) -> int:
    root = Path(root).resolve()
    clean = root / "tools" / "maintenance" / "clean_matrix_artifacts.sh"
    manifest = output or (root / "tmp" / "runtime-manifest.json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", str(clean)], cwd=root, check=True)
    write_runtime_manifest(manifest)
    payload = {"schema": "matrix.maintenance.v1", "runtime_manifest": str(manifest), "nodes": {}}
    if check_nodes:
        environment = load_runtime_environment(missing_ok=True)
        environment = replace(environment, matrix_root=str(root))
        payload["nodes"] = qualify_environment_hosts(environment)
    report = manifest.with_name("maintenance-report.json")
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(report)
    return 0 if payload["nodes"].get("status", "PASS") == "PASS" else 2
