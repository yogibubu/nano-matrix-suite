"""Read-only release-candidate gate for KEYMAKER."""

from __future__ import annotations

import json
import importlib
from pathlib import Path
import subprocess
from typing import Any

from matrix_oracle import LCB26ExploitationCatalog


RELEASE_CANDIDATE_SCHEMA = "matrix.keymaker.release_candidate.v1"


def build_release_candidate_report(root: Path | str) -> dict[str, Any]:
    """Return a reviewable release report without changing the checkout."""
    matrix_root = Path(root).expanduser().resolve()
    git = _git_report(matrix_root)
    lcb26_root = matrix_root / "data" / "lcb26"
    required = (
        lcb26_root / "manifest.json",
        lcb26_root / "l1_geometries" / "manifest.json",
        lcb26_root / "enriched" / "index.json",
    )
    issues = [f"missing required resource: {path}" for path in required if not path.is_file()]
    families: dict[str, Any] = {}
    imports: dict[str, bool] = {}
    if not issues:
        try:
            families = LCB26ExploitationCatalog(lcb26_root).inventory()
            issues.extend(
                f"empty Keymaker family: {name}"
                for name, item in families.items()
                if int(item["choice_count"]) == 0
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"catalogue validation failed: {exc}")
    for module in ("matrix_core", "matrix_switch", "matrix_oracle", "matrix_zaff"):
        try:
            importlib.import_module(module)
            imports[module] = True
        except Exception as exc:  # noqa: BLE001 - report every missing runtime dependency
            imports[module] = False
            issues.append(f"runtime dependency unavailable: {module}: {exc}")
    if git.get("dirty"):
        issues.append("checkout has uncommitted changes")
    return {
        "schema": RELEASE_CANDIDATE_SCHEMA,
        "root": str(matrix_root),
        "git": git,
        "families": families,
        "imports": imports,
        "checks": {
            "required_resources": not any(item.startswith("missing required") for item in issues),
            "catalogue": not any(item.startswith(("empty Keymaker", "catalogue validation")) for item in issues),
            "clean_checkout": not git.get("dirty", True),
        },
        "issues": issues,
        "status": "PASS" if not issues else "FAIL",
        "approval_required": True,
        "actions_started": False,
    }


def _git_report(root: Path) -> dict[str, Any]:
    try:
        branch = subprocess.check_output(
            ("git", "-C", str(root), "branch", "--show-current"), text=True
        ).strip()
        commit = subprocess.check_output(
            ("git", "-C", str(root), "rev-parse", "HEAD"), text=True
        ).strip()
        dirty = bool(subprocess.check_output(("git", "-C", str(root), "status", "--porcelain"), text=True).strip())
        return {"branch": branch, "commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"branch": "", "commit": "", "dirty": True, "error": str(exc)}
