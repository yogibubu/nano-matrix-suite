"""Audit dirty MATRIX working trees before a controlled multi-host reconciliation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


PRESERVED_PREFIXES = (
    "data/",
    "runs/",
    "lcb26/",
    "enriched/",
    "geometries/",
    "external/",
    "engines/",
    "examples/",
)


def audit(root: Path) -> dict[str, object]:
    root = Path(root).resolve()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"], cwd=root, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    paths = [line[3:] if len(line) > 3 else line for line in status]
    preserved = sorted(path for path in paths if path.startswith(PRESERVED_PREFIXES))
    review = sorted(path for path in paths if path not in preserved)
    return {
        "schema": "matrix.worktree-reconciliation-audit.v1",
        "root": str(root),
        "dirty_count": len(paths),
        "preserved_scientific_or_machine_paths": preserved,
        "paths_requiring_review": review,
        "status": "CLEAN" if not paths else ("REVIEW_REQUIRED" if review else "PRESERVED_ONLY"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = audit(args.root)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if payload["status"] in {"CLEAN", "PRESERVED_ONLY"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
