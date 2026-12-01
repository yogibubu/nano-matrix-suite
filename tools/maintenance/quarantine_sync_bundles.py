#!/usr/bin/env python3
"""Quarantine old untracked MATRIX synchronization bundles."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
try:
    from tools.maintenance.clean_matrix_generated import git_tracked_paths
except ModuleNotFoundError:  # direct script execution
    from clean_matrix_generated import git_tracked_paths


def stale_sync_bundles(root: Path, *, keep: int = 3) -> list[Path]:
    """Return old untracked root-level bundles, retaining the newest *keep*."""
    if keep < 0:
        raise ValueError("keep must be non-negative")
    root = root.resolve()
    tracked = git_tracked_paths(root)
    bundles = sorted(
        (
            path.resolve()
            for path in root.glob("matrix-sync-*.bundle")
            if path.is_file() and path.resolve() not in tracked
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    return bundles[keep:]


def quarantine_bundles(root: Path, bundles: list[Path]) -> Path | None:
    if not bundles:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    quarantine = root.parent / f"MATRIX-sync-bundle-quarantine-{stamp}"
    quarantine.mkdir(parents=True, exist_ok=False)
    for bundle in bundles:
        shutil.move(str(bundle), str(quarantine / bundle.name))
    return quarantine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        bundles = stale_sync_bundles(root, keep=args.keep)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"stale_bundles={len(bundles)} keep={args.keep} apply={args.apply}")
    for bundle in bundles:
        print(bundle)
    if args.apply:
        quarantine = quarantine_bundles(root, bundles)
        if quarantine is not None:
            print(f"quarantined: {quarantine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
