#!/usr/bin/env python3
"""Report or quarantine stale JSON files in an explicit cache directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import time

try:
    from tools.maintenance.clean_matrix_generated import git_tracked_paths
except ModuleNotFoundError:  # direct script execution
    from clean_matrix_generated import git_tracked_paths


def _git_root(path: Path) -> Path | None:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    return Path(result.stdout.strip()).resolve() if result.returncode == 0 else None


def stale_cache_files(cache_root: Path, *, days: float) -> list[Path]:
    cache_root = cache_root.resolve()
    if not cache_root.is_dir():
        raise ValueError(f"cache root is not a directory: {cache_root}")
    git_root = _git_root(cache_root)
    if git_root == cache_root or (cache_root / ".git").exists():
        raise ValueError("refusing to use a repository root as a cache root")
    tracked = git_tracked_paths(git_root, require_git=True) if git_root is not None else set()
    cutoff = time.time() - days * 86400
    return sorted(
        path.resolve()
        for path in cache_root.rglob("*.json")
        if path.is_file()
        and path.resolve() not in tracked
        and path.stat().st_mtime < cutoff
    )


def quarantine_files(cache_root: Path, stale: list[Path]) -> Path | None:
    if not stale:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    quarantine = cache_root.parent / f"{cache_root.name}-quarantine-{stamp}"
    for path in stale:
        destination = quarantine / path.relative_to(cache_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    return quarantine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache_root", type=Path)
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    cache_root = args.cache_root.resolve()
    try:
        stale = stale_cache_files(cache_root, days=args.days)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"stale={len(stale)} apply={args.apply}")
    for path in stale:
        print(path)
    if args.apply:
        quarantine = quarantine_files(cache_root, stale)
        if quarantine is not None:
            print(f"quarantined: {quarantine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
