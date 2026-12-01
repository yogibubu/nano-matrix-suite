"""Report, quarantine or explicitly delete reproducible MATRIX artifacts.

The command is a dry-run by default. Generated directories are selected from
an explicit allow-list, checked against Git-tracked content, and collapsed so
that a directory and one of its children can never be moved separately.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess


_CACHE_DIRECTORY_NAMES = ("__pycache__", ".pytest_cache", ".ruff_cache")
_EXPLICIT_DIRECTORY_PATHS = ("engines/fortran/gicforge/build",)
_GENERATED_BINARY_SUFFIXES = (".so", ".dylib", ".pyd", ".o", ".a")


def git_tracked_paths(root: Path, *, require_git: bool = False) -> set[Path]:
    """Read the Git index once; destructive callers require a successful read."""
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=require_git,
        capture_output=True,
    )
    if result.returncode:
        return set()
    return {
        (root / item.decode("utf-8", errors="surrogateescape")).resolve()
        for item in result.stdout.split(b"\0")
        if item
    }


def _contains_tracked_file(directory: Path, tracked: set[Path]) -> bool:
    return any(path == directory or directory in path.parents for path in tracked)


def _collapse_nested(paths: set[Path]) -> list[Path]:
    selected: list[Path] = []
    for path in sorted(paths, key=lambda item: (len(item.parts), str(item))):
        if not any(parent == path or parent in path.parents for parent in selected):
            selected.append(path)
    return sorted(selected)


def targets(
    root: Path, *, tracked: set[Path] | None = None, caches_only: bool = False,
) -> list[Path]:
    """Return safe generated paths below *root*."""
    root = root.resolve()
    tracked = git_tracked_paths(root) if tracked is None else tracked
    found: set[Path] = set()

    for name in _CACHE_DIRECTORY_NAMES:
        found.update(
            path.resolve() for path in root.rglob(name)
            if path.is_dir() and not path.is_symlink()
        )
    if caches_only:
        return _collapse_nested({
            path for path in found if root in path.parents
            and not _contains_tracked_file(path, tracked)
        })
    for relative in _EXPLICIT_DIRECTORY_PATHS:
        path = (root / relative).resolve()
        if path.is_dir():
            found.add(path)
    found.update(
        path.resolve()
        for path in (root / "packages").glob("*/build")
        if path.is_dir()
    )
    found.update(
        path.resolve()
        for path in (root / "packages").glob("*/src/*.egg-info")
        if path.is_dir()
    )
    found.update(
        path.resolve()
        for path in (root / "packages").glob("*/src/**/*")
        if path.is_file() and path.suffix in _GENERATED_BINARY_SUFFIXES
    )

    inside_root = {path for path in found if path == root or root in path.parents}
    safe = {path for path in inside_root if not _contains_tracked_file(path, tracked)}
    return _collapse_nested(safe)


def quarantine_targets(root: Path, selected: list[Path]) -> Path | None:
    """Move selected directories into a unique, recoverable quarantine."""
    if not selected:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    quarantine = root.parent / f"MATRIX-generated-quarantine-{stamp}"
    for path in selected:
        destination = quarantine / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    return quarantine


def delete_targets(root: Path, selected: list[Path], *, caches_only: bool = False) -> None:
    """Revalidate the entire selection before permanently deleting any target."""
    root = root.resolve()
    # Fail closed: deletion must never interpret a failed Git command as an
    # empty index. Quarantine retains its historical non-Git behavior.
    tracked = git_tracked_paths(root, require_git=True)
    allowed = set(targets(root, tracked=tracked, caches_only=caches_only))
    for path in selected:
        if path.is_symlink() or path != path.resolve() or path not in allowed:
            raise ValueError(f"not a safe generated target: {path}")
    for path in selected:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="move to recoverable quarantine")
    mode.add_argument("--delete", action="store_true", help="permanently delete selected artifacts")
    parser.add_argument("--caches-only", action="store_true", help="preserve builds and native binaries")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    selected = targets(root, caches_only=args.caches_only)
    print(f"generated={len(selected)} apply={args.apply} delete={args.delete}")
    for path in selected:
        print(path)
    if args.apply:
        quarantine = quarantine_targets(root, selected)
        if quarantine is not None:
            print(f"quarantined: {quarantine}")
    elif args.delete:
        delete_targets(root, selected, caches_only=args.caches_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
