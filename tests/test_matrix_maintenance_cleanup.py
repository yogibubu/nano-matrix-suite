from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import pytest

from tools.maintenance.cache_gc import quarantine_files, stale_cache_files
from tools.maintenance.clean_matrix_generated import delete_targets, quarantine_targets, targets
from tools.maintenance.quarantine_sync_bundles import (
    quarantine_bundles,
    stale_sync_bundles,
)


def _git(repository: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repository), *args], check=True, capture_output=True)


def test_generated_targets_are_explicit_collapsed_and_git_safe(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    source_build = tmp_path / "tools" / "build"
    source_build.mkdir(parents=True)
    (source_build / "source.py").write_text("SOURCE = True\n")
    package_build = tmp_path / "packages" / "demo" / "build"
    nested_cache = package_build / "lib" / "__pycache__"
    nested_cache.mkdir(parents=True)
    (nested_cache / "module.pyc").write_bytes(b"cache")
    tracked_cache = tmp_path / "packages" / "demo" / "src" / "__pycache__"
    tracked_cache.mkdir(parents=True)
    tracked_file = tracked_cache / "fixture.json"
    tracked_file.write_text("{}")
    _git(tmp_path, "add", "-f", str(tracked_file.relative_to(tmp_path)))

    selected = targets(tmp_path)

    assert package_build.resolve() in selected
    assert nested_cache.resolve() not in selected
    assert source_build.resolve() not in selected
    assert tracked_cache.resolve() not in selected


def test_generated_apply_moves_to_recoverable_quarantine(tmp_path: Path) -> None:
    generated = tmp_path / "packages" / "demo" / "build"
    generated.mkdir(parents=True)
    (generated / "artifact.bin").write_bytes(b"artifact")

    quarantine = quarantine_targets(tmp_path, [generated])

    assert quarantine is not None
    assert not generated.exists()
    assert (quarantine / "packages" / "demo" / "build" / "artifact.bin").exists()


def test_delete_revalidates_selection_before_removing_anything(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "module.pyc").write_bytes(b"cache")
    source = tmp_path / "source.py"
    source.write_text("SOURCE = True\n")
    with pytest.raises(ValueError, match="safe generated target"):
        delete_targets(tmp_path, [cache, source])
    assert cache.exists() and source.exists()
    selected = targets(tmp_path)
    _git(tmp_path, "add", "-f", "__pycache__/module.pyc")
    with pytest.raises(ValueError, match="safe generated target"):
        delete_targets(tmp_path, selected)
    assert cache.exists()


def test_cache_only_delete_preserves_builds_and_external_symlinks(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "-q")
    cache = repository / ".pytest_cache"
    cache.mkdir()
    (cache / "result").write_bytes(b"cache")
    build = repository / "packages" / "demo" / "build"
    build.mkdir(parents=True)
    (build / "native.so").write_bytes(b"build")
    external = tmp_path / "external"
    external.mkdir()
    (repository / "__pycache__").symlink_to(external, target_is_directory=True)
    selected = targets(repository, caches_only=True)
    assert selected == [cache]
    delete_targets(repository, selected, caches_only=True)
    assert not cache.exists()
    assert build.exists() and external.exists()


def test_cleanup_preserves_untracked_manuscripts_in_tmp(tmp_path: Path) -> None:
    manuscript = tmp_path / "tmp" / "submission" / "paper.tex"
    manuscript.parent.mkdir(parents=True)
    manuscript.write_text("Scientific manuscript")
    cache = manuscript.parent / "__pycache__"
    cache.mkdir()
    (cache / "script.pyc").write_bytes(b"regenerable")

    selected = targets(tmp_path, tracked=set())
    assert cache in selected
    assert not any(p == manuscript or p in manuscript.parents for p in selected)
    quarantine_targets(tmp_path, selected)
    assert manuscript.read_text() == "Scientific manuscript"


def test_cache_gc_rejects_repository_root_and_skips_tracked_json(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    with pytest.raises(ValueError, match="repository root"):
        stale_cache_files(tmp_path, days=0)

    cache_root = tmp_path / ".cache" / "matrix"
    cache_root.mkdir(parents=True)
    tracked = cache_root / "tracked.json"
    stale = cache_root / "stale.json"
    tracked.write_text("{}")
    stale.write_text("{}")
    old = time.time() - 90 * 86400
    os.utime(tracked, (old, old))
    os.utime(stale, (old, old))
    _git(tmp_path, "add", str(tracked.relative_to(tmp_path)))

    selected = stale_cache_files(cache_root, days=30)

    assert selected == [stale.resolve()]
    quarantine = quarantine_files(cache_root, selected)
    assert quarantine is not None
    assert tracked.exists()
    assert not stale.exists()
    assert (quarantine / "stale.json").exists()


def test_sync_bundle_retention_keeps_newest_and_tracked_files(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    tracked = tmp_path / "matrix-sync-tracked.bundle"
    tracked.write_bytes(b"tracked")
    _git(tmp_path, "add", tracked.name)
    bundles = []
    for index in range(5):
        bundle = tmp_path / f"matrix-sync-{index}.bundle"
        bundle.write_bytes(str(index).encode())
        os.utime(bundle, (index + 1, index + 1))
        bundles.append(bundle)

    stale = stale_sync_bundles(tmp_path, keep=2)

    assert stale == [bundles[2].resolve(), bundles[1].resolve(), bundles[0].resolve()]
    quarantine = quarantine_bundles(tmp_path, stale)
    assert quarantine is not None
    assert tracked.exists()
    assert bundles[4].exists() and bundles[3].exists()
    assert all((quarantine / bundle.name).exists() for bundle in stale)
