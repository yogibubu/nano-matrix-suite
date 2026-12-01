from __future__ import annotations

from pathlib import Path
import tomllib

from tools.build import build_smith_release


def test_smith_release_contains_every_local_runtime_dependency() -> None:
    root = Path(__file__).resolve().parents[1]
    projects = set(build_smith_release.PROJECTS)
    missing: dict[str, list[str]] = {}

    for name in build_smith_release.PROJECTS:
        metadata = tomllib.loads(
            (root / "packages" / name / "pyproject.toml").read_text(encoding="utf-8")
        )
        local_dependencies = {
            dependency.split("=", 1)[0].split("[", 1)[0]
            for dependency in metadata["project"].get("dependencies", ())
            if dependency.startswith("matrix-")
        }
        absent = sorted(local_dependencies - projects)
        if absent:
            missing[name] = absent

    assert not missing
    assert not build_smith_release._missing_internal_dependencies(
        root, list(build_smith_release.PROJECTS)
    )


def test_smith_release_uses_canonical_monorepo_version() -> None:
    root = Path(__file__).resolve().parents[1]
    expected = (root / "VERSION").read_text(encoding="utf-8").strip()
    versions = {
        name: build_smith_release._project_version(root / "packages" / name)
        for name in build_smith_release.PROJECTS
    }

    assert set(versions.values()) == {expected}
