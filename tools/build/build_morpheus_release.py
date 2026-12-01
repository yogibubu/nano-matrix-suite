#!/usr/bin/env python3
"""Build a self-contained MORPHEUS wheelhouse and publication example kit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[2]
MATRIX_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
MORPHEUS_RELEASE_NOTES = f"docs/releases/MORPHEUS_{MATRIX_VERSION}.md"
PROJECTS = (
    "matrix-core",
    "matrix-chem",
    "matrix-switch",
    "matrix-apoc",
    "matrix-epoc",
    "matrix-link",
    "matrix-pyscf",
    "matrix-xtb",
    "matrix-numerics",
    "matrix-zaff",
    "matrix-fragments",
    "matrix-qm",
    "matrix-gfn2",
    "matrix-rovib",
    "matrix-engines",
    "matrix-gaussian",
    "matrix-smith",
    "matrix-gf",
    "matrix-oracle",
    "matrix-trinity",
    "matrix-sentinel",
    "matrix-cypher",
    "matrix-morpheus",
)
RELEASE_INPUTS = (
    *(f"packages/{name}" for name in PROJECTS),
    "docs/MORPHEUS_QUICKSTART.md",
    "docs/manuals/morpheus_manual.pdf",
    MORPHEUS_RELEASE_NOTES,
    "CITATION.cff",
    "LICENSE",
    "tools/build/build_morpheus_release.py",
    "tools/audit/verify_morpheus_install.py",
)


def _staging_ignore(_directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in {"build", "dist", "__pycache__", ".ruff_cache"}
        or name.endswith((".egg-info", ".pyc", ".pyo", ".so", ".pyd"))
    }


def _stage_project(project: Path, staging_root: Path) -> Path:
    staged = staging_root / project.name
    shutil.copytree(project, staged, ignore=_staging_ignore)
    return staged


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="User-selected release directory")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Build a diagnostic artifact and record modified release inputs",
    )
    parser.add_argument(
        "--skip-clean-install",
        action="store_true",
        help="Skip the clean-install fit gate for a diagnostic build only",
    )
    args = parser.parse_args()
    dirty_paths = _dirty_release_inputs(root)
    if dirty_paths and not args.allow_dirty:
        raise RuntimeError(
            "MORPHEUS release inputs are not committed; commit them or use "
            f"--allow-dirty for a diagnostic build: {', '.join(dirty_paths)}"
        )
    missing = _missing_internal_dependencies(root, PROJECTS)
    if missing:
        raise RuntimeError("MORPHEUS wheelhouse is incomplete: " + ", ".join(missing))

    output = args.output.expanduser().resolve()
    wheelhouse = output / "wheels"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="matrix-morpheus-release-") as temporary:
        staging_root = Path(temporary)
        for name in PROJECTS:
            project = _stage_project(root / "packages" / name, staging_root)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "build",
                    "--wheel",
                    "--outdir",
                    str(wheelhouse),
                    str(project),
                ],
                check=True,
            )

    shutil.copytree(
        root / "packages/matrix-morpheus/examples/semiexp",
        output / "examples",
        dirs_exist_ok=True,
    )
    shutil.copyfile(root / "docs/MORPHEUS_QUICKSTART.md", output / "MORPHEUS_QUICKSTART.md")
    shutil.copyfile(root / "docs/manuals/morpheus_manual.pdf", output / "MORPHEUS_MANUAL.pdf")
    shutil.copyfile(
        root / MORPHEUS_RELEASE_NOTES, output / "RELEASE_NOTES.md"
    )
    shutil.copyfile(root / "CITATION.cff", output / "CITATION.cff")
    shutil.copyfile(root / "LICENSE", output / "LICENSE")

    projects = list(PROJECTS)
    version = _project_version(root / "packages/matrix-morpheus")
    artifacts = sorted(path for path in output.rglob("*") if path.is_file())
    manifest = {
        "schema": "matrix.morpheus.release.v1",
        "morpheus_version": version,
        "matrix_revision": _revision(root),
        "matrix_dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "python": sys.version.split()[0],
        "components": projects,
        "component_versions": {
            name: _project_version(root / "packages" / name) for name in projects
        },
        "artifacts": [
            {
                "path": str(path.relative_to(output)),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in artifacts
        ],
        "install": (
            f"python -m pip install --find-links {wheelhouse} "
            f"matrix-morpheus=={version}"
        ),
    }
    manifest_path = output / "morpheus-release-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)
    if not args.skip_clean_install:
        subprocess.run(
            [
                sys.executable,
                str(root / "tools/audit/verify_morpheus_install.py"),
                str(output),
            ],
            check=True,
        )
    return 0


def _project_version(project: Path) -> str:
    return str(
        tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )


def _missing_internal_dependencies(root: Path, projects: tuple[str, ...]) -> list[str]:
    included = set(projects)
    missing: set[str] = set()
    for name in projects:
        metadata = tomllib.loads(
            (root / "packages" / name / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        for requirement in metadata.get("dependencies", ()):
            dependency = _requirement_name(str(requirement))
            if (
                dependency.startswith("matrix-")
                and (root / "packages" / dependency).is_dir()
                and dependency not in included
            ):
                missing.add(f"{name} -> {dependency}")
    return sorted(missing)


def _requirement_name(requirement: str) -> str:
    boundary = len(requirement)
    for marker in "[<>=!~; ":
        position = requirement.find(marker)
        if position >= 0:
            boundary = min(boundary, position)
    return requirement[:boundary].strip().lower().replace("_", "-")


def _revision(root: Path) -> str:
    output = _git_output(root, "rev-parse", "HEAD")
    return output.strip() if output is not None else "unknown"


def _dirty_release_inputs(root: Path) -> list[str]:
    output = _git_output(root, "status", "--porcelain", "--", *RELEASE_INPUTS)
    if output is None:
        return []
    return sorted(line[3:].strip() for line in output.splitlines() if line.strip())


def _git_output(root: Path, *arguments: str) -> str | None:
    """Return Git output, or None for an exported tree without metadata."""
    try:
        return subprocess.check_output(
            ["git", *arguments],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
