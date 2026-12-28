#!/usr/bin/env python3
"""Build a self-contained ORACLE wheelhouse and provenance manifest."""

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
ORACLE_RELEASE_NOTES = f"docs/releases/ORACLE_{MATRIX_VERSION}.md"
BASE_PROJECTS = (
    "matrix-core",
    "matrix-numerics",
    "matrix-chem",
    "matrix-fragments",
    "matrix-switch",
    "matrix-qm",
    "matrix-apoc",
    "matrix-gfn2",
    "matrix-oracle",
)
FORMAT_PROJECTS = (
    "matrix-engines",
    "matrix-link",
    "matrix-gfn2",
    "matrix-switch",
    "matrix-zaff",
    "matrix-gaussian",
    "matrix-molpro",
    "matrix-mrcc",
    "matrix-orca",
    "matrix-xtb",
    "matrix-pyscf",
)
GUI_PROJECTS = (
    "matrix-turbomole",
    "matrix-engines",
    "matrix-link",
    "matrix-switch",
    "matrix-numerics",
    "matrix-zaff",
    "matrix-cypher",
    "matrix-sentinel",
    "matrix-gaussian",
    "matrix-mrcc",
    "matrix-orca",
    "matrix-xtb",
    "matrix-et",
    "matrix-apoc",
    "matrix-epoc",
    "matrix-architect",
    "matrix-gui",
    "matrix-kinetics",
    "matrix-dvr",
    "matrix-fragments",
    "matrix-gf",
    "matrix-morpheus",
    "matrix-mifune",
    "matrix-seraph",
    "matrix-smith",
    "matrix-rovib",
    "matrix-thermo",
    "matrix-trinity",
    "matrix-vpt2-vci",
    "matrix-pyscf",
)
RELEASE_INPUTS = (
    "packages/matrix-core",
    "packages/matrix-numerics",
    "packages/matrix-chem",
    "packages/matrix-fragments",
    "packages/matrix-switch",
    "packages/matrix-qm",
    "packages/matrix-apoc",
    "packages/matrix-gfn2",
    "packages/matrix-oracle",
    "docs/ORACLE_QUICKSTART.md",
    "docs/manuals/oracle_manual.pdf",
    ORACLE_RELEASE_NOTES,
    "CITATION.cff",
    "LICENSE",
    "tools/build_oracle_release.py",
    "tools/verify_oracle_install.py",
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
        "--with-formats", action="store_true", help="Include optional format adapters"
    )
    parser.add_argument("--with-gui", action="store_true", help="Include the optional GUI package")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Build a diagnostic artifact and record modified release inputs",
    )
    args = parser.parse_args()

    dirty_paths = _dirty_release_inputs(root)
    if dirty_paths and not args.allow_dirty:
        raise RuntimeError(
            "ORACLE release inputs are not committed; commit them or use --allow-dirty "
            f"for a diagnostic build: {', '.join(dirty_paths)}"
        )

    output = args.output.expanduser().resolve()
    wheelhouse = output / "wheels"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    projects = [*BASE_PROJECTS]
    if args.with_formats:
        projects.extend(FORMAT_PROJECTS)
    if args.with_gui:
        projects.extend(GUI_PROJECTS)
    projects = list(dict.fromkeys(projects))
    missing_dependencies = _missing_internal_dependencies(root, projects)
    if missing_dependencies:
        raise RuntimeError(
            "ORACLE release is not closed over mandatory MATRIX dependencies: "
            + ", ".join(missing_dependencies)
        )

    version = _project_version(root / "packages/matrix-oracle")
    component_versions = {
        name: _project_version(root / "packages" / name) for name in projects
    }
    with tempfile.TemporaryDirectory(prefix="matrix-oracle-release-") as temporary:
        staging_root = Path(temporary)
        for name in projects:
            project = _stage_project(root / "packages" / name, staging_root)
            command = [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(wheelhouse),
                str(project),
            ]
            if name == "matrix-oracle":
                command = [
                    sys.executable,
                    "-m",
                    "build",
                    "--outdir",
                    str(wheelhouse),
                    str(project),
                ]
            subprocess.run(command, check=True)

    shutil.copyfile(root / "docs/ORACLE_QUICKSTART.md", output / "ORACLE_QUICKSTART.md")
    shutil.copyfile(root / "docs/manuals/oracle_manual.pdf", output / "ORACLE_MANUAL.pdf")
    shutil.copyfile(
        root / ORACLE_RELEASE_NOTES,
        output / "RELEASE_NOTES.md",
    )
    shutil.copytree(
        root / "packages/matrix-oracle/src/matrix_oracle/data/examples",
        output / "examples",
        dirs_exist_ok=True,
    )
    shutil.copyfile(
        root / "packages/matrix-oracle/src/matrix_oracle/data/oracle.example.toml",
        output / "oracle.example.toml",
    )
    shutil.copyfile(root / "CITATION.cff", output / "CITATION.cff")
    shutil.copyfile(root / "LICENSE", output / "LICENSE")
    artifacts = sorted(path for path in output.rglob("*") if path.is_file())
    manifest = {
        "schema": "matrix.oracle.release.v1",
        "oracle_version": version,
        "matrix_revision": _revision(root),
        "matrix_dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "python": sys.version.split()[0],
        "components": projects,
        "component_versions": component_versions,
        "with_formats": bool(args.with_formats),
        "with_gui": bool(args.with_gui),
        "artifacts": [
            {
                "path": str(path.relative_to(output)),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in artifacts
        ],
        "install": (f"python -m pip install --find-links {wheelhouse} matrix-oracle=={version}"),
    }
    manifest_path = output / "oracle-release-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path)
    return 0


def _project_version(project: Path) -> str:
    return str(
        tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )


def _missing_internal_dependencies(root: Path, projects: list[str]) -> list[str]:
    """Return mandatory in-tree dependencies absent from the wheelhouse plan."""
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
    """Extract and normalize a distribution name without importing packaging."""
    boundary = len(requirement)
    for marker in "[<>=!~; ":
        position = requirement.find(marker)
        if position >= 0:
            boundary = min(boundary, position)
    return requirement[:boundary].strip().lower().replace("_", "-")


def _revision(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _dirty_release_inputs(root: Path) -> list[str]:
    output = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *RELEASE_INPUTS],
        cwd=root,
        text=True,
    )
    return sorted(line[3:].strip() for line in output.splitlines() if line.strip())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
