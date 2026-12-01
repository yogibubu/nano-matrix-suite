#!/usr/bin/env python3
"""Export explicit working-source LINK profiles; never build or overwrite a tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path("tools/standalone/link")
REQUIREMENT = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[([^]]+)\])?")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".dylib", ".pyd", ".o", ".a"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependency_closure(root: Path, requirements: list[str]) -> tuple[dict, dict]:
    """Follow mandatory requirements and requested internal extras, including cycles.

    Marker-bearing internal edges are conservatively included for portability;
    pip remains responsible for evaluating public dependency markers at install.
    """
    queue = list(requirements)
    projects, selected_extras, processed = {}, {}, set()
    while queue:
        requirement = queue.pop()
        match = REQUIREMENT.match(requirement)
        if not match:
            raise ValueError(f"Invalid requirement: {requirement}")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if not name.startswith("matrix-"):
            continue
        extras = set(filter(None, (match[2] or "").split(",")))
        metadata_path = root / "packages" / name / "pyproject.toml"
        project = tomllib.loads(metadata_path.read_text())["project"]
        projects[name] = project
        selected_extras.setdefault(name, set()).update(extras)
        for extra in {"", *extras}:
            if (name, extra) in processed:
                continue
            processed.add((name, extra))
            dependencies = project.get("dependencies", []) if not extra else (
                project.get("optional-dependencies", {}).get(extra)
            )
            if dependencies is None:
                raise ValueError(f"Unknown extra: {name}[{extra}]")
            queue.extend(dependencies)
    return projects, {name: sorted(values) for name, values in selected_extras.items()}


def inventory(root: Path, paths: list[str]) -> dict[str, str]:
    """Inventory tracked and nonignored working files, including uncommitted sources."""
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths],
        cwd=root,
    )
    files = {}
    selected = set(raw.decode().split("\0")) - {""}
    for name in sorted(selected):
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe source path: {name}")
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in Path(name).parts):
            continue
        if path.suffix in SKIP_SUFFIXES or path.name == ".DS_Store":
            continue
        if path.is_symlink():
            target = str(path.resolve().relative_to(root.resolve()))
            if target not in selected or not path.is_file():
                raise ValueError(f"Unselected or missing symlink target: {name}")
        if path.is_file():  # tracked deletions are explicitly absent from this working snapshot
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ValueError(f"Source over 20 MiB requires explicit review: {name}")
            files[name] = digest(path)
    for name in files:
        if (root / name).is_symlink():
            target = str((root / name).resolve().relative_to(root.resolve()))
            if target not in files:
                raise ValueError(f"Excluded symlink target: {name}")
    return files


def symlink_aliases(root: Path, files: dict[str, str]) -> dict[str, str]:
    return {name: str((root / name).readlink()) for name in files if (root / name).is_symlink()}


def export(root: Path, output: Path, profile: str, *, working_source: bool = False) -> dict:
    root, output = root.resolve(), output.absolute()
    if not working_source:
        raise ValueError("Explicit --working-source acknowledgement is required")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.name != "standalone":
        raise ValueError("Output must be a new directory named standalone")
    if output.resolve().is_relative_to(root):
        raise ValueError("Export outside the parent checkout")
    profiles = json.loads((root / TEMPLATES / "profiles.json").read_text())
    config = profiles[profile]
    projects, extras = dependency_closure(root, config["requirements"])
    if "matrix-cli" in projects and profile != "ts":
        raise ValueError("Unexpected matrix-cli dependency; review the profile closure")
    tests = config["tests"]
    paths = [f"packages/{name}" for name in projects]
    paths += ["LICENSE", "VERSION", "pyproject.toml", str(TEMPLATES),
              "tools/build/build_link_standalone.py", "config/link_optimizer_method_manifests"]
    paths += [node.split("::", 1)[0] for node in tests]
    paths += config.get("fixtures", [])
    before = inventory(root, paths)
    aliases = symlink_aliases(root, before)
    for required in ["LICENSE", "VERSION", *[f"packages/{p}/pyproject.toml" for p in projects],
                     *[node.split("::", 1)[0] for node in tests], *config.get("fixtures", [])]:
        if required not in before:
            raise ValueError(f"Missing export input: {required}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "--", *paths],
        cwd=root, text=True,
    )
    output.mkdir()  # never replace an existing repository, manuscript or export
    try:
        for name, expected in before.items():
            target = output / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target)
            if digest(target) != expected:
                raise ValueError(f"Source changed during copy: {name}")
        if inventory(root, paths) != before or symlink_aliases(root, before) != aliases:
            raise ValueError("Working source changed during export; discard this incomplete export")
        template = root / TEMPLATES
        module = config["module"]
        module_dir = output / "src" / module
        module_dir.mkdir(parents=True)
        (module_dir / "__init__.py").write_text((template / "api.py.in").read_text())
        shutil.copy2(root / "LICENSE", output / "LICENSE")
        shutil.copy2(template / "install.py.in", output / "install.py")
        shutil.copy2(template / "test_api.py.in", output / "test_api.py")
        (output / "README.md").write_text((template / "README.md.in").read_text().replace(
            "@TITLE@", config["title"]).replace("@LIMITATIONS@", config["limitations"]).replace(
            "@MODULE@", module))
        version = projects["matrix-link"]["version"]
        requirements = []
        for name, project in sorted(projects.items()):
            suffix = "[" + ",".join(extras[name]) + "]" if extras[name] else ""
            requirements.append(f"{name}{suffix}=={project['version']}")
        (output / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools==84.0.0", "wheel==0.48.0"]\n'
            'build-backend = "setuptools.build_meta"\n\n[project]\n'
            f'name = {json.dumps(config["distribution"])}\nversion = {json.dumps(version)}\n'
            'requires-python = ">=3.11"\nlicense = {file = "LICENSE"}\n'
            f'dependencies = {json.dumps(requirements)}\n\n'
            '[project.optional-dependencies]\nqualification = ["pytest>=8,<9"]\n\n'
            '[tool.setuptools.packages.find]\nwhere = ["src"]\n'
        )
        record = {
            "schema": "matrix.link.standalone.source.v1", "profile": profile,
            "presentation": config["title"], "module": module,
            "source_mode": "working-tree", "parent_head_context_only": head,
            "selected_git_status": status, "working_source_explicitly_acknowledged": True,
            "components": {name: project["version"] for name, project in sorted(projects.items())},
            "selected_extras": extras, "install_requirements": requirements,
            "canonical_exports": config["exports"], "parent_tests": tests,
            "test_fixtures": config.get("fixtures", []),
            "source_files": before, "materialized_symlink_targets": aliases,
            "limitations": config["limitations"],
            "qualification": {"scientific_tests_run": False, "installed_tests_run": False,
                              "current_source_freeze_qualified": False},
            "inventory_policy": "git tracked plus nonignored untracked; no build/cache/native binaries; selected in-tree file aliases materialized",
        }
        # The installed facade needs only its API map, not repository inventories.
        facade = {key: record[key] for key in ("profile", "module", "canonical_exports", "limitations")}
        (module_dir / "profile.json").write_text(json.dumps(facade, indent=2) + "\n")
        (output / "pyproject.toml").write_text((output / "pyproject.toml").read_text() +
            f'\n[tool.setuptools.package-data]\n{module} = ["profile.json"]\n')
        record["files"] = {
            str(path.relative_to(output)): digest(path)
            for path in sorted(output.rglob("*")) if path.is_file()
        }
        (output / "source-manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    except BaseException:
        # Preserve evidence for review; no partial export is installable without its manifest.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("link", "ts", "composite", "fast"))
    parser.add_argument("output", type=Path, help="New standalone/ child of the chosen destination")
    parser.add_argument("--working-source", action="store_true", help="Acknowledge uncommitted source snapshot")
    args = parser.parse_args()
    record = export(ROOT, args.output, args.profile, working_source=args.working_source)
    print(json.dumps({"profile": args.profile, "components": len(record["components"]),
                      "manifest": str(args.output / "source-manifest.json")}))


if __name__ == "__main__":
    main()
