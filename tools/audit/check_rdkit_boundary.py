"""Enforce the single optional RDKit fallback boundary."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]
ALLOWED_IMPORT_OWNER = Path("packages/matrix-switch/src/matrix_switch/rdkit_fallback.py")
ALLOWED_REQUIREMENT_OWNER = Path("packages/matrix-switch/pyproject.toml")
PINNED_REQUIREMENT = "rdkit==2026.3.5"
ACTIVE_PYTHON_ROOTS = ("benchmarks", "packages", "scripts", "tools", "tests")
IGNORED_DIRECTORY_NAMES = {"build", "dist", "__pycache__", ".venv"}
# This benchmark is outside the stable tool suite and distribution.
EXPERIMENTAL_PYTHON_ROOTS = {Path("benchmarks/matrix_gfn2_tblite_scaling")}


def violations(root: Path = ROOT) -> list[str]:
    """Return every direct import or dependency outside the canonical owner."""

    errors: list[str] = []
    for directory in ACTIVE_PYTHON_ROOTS:
        for path in sorted((root / directory).rglob("*.py")):
            if any(part in IGNORED_DIRECTORY_NAMES for part in path.parts):
                continue
            relative = path.relative_to(root)
            if any(relative.is_relative_to(experimental) for experimental in EXPERIMENTAL_PYTHON_ROOTS):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
            except SyntaxError as exc:
                errors.append(f"{relative}:{exc.lineno}: cannot audit invalid Python")
                continue
            for node in ast.walk(tree):
                imported = _rdkit_import(node)
                if imported is not None and relative != ALLOWED_IMPORT_OWNER:
                    errors.append(
                        f"{relative}:{node.lineno}: direct RDKit import {imported!r}; "
                        f"use {ALLOWED_IMPORT_OWNER}"
                    )
    for path in sorted((root / "packages").glob("*/pyproject.toml")):
        relative = path.relative_to(root)
        project = tomllib.loads(path.read_text(encoding="utf-8")).get("project", {})
        groups = {"dependencies": project.get("dependencies", [])}
        groups.update(project.get("optional-dependencies", {}))
        for group, requirements in groups.items():
            for requirement in requirements:
                normalized = str(requirement).strip().casefold()
                if not normalized.startswith("rdkit"):
                    continue
                if (
                    relative != ALLOWED_REQUIREMENT_OWNER
                    or group != "rdkit-fallback"
                    or normalized != PINNED_REQUIREMENT
                ):
                    errors.append(
                        f"{relative}: RDKit requirement {requirement!r} is outside the "
                        "pinned matrix-switch fallback extra"
                    )
    return errors


def _rdkit_import(node: ast.AST) -> str | None:
    if isinstance(node, ast.Import):
        return next((item.name for item in node.names if item.name == "rdkit" or item.name.startswith("rdkit.")), None)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        return module if module == "rdkit" or module.startswith("rdkit.") else None
    if not isinstance(node, ast.Call) or not node.args:
        return None
    function = node.func
    dynamic_import = isinstance(function, ast.Name) and function.id == "__import__"
    dynamic_import = dynamic_import or (
        isinstance(function, ast.Attribute)
        and function.attr == "import_module"
    )
    if not dynamic_import:
        return None
    argument = node.args[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        module = argument.value
        return module if module == "rdkit" or module.startswith("rdkit.") else None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    found = violations(args.root.resolve())
    if found:
        print("RDKit boundary violations:")
        print("\n".join(found))
        return 1
    print(
        "RDKit boundary clean: SWITCH-primary; one lazy, pinned optional fallback owner"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
