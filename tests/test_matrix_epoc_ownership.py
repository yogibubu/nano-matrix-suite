"""Architecture gates for exclusive EPOC scientific ownership."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EPOC_IMPLEMENTATION_NAMES = {
    "CPCMConfinement",
    "CPCMReactionField",
    "EllipsoidalASCReactionField",
    "EllipsoidalVdwConfinement",
    "VariationalEllipsoidFunctional",
    "cpcm_confinement_from_record",
    "cpcm_confinement_to_record",
    "ellipsoidal_molecular_constraint_violation",
    "ellipsoidal_repulsive_site_boundary",
    "vdw_confinement_from_record",
    "vdw_confinement_to_record",
}


def test_epoc_scientific_implementations_have_one_package_owner() -> None:
    violations: list[str] = []
    for path in sorted((ROOT / "packages").glob("*/src/**/*.py")):
        if "packages/matrix-epoc/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in EPOC_IMPLEMENTATION_NAMES:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.name}")
    assert violations == []


def test_consumers_do_not_import_legacy_epoc_implementation_modules() -> None:
    legacy_modules = {
        "matrix_zaff.cpcm",
        "matrix_zaff.confinement",
        "matrix_zaff.variational_cavity",
        "matrix_architect.cpcm",
        "matrix_architect.confinement",
        "matrix_architect.variational_cavity",
    }
    compatibility_packages = {"matrix-zaff", "matrix-architect"}
    violations: list[str] = []
    for path in sorted((ROOT / "packages").glob("*/src/**/*.py")):
        package = path.relative_to(ROOT / "packages").parts[0]
        if package in compatibility_packages:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            imported = ({module} if module is not None else set()) | set(names)
            if imported & legacy_modules:
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert violations == []
