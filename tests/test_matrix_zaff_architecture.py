from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np
import pytest


_FORBIDDEN_RUNTIME_ROOTS = {
    "matrix_apoc",
    "matrix_architect",
    "matrix_gaussian",
    "matrix_link",
    "matrix_mifune",
    "matrix_oracle",
    "matrix_qm",
    "matrix_sentinel",
    "matrix_xtb",
}

_RUNTIME_CONSUMER_PACKAGES = (
    "matrix-core",
    "matrix-cypher",
    "matrix-link",
    "matrix-mifune",
    "matrix-sentinel",
    "matrix-trinity",
    "matrix-zaff",
)

_ARCHITECT_RUNTIME_FACADES = {
    "bmatrix_derivative",
    "bonded",
    "charge_response",
    "confinement",
    "cpcm",
    "dynamic_nonbonded",
    "local_charge_electrostatics",
    "mifune_water",
    "nonbonded",
    "polarization",
    "primitive_second_derivative",
    "property_surface",
    "radial",
    "ring_puckering",
    "seed_runtime",
    "sonic_runtime",
    "surface_fit",
    "tip3p_fb",
    "variational_cavity",
}


def test_canonical_matrix_sources_do_not_import_oracle_compatibility_namespaces():
    repository = Path(__file__).resolve().parents[1]
    violations: list[str] = []
    canonical_roots = sorted((repository / "packages").glob("*/src/matrix_*"))
    paths = sorted(path for root in canonical_roots for path in root.rglob("*.py"))
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
                modules = (node.module,)
            else:
                continue
            for module in modules:
                root = module.split(".", 1)[0]
                if root == "oracle" or root.startswith("oracle_"):
                    violations.append(f"{path.relative_to(repository)}:{node.lineno}: {module}")
    assert violations == []


def test_matrix_core_does_not_import_scientific_packages() -> None:
    repository = Path(__file__).resolve().parents[1]
    source_root = repository / "packages" / "matrix-core" / "src" / "matrix_core"
    violations: list[str] = []
    for path in sorted(source_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                modules = (node.module,)
            else:
                continue
            for module in modules:
                root = module.split(".", 1)[0]
                if root.startswith("matrix_") and root != "matrix_core":
                    violations.append(f"{path.relative_to(repository)}:{node.lineno}: {module}")
    assert violations == []


def test_resident_zaff_runtime_has_no_construction_or_orchestration_imports():
    source_root = (
        Path(__file__).resolve().parents[1] / "packages" / "matrix-zaff" / "src" / "matrix_zaff"
    )
    violations: list[str] = []
    for path in sorted(source_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: tuple[str, ...]
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                modules = (node.module,)
            else:
                continue
            for module in modules:
                root = module.split(".", 1)[0]
                if root in _FORBIDDEN_RUNTIME_ROOTS:
                    violations.append(f"{path.relative_to(source_root)}:{node.lineno}: {module}")
    assert violations == []


def test_runtime_consumers_do_not_import_matrix_architect():
    repository = Path(__file__).resolve().parents[1]
    violations: list[str] = []
    for package in _RUNTIME_CONSUMER_PACKAGES:
        source_root = repository / "packages" / package / "src"
        for path in sorted(source_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = tuple(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    modules = (node.module,)
                else:
                    continue
                if any(module.split(".", 1)[0] == "matrix_architect" for module in modules):
                    violations.append(f"{path.relative_to(repository)}:{node.lineno}")
    assert violations == []


def test_runtime_consumers_do_not_depend_on_matrix_architect():
    repository = Path(__file__).resolve().parents[1]
    violations: list[str] = []
    for package in _RUNTIME_CONSUMER_PACKAGES:
        pyproject = repository / "packages" / package / "pyproject.toml"
        if not pyproject.is_file():
            continue
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        requirement_groups = {
            "dependencies": project.get("dependencies", ()),
            **project.get("optional-dependencies", {}),
        }
        for group, requirements in requirement_groups.items():
            if any(
                str(requirement).split("[", 1)[0].split("=", 1)[0] == "matrix-architect"
                for requirement in requirements
            ):
                violations.append(f"{package}:{group}")
    assert violations == []


def test_architect_implementation_bypasses_its_runtime_compatibility_facades():
    repository = Path(__file__).resolve().parents[1]
    source_root = repository / "packages" / "matrix-architect" / "src" / "matrix_architect"
    excluded = {"__init__.py", *{f"{name}.py" for name in _ARCHITECT_RUNTIME_FACADES}}
    violations: list[str] = []
    for path in sorted(source_root.glob("*.py")):
        if path.name in excluded:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 1
                and node.module in _ARCHITECT_RUNTIME_FACADES
            ):
                violations.append(f"{path.relative_to(repository)}:{node.lineno}: .{node.module}")
    assert violations == []


def test_architect_seed_boundary_reuses_canonical_zaff_runtime() -> None:
    import matrix_architect.seed_runtime as architect_seed
    import matrix_zaff.seed_runtime as zaff_seed

    for name in (
        "ZaffSeedCoverageError",
        "ZaffSeedDynamicsRuntime",
        "ZaffSeedEvaluation",
        "evaluate_zaff_fast_rigid_torsional_batch_energies",
        "evaluate_zaff_seed_model",
    ):
        assert getattr(architect_seed, name) is getattr(zaff_seed, name)

    source = Path(architect_seed.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=architect_seed.__file__)
    definitions = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert definitions.isdisjoint(
        {
            "ZaffSeedCoverageError",
            "ZaffSeedDynamicsRuntime",
            "ZaffSeedEvaluation",
            "evaluate_zaff_fast_rigid_torsional_batch_energies",
            "evaluate_zaff_seed_model",
        }
    )


def test_architect_library_reuses_canonical_zaff_read_contract() -> None:
    import matrix_architect.library as architect_library
    import matrix_zaff.library as zaff_library

    for name in (
        "ZAFF_LIBRARY_SCHEMA",
        "ZAFF_RESOLUTION_SCHEMA",
        "ZaffLibraryResolution",
        "default_zaff_library_path",
        "explicit_zaff_resolution",
        "list_zaff_monomers",
        "resolve_zaff_force_field",
        "resolve_zaff_monomer",
        "zaff_molecule_fingerprint",
    ):
        assert getattr(architect_library, name) is getattr(zaff_library, name)


@pytest.mark.parametrize(
    ("function", "atoms", "mode"),
    (
        ("R", (1, 2), 0),
        ("A", (1, 2, 3), 0),
        ("D", (1, 2, 3, 4), 0),
        ("L", (1, 2, 3), -1),
        ("L", (1, 2, 3), -2),
        ("U", (1, 2, 3, 4), 0),
    ),
)
def test_basic_zaff_primitive_second_derivatives_match_general_runtime(
    function: str,
    atoms: tuple[int, ...],
    mode: int,
):
    from matrix_zaff.primitive_second_derivative import (
        analytic_primitive_second_derivative,
    )
    from matrix_zaff.basic_primitive_derivative import (
        analytic_basic_primitive_hessian_vector,
        analytic_basic_primitive_second_derivative,
    )

    coordinates = np.asarray(
        [
            [0.1, -0.2, 0.3],
            [1.2, 0.1, -0.1],
            [1.8, 1.0, 0.4],
            [2.6, 1.3, 1.2],
        ]
    )
    primitive = SimpleNamespace(
        function=function,
        atoms=atoms,
        ref_atoms=(),
        frame_atoms=(),
        ref_frame_atoms=(),
        mode=mode,
        identifier=f"BASIC_{function}",
    )
    expected = analytic_primitive_second_derivative(primitive, coordinates)
    actual = analytic_basic_primitive_second_derivative(primitive, coordinates)
    dimension = coordinates.size

    def dense(entries):
        result = np.zeros((dimension, dimension))
        for row, column, value in entries:
            result[row, column] = value
        return result

    np.testing.assert_allclose(
        dense(actual.entries),
        dense(expected.entries),
        rtol=0.0,
        atol=1.0e-13,
    )
    direction = np.linspace(-0.03, 0.04, dimension).reshape(coordinates.shape)
    np.testing.assert_allclose(
        analytic_basic_primitive_hessian_vector(
            primitive,
            coordinates,
            direction,
        ),
        dense(actual.entries) @ direction.reshape(-1),
        rtol=0.0,
        atol=1.0e-13,
    )


def test_guarded_exppe_join_is_finite_without_recursive_roundoff() -> None:
    from matrix_zaff.radial import ExpPEPotential
    from matrix_zaff.seed_runtime import _guarded_exppe_derivatives

    radial = ExpPEPotential(epsilon=0.002, r_min=1.35, alpha=8.0)
    for distance in (0.10, 0.24 * radial.r_min, 0.36 * radial.r_min):
        values = _guarded_exppe_derivatives(radial, distance, radial.r_min)
        assert np.all(np.isfinite(values))
