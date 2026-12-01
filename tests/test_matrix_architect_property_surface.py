from __future__ import annotations

import json

import numpy as np
import pytest

from matrix_architect import (
    ArchitectLinearConstraint,
    ArchitectPropertyComponent,
    ArchitectPropertySurfaceProblem,
    ArchitectPropertySurfaceResult,
    evaluate_architect_property_surface,
    fit_architect_property_surface,
)
from matrix_architect.cli import main as architect_main


def _dipole_problem() -> ArchitectPropertySurfaceProblem:
    q = np.array([-1.0, 0.0, 1.0, 2.0])
    design = np.column_stack((np.ones_like(q), q, q**2))
    return ArchitectPropertySurfaceProblem(
        property_name="dipole_moment",
        representation="cartesian_vector",
        basis_labels=("1", "q", "q2"),
        design_matrix=design,
        point_labels=("m1", "zero", "p1", "p2"),
        components=(
            ArchitectPropertyComponent(
                label="x",
                units="debye",
                observations=1.0 + 2.0 * q,
                fixed_coefficients={"q2": 0.0},
                weight_components={"property": np.array([1.0, 1.0, 1.0, 0.5])},
            ),
            ArchitectPropertyComponent(
                label="y",
                units="debye",
                observations=np.zeros_like(q),
                fixed_coefficients={"1": 0.0, "q": 0.0, "q2": 0.0},
            ),
            ArchitectPropertyComponent(
                label="z",
                units="debye",
                observations=1.0 - 2.0 * q,
                constraints=(
                    ArchitectLinearConstraint(
                        name="no_quadratic",
                        coefficients={"q2": 1.0},
                        target=0.0,
                    ),
                ),
            ),
        ),
        coupled_constraints=(
            ArchitectLinearConstraint(
                name="opposite_linear_response",
                coefficients={"x::q": 1.0, "z::q": 1.0},
                target=0.0,
            ),
        ),
    )


def test_vector_property_surface_supports_exact_cross_component_constraints():
    result = fit_architect_property_surface(_dipole_problem())
    assert result.coefficient_maps["x"] == pytest.approx({"1": 1.0, "q": 2.0, "q2": 0.0})
    assert result.coefficient_maps["y"] == pytest.approx({"1": 0.0, "q": 0.0, "q2": 0.0})
    assert result.coefficient_maps["z"] == pytest.approx({"1": 1.0, "q": -2.0, "q2": 0.0})
    assert result.linear_fit.diagnostics.maximum_constraint_error < 1.0e-12
    assert result.linear_fit.diagnostics.fixed_coefficient_count == 4
    assert result.linear_fit.diagnostics.constraint_count == 2


def test_property_surface_serialization_and_analytic_derivatives():
    problem = _dipole_problem()
    restored_problem = ArchitectPropertySurfaceProblem.from_dict(problem.to_dict())
    result = fit_architect_property_surface(restored_problem)
    restored_result = ArchitectPropertySurfaceResult.from_dict(result.to_dict())
    evaluation = evaluate_architect_property_surface(
        restored_result,
        [1.0, 0.25, 0.25**2],
        basis_jacobian=np.array([[0.0], [1.0], [0.5]]),
        basis_hessian=np.array([[[0.0]], [[0.0]], [[2.0]]]),
    )
    assert evaluation.values == pytest.approx([1.5, 0.0, 0.5])
    assert evaluation.jacobian[:, 0] == pytest.approx([2.0, 0.0, -2.0])
    assert evaluation.hessian[:, 0, 0] == pytest.approx([0.0, 0.0, 0.0])


def test_property_surface_cli_writes_auditable_result(tmp_path):
    source = tmp_path / "property_problem.json"
    output = tmp_path / "property_result.json"
    source.write_text(json.dumps(_dipole_problem().to_dict()), encoding="utf-8")
    assert architect_main(
        ["fit-property-surface", str(source), "--output", str(output)]
    ) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["property_name"] == "dipole_moment"
    assert payload["component_labels"] == ["x", "y", "z"]
    assert payload["linear_fit"]["diagnostics"]["maximum_constraint_error"] < 1.0e-12
