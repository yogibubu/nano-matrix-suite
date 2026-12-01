from __future__ import annotations

import json

import numpy as np
import pytest


def test_weighted_constrained_fit_preserves_fixed_qm_terms_and_round_trips() -> None:
    from matrix_architect import (
        ArchitectLinearConstraint,
        ArchitectLinearFitProblem,
        ArchitectLinearFitResult,
        fit_architect_linear_surface,
    )

    points = np.linspace(-2.0, 2.0, 9)
    design = np.column_stack((np.ones_like(points), points, points**2))
    observations = design @ np.asarray([2.0, 1.0, 2.0])
    problem = ArchitectLinearFitProblem(
        coefficient_labels=("exact_QM", "linear", "quadratic"),
        design_matrix=design,
        observations=observations,
        observation_labels=tuple(f"point_{index}" for index in range(len(points))),
        base_weights=np.linspace(1.0, 2.0, len(points)),
        weight_components={
            "property": np.full(len(points), 0.5),
            "level": np.linspace(0.8, 1.2, len(points)),
        },
        fixed_coefficients={"exact_QM": 2.0},
        constraints=(
            ArchitectLinearConstraint(
                "local_sum",
                {"linear": 1.0, "quadratic": 1.0},
                3.0,
            ),
        ),
    )
    restored_problem = ArchitectLinearFitProblem.from_dict(problem.to_dict())
    assert restored_problem.to_dict() == problem.to_dict()
    result = fit_architect_linear_surface(restored_problem)

    np.testing.assert_allclose(result.coefficients, [2.0, 1.0, 2.0], atol=1.0e-12)
    assert result.coefficient_map["exact_QM"] == 2.0
    assert result.diagnostics.maximum_constraint_error < 1.0e-13
    assert result.diagnostics.constraint_rank == 1
    assert result.diagnostics.numerical_rank == 1
    assert result.covariance[0, 0] == 0.0
    constraint_row = np.asarray([0.0, 1.0, 1.0])
    np.testing.assert_allclose(constraint_row @ result.covariance, 0.0, atol=1.0e-14)
    assert result.metadata["fixed_coefficients_preserved_exactly"] is True
    assert result.metadata["weight_components"]["property"]["minimum"] == 0.5
    restored_result = ArchitectLinearFitResult.from_dict(result.to_dict())
    assert restored_result.to_dict() == result.to_dict()


def test_weight_components_and_zero_weight_rows_are_auditable() -> None:
    from matrix_architect import ArchitectLinearFitProblem, fit_architect_linear_surface

    problem = ArchitectLinearFitProblem(
        coefficient_labels=("offset",),
        design_matrix=np.ones((3, 1)),
        observations=np.asarray([0.0, 2.0, 1000.0]),
        observation_labels=("left", "right", "excluded"),
        weight_components={"point_selection": np.asarray([1.0, 1.0, 0.0])},
    )
    result = fit_architect_linear_surface(problem)
    assert result.coefficients[0] == pytest.approx(1.0)
    assert result.total_weights.tolist() == [1.0, 1.0, 0.0]
    assert result.leverage[2] == 0.0
    assert result.diagnostics.zero_weight_observations == ("excluded",)
    assert result.diagnostics.positive_weight_count == 2


def test_rank_deficiency_reports_null_combination_and_identifiability() -> None:
    from matrix_architect import ArchitectLinearFitProblem, fit_architect_linear_surface

    values = np.linspace(-1.0, 1.0, 7)
    problem = ArchitectLinearFitProblem(
        coefficient_labels=("term_a", "term_b"),
        design_matrix=np.column_stack((values, values)),
        observations=2.0 * values,
    )
    result = fit_architect_linear_surface(problem)
    np.testing.assert_allclose(result.coefficients, [1.0, 1.0], atol=1.0e-12)
    assert result.diagnostics.rank_deficient is True
    assert result.diagnostics.numerical_rank == 1
    assert result.diagnostics.full_condition_number is None
    assert len(result.diagnostics.weak_parameter_combinations) == 1
    weak = result.diagnostics.weak_parameter_combinations[0]
    assert abs(weak["term_a"]) == pytest.approx(1.0)
    assert weak["term_a"] == pytest.approx(-weak["term_b"])
    np.testing.assert_allclose(
        result.diagnostics.parameter_identifiability, [0.5, 0.5], atol=1.0e-12
    )
    assert np.sum(result.leverage) == pytest.approx(1.0)


def test_underdetermined_and_fully_constrained_limits_are_explicit() -> None:
    from matrix_architect import (
        ArchitectLinearConstraint,
        ArchitectLinearFitProblem,
        fit_architect_linear_surface,
    )

    underdetermined = fit_architect_linear_surface(
        ArchitectLinearFitProblem(
            coefficient_labels=("a", "b", "c"),
            design_matrix=np.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
            observations=np.asarray([2.0, 3.0]),
        )
    )
    np.testing.assert_allclose(underdetermined.predicted, [2.0, 3.0])
    assert underdetermined.diagnostics.numerical_rank == 2
    assert underdetermined.diagnostics.rank_deficient is True
    assert len(underdetermined.diagnostics.weak_parameter_combinations) == 1

    fully_constrained = fit_architect_linear_surface(
        ArchitectLinearFitProblem(
            coefficient_labels=("a", "b"),
            design_matrix=np.eye(2),
            observations=np.asarray([100.0, -100.0]),
            constraints=(
                ArchitectLinearConstraint("fix_a", {"a": 1.0}, 2.0),
                ArchitectLinearConstraint("fix_b", {"b": 1.0}, 3.0),
            ),
        )
    )
    np.testing.assert_allclose(fully_constrained.coefficients, [2.0, 3.0])
    assert fully_constrained.diagnostics.free_dimension_after_constraints == 0
    assert fully_constrained.diagnostics.numerical_rank == 0
    assert fully_constrained.diagnostics.maximum_constraint_error < 1.0e-14


def test_absolute_and_relative_covariance_are_both_retained() -> None:
    from matrix_architect import ArchitectLinearFitProblem, fit_architect_linear_surface

    values = np.arange(6.0)
    design = np.column_stack((np.ones_like(values), values))
    observations = np.asarray([1.0, 3.2, 4.8, 7.3, 8.7, 11.4])
    result = fit_architect_linear_surface(
        ArchitectLinearFitProblem(
            coefficient_labels=("offset", "slope"),
            design_matrix=design,
            observations=observations,
            uncertainty_scale="reduced_chi_square",
        )
    )
    scale = result.diagnostics.reduced_chi_square
    assert scale is not None
    np.testing.assert_allclose(
        result.covariance_reduced_chi_square,
        result.covariance_absolute * scale,
    )
    np.testing.assert_allclose(result.covariance, result.covariance_reduced_chi_square)
    assert np.all(np.diag(result.correlation) == 1.0)


@pytest.mark.parametrize(
    "constraints",
    [
        (("fixed_mismatch", {"a": 1.0}, 2.0),),
        (
            ("first", {"a": 1.0, "b": 1.0}, 1.0),
            ("inconsistent_duplicate", {"a": 2.0, "b": 2.0}, 3.0),
        ),
    ],
)
def test_inconsistent_exact_constraints_fail_loudly(constraints) -> None:
    from matrix_architect import (
        ArchitectLinearConstraint,
        ArchitectLinearFitProblem,
        fit_architect_linear_surface,
    )

    rows = tuple(ArchitectLinearConstraint(*values) for values in constraints)
    problem = ArchitectLinearFitProblem(
        coefficient_labels=("a", "b"),
        design_matrix=np.eye(2),
        observations=np.ones(2),
        fixed_coefficients={"a": 1.0} if len(rows) == 1 else {},
        constraints=rows,
    )
    with pytest.raises(ValueError, match="constraint"):
        fit_architect_linear_surface(problem)


def test_architect_fit_surface_cli_writes_diagnostics(tmp_path, capsys) -> None:
    from matrix_architect import ArchitectLinearFitProblem
    from matrix_architect.cli import main

    problem = ArchitectLinearFitProblem(
        coefficient_labels=("offset", "slope"),
        design_matrix=np.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]),
        observations=np.asarray([2.0, 5.0, 8.0]),
    )
    source = tmp_path / "problem.json"
    target = tmp_path / "result.json"
    source.write_text(json.dumps(problem.to_dict()), encoding="utf-8")
    assert main(["fit-surface", str(source), "--output", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["coefficient_map"] == pytest.approx({"offset": 2.0, "slope": 3.0})
    assert payload["diagnostics"]["rank_deficient"] is False
    assert "max constraint error" in capsys.readouterr().out
