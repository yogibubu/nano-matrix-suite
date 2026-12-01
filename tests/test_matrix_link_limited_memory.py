from __future__ import annotations

import json
import sys

import numpy as np
import pytest


def test_sonic_sh_compliance_action_keeps_nonorthogonal_couplings_matrix_free():
    from scipy.sparse import csr_matrix
    from matrix_link.optimizer import _sparse_primitive_compliance_action

    coefficients = csr_matrix(np.asarray([[1.0, 0.0], [1.0, 1.0]]))
    action, audit = _sparse_primitive_compliance_action(
        coefficients,
        np.asarray([2.0, 4.0]),
    )

    expected = coefficients.toarray() @ np.diag([0.5, 0.25]) @ coefficients.toarray().T
    np.testing.assert_allclose(action(np.asarray([2.0, -1.0])), expected @ [2.0, -1.0])
    assert audit["formula"] == "C K^-1 C^T"
    assert audit["dense_matrix_materialized"] is False
    assert audit["stored_float_count"] == coefficients.nnz + 2

from matrix_link.optimizer_limited_memory import (
    LBFGS_STATE_SCHEMA,
    LimitedMemoryBFGS,
    estimated_dense_working_set_bytes,
    select_minimum_step_model,
)


def _explicit_inverse_bfgs(
    dimension: int,
    steps: list[np.ndarray],
    gradient_differences: list[np.ndarray],
) -> np.ndarray:
    newest_step = steps[-1]
    newest_difference = gradient_differences[-1]
    scale = float(newest_step @ newest_difference) / float(
        newest_difference @ newest_difference
    )
    inverse = np.eye(dimension) * scale
    identity = np.eye(dimension)
    for step, gradient_difference in zip(steps, gradient_differences, strict=True):
        rho = 1.0 / float(step @ gradient_difference)
        inverse = (
            (identity - rho * np.outer(step, gradient_difference))
            @ inverse
            @ (identity - rho * np.outer(gradient_difference, step))
            + rho * np.outer(step, step)
        )
    return inverse


def _explicit_hessian_bfgs(
    initial: np.ndarray,
    steps: list[np.ndarray],
    gradient_differences: list[np.ndarray],
) -> np.ndarray:
    hessian = np.asarray(initial, dtype=float).copy()
    for step, difference in zip(steps, gradient_differences, strict=True):
        hessian_step = hessian @ step
        hessian = (
            hessian
            - np.outer(hessian_step, hessian_step) / float(step @ hessian_step)
            + np.outer(difference, difference) / float(step @ difference)
        )
    return hessian


def test_two_loop_matches_explicit_inverse_bfgs_product():
    state = LimitedMemoryBFGS(dimension=3, max_history=4)
    steps = [np.array([1.0, 0.1, 0.0]), np.array([0.0, 0.7, 0.2])]
    curvature = np.diag([2.0, 3.0, 4.0])
    differences = [curvature @ step for step in steps]
    for step, difference in zip(steps, differences, strict=True):
        assert state.update(step, difference) == "accepted"

    gradient = np.array([0.3, -0.5, 0.8])
    result = state.direction(gradient)
    expected = -_explicit_inverse_bfgs(3, steps, differences) @ gradient

    assert result.status == "lbfgs_two_loop"
    assert result.directional_derivative < 0.0
    assert result.step == pytest.approx(expected, abs=1.0e-12)


def test_direct_hessian_operator_matches_dense_bfgs_replay():
    state = LimitedMemoryBFGS(dimension=3, max_history=4)
    steps = [np.array([1.0, 0.1, 0.0]), np.array([0.0, 0.7, 0.2])]
    physical = np.diag([2.0, 3.0, 4.0])
    differences = [physical @ step for step in steps]
    for step, difference in zip(steps, differences, strict=True):
        assert state.update(step, difference) == "accepted"
    initial = np.diag([1.2, 1.5, 1.8])
    expected = _explicit_hessian_bfgs(initial, steps, differences)
    action = state.hessian_operator(
        initial_hessian_action=lambda vector: initial @ vector
    )
    vector = np.array([0.3, -0.5, 0.8])
    assert action(vector) == pytest.approx(expected @ vector)


def test_history_is_bounded_and_bad_curvature_is_skipped():
    state = LimitedMemoryBFGS(dimension=2, max_history=2)
    assert state.update([1.0, 0.0], [1.0, 0.0]) == "accepted"
    assert state.update([0.0, 1.0], [0.0, 2.0]) == "accepted"
    assert state.update([1.0, 1.0], [2.0, 3.0]) == "accepted"
    assert len(state.steps) == 2
    assert state.steps[0] == pytest.approx([0.0, 1.0])

    assert state.update([1.0, 0.0], [-1.0, 0.0]) == "skipped_curvature_gate"
    assert len(state.steps) == 2
    assert state.skipped_updates == 1

    assert state.update(
        [1.0e-8, 0.0],
        [1.0, 0.0],
    ) == "skipped_curvature_gate"
    assert len(state.steps) == 2


def test_masked_direction_and_empty_history_are_descent_safe():
    state = LimitedMemoryBFGS(dimension=3)
    result = state.direction([1.0, -2.0, 4.0], active_mask=[True, False, True])
    assert result.status == "scaled_steepest_descent"
    assert result.step == pytest.approx([-1.0, 0.0, -4.0])
    assert result.directional_derivative < 0.0


def test_two_loop_accepts_a_matrix_free_initial_inverse_action():
    state = LimitedMemoryBFGS(dimension=3, max_history=4)
    diagonal_inverse = np.asarray([0.5, 0.25, 0.125])
    gradient = np.asarray([1.0, -2.0, 4.0])

    initial = state.direction(
        gradient,
        initial_inverse_action=lambda vector: diagonal_inverse * vector,
    )

    assert initial.status == "davidson_preconditioned_steepest_descent"
    assert initial.step == pytest.approx(-diagonal_inverse * gradient)
    assert initial.directional_derivative < 0.0


def test_davidson_root_count_only_deflates_residual_controlled_krylov_solve():
    from matrix_link.sycart_matrix_free import davidson_inverse_preconditioner

    diagonal = np.asarray([0.015, 0.08, 0.7, 3.0])

    def project(vector):
        projected = np.asarray(vector, dtype=float).copy()
        projected[-1] = 0.0
        return projected

    def operator(vector):
        return project(diagonal * project(vector))

    inverse = davidson_inverse_preconditioner(
        operator,
        project,
        dimension=4,
        active_rank=3,
        roots=1,
        eigenvalue_floor=0.01,
        baseline_curvature=0.5,
        convergence=1.0e-12,
        krylov_relative_tolerance=1.0e-11,
        krylov_maximum_iterations=16,
    )
    rhs = np.asarray([0.2, -0.4, 0.7, 9.0])
    result = inverse.apply(rhs)
    expected = np.asarray(
        [rhs[0] / 0.025, rhs[1] / 0.09, rhs[2] / 0.71, 0.0]
    )

    assert inverse.eigenvectors.shape == (4, 1)
    assert result == pytest.approx(expected, rel=1.0e-9, abs=1.0e-11)

    refreshed = davidson_inverse_preconditioner(
        operator,
        project,
        dimension=4,
        active_rank=3,
        roots=1,
        maximum_iterations=2,
        eigenvalue_floor=0.01,
        baseline_curvature=0.5,
        convergence=1.0e-12,
        krylov_relative_tolerance=1.0e-11,
        krylov_maximum_iterations=16,
        initial_vectors=inverse.eigenvectors,
    )
    assert refreshed.eigenvectors.shape == (4, 1)
    assert refreshed.apply(rhs) == pytest.approx(expected, rel=1.0e-9, abs=1.0e-11)


def test_projected_primitive_hessian_compiled_sparse_action_matches_dense():
    from matrix_link.sycart_matrix_free import ProjectedPrimitiveHessianOperator
    from matrix_smith import SparseBMatrix

    runtime = type(
        "IdentityRuntime",
        (),
        {
            "cartesian_dimension": 4,
            "active_rank": 4,
            "stored_value_count": 0,
            "project": staticmethod(lambda vector: np.asarray(vector, dtype=float)),
        },
    )()
    dense_b = np.asarray(
        [
            [1.0, 0.0, -0.5, 0.0],
            [0.0, 2.0, 0.0, 0.25],
            [0.1, 0.0, 0.0, 1.0],
        ]
    )
    curvatures = np.asarray([0.3, 0.7, 1.2])
    operator = ProjectedPrimitiveHessianOperator(
        runtime=runtime,
        b_matrix=SparseBMatrix.from_dense(dense_b),
        curvatures=curvatures,
    )
    vector = np.asarray([0.2, -0.5, 0.8, 1.1])

    expected = dense_b.T @ (curvatures * (dense_b @ vector))
    assert operator.matvec(vector) == pytest.approx(expected, abs=1.0e-14)
    assert operator.stored_value_count < 8 * dense_b.size


def test_epoch_change_clears_history_once():
    state = LimitedMemoryBFGS(dimension=2, chart_epoch=3, electronic_tier="loose")
    assert state.update([1.0, 0.0], [2.0, 0.0]) == "accepted"
    assert not state.reset_epoch(chart_epoch=3, electronic_tier="loose")
    assert len(state.steps) == 1
    assert state.reset_epoch(chart_epoch=4, electronic_tier="tight")
    assert state.steps == []
    assert state.gradient_differences == []


def test_rejected_direction_can_clear_history_without_changing_epoch():
    state = LimitedMemoryBFGS(
        dimension=2,
        chart_epoch=3,
        electronic_tier="protocol",
    )
    assert state.update([1.0, 0.0], [2.0, 0.0]) == "accepted"
    assert state.clear_history() == 1
    assert state.clear_history() == 0
    assert state.chart_epoch == 3
    assert state.electronic_tier == "protocol"


def test_equivalent_chart_change_transports_limited_memory_secants():
    state = LimitedMemoryBFGS(
        dimension=2,
        max_history=3,
        chart_epoch=2,
        electronic_tier="protocol",
    )
    step = np.asarray([0.4, -0.2])
    difference = np.asarray([0.8, -0.6])
    assert state.update(step, difference) == "accepted"

    step_transform = np.diag([2.0, 0.5])
    covector_transform = np.diag([0.5, 2.0])
    retained = state.transport_epoch(
        step_transform,
        covector_transform,
        chart_epoch=3,
        electronic_tier="protocol",
    )

    assert retained == 1
    assert state.chart_epoch == 3
    assert state.steps[0] == pytest.approx(step_transform @ step)
    assert state.gradient_differences[0] == pytest.approx(
        covector_transform @ difference
    )
    assert float(state.steps[0] @ state.gradient_differences[0]) == pytest.approx(
        float(step @ difference)
    )


def test_chart_transport_rejects_nondual_maps():
    state = LimitedMemoryBFGS(dimension=2)
    with pytest.raises(ValueError, match="dual inverses"):
        state.transport_epoch(
            np.eye(2),
            2.0 * np.eye(2),
            chart_epoch=1,
            electronic_tier="protocol",
        )


def test_sycart_preconditioner_rebuilds_on_ten_step_microcycles():
    from matrix_link.optimizer import _sycart_preconditioner_epoch

    assert [_sycart_preconditioner_epoch(step) for step in (1, 10, 11, 20, 21)] == [
        0,
        0,
        1,
        1,
        2,
    ]
    with pytest.raises(ValueError, match="positive"):
        _sycart_preconditioner_epoch(0)


def test_delocalized_conditioning_is_checked_on_bounded_microcycles():
    from matrix_link.optimizer import _delocalized_chart_condition_check_due

    assert _delocalized_chart_condition_check_due(1, last_check=0)
    assert not _delocalized_chart_condition_check_due(2, last_check=1)
    assert not _delocalized_chart_condition_check_due(5, last_check=1)
    assert _delocalized_chart_condition_check_due(6, last_check=1)
    assert not _delocalized_chart_condition_check_due(6, last_check=6)
    with pytest.raises(ValueError, match="invalid"):
        _delocalized_chart_condition_check_due(4, last_check=5)


def test_state_round_trip_is_strict_and_finite():
    state = LimitedMemoryBFGS(dimension=2, max_history=3, chart_epoch=2)
    assert state.update([0.5, 0.0], [1.0, 0.0]) == "accepted"
    payload = state.to_json()
    assert payload["schema"] == LBFGS_STATE_SCHEMA
    restored = LimitedMemoryBFGS.from_json(payload)
    assert restored.to_json() == payload

    payload["steps"] = [[float("nan"), 0.0]]
    with pytest.raises(ValueError, match="finite"):
        LimitedMemoryBFGS.from_json(payload)


def test_auto_selection_uses_rank_and_memory_not_atom_identity():
    memory_limit = estimated_dense_working_set_bytes(512)
    selection = select_minimum_step_model(
        "auto",
        active_coordinates=512,
        minimum_task=True,
        analytic_gradient_requested=True,
        joint_coordinate_schedule=True,
        dynamic_chart_lifecycle=False,
        minimum_active_coordinates=512,
        dense_memory_limit_bytes=memory_limit,
    )
    assert selection.selected == "lbfgs"
    assert selection.reason == "automatic_large_dense_working_set"

    fallback = select_minimum_step_model(
        "auto",
        active_coordinates=511,
        minimum_task=True,
        analytic_gradient_requested=True,
        joint_coordinate_schedule=True,
        dynamic_chart_lifecycle=False,
        minimum_active_coordinates=512,
        dense_memory_limit_bytes=memory_limit,
    )
    assert fallback.selected == "dense_rfo"
    assert "active_rank_below_threshold" in fallback.reason


def test_explicit_lbfgs_fails_closed_outside_frozen_analytic_minimum():
    with pytest.raises(ValueError, match="minimum_task_required"):
        select_minimum_step_model(
            "lbfgs",
            active_coordinates=800,
            minimum_task=False,
            analytic_gradient_requested=False,
            joint_coordinate_schedule=False,
            dynamic_chart_lifecycle=True,
            minimum_active_coordinates=1,
            dense_memory_limit_bytes=1,
        )


def test_limited_memory_optimizer_runs_and_resumes_without_dense_hessian(
    tmp_path, authorized_test_calculation_parent
):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "atom.xyzin"
    xyzin.write_text("1\nlimited memory\nH 0.0 0.0 0.0\n", encoding="utf-8")
    calls = tmp_path / "calls.txt"
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz, out, calls = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[4])",
                "x = float(xyz.read_text().splitlines()[2].split()[1])",
                "calls.write_text(calls.read_text() + 'x' if calls.exists() else 'x')",
                "scale = 0.52917721092",
                "payload = {'schema': 'oracle.link.point_result.v1', 'point_index': int(sys.argv[3]), 'displacement': 0.0, 'energy_hartree': (x - 0.2) ** 2, 'gradient_hartree_per_bohr': [2.0 * (x - 0.2) * scale, 0.0, 0.0]}",
                "out.write_text(json.dumps(payload) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    command = (
        f"{sys.executable} {evaluator} "
        + "{xyz} {result} {index} "
        + str(calls)
    )
    common = dict(
        step_model="lbfgs",
        lbfgs_min_active_coordinates=1,
        lbfgs_dense_memory_limit_mb=1.0e-6,
        trust_radius=0.2,
        gradient_tolerance=1.0e-8,
        step_tolerance=1.0e-8,
        energy_tolerance=1.0e-12,
        cache_tolerance=1.0e-12,
    )
    run_dir = tmp_path / "run"
    first = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,
        engine_command=command,
        settings=OptimizerSettings(max_steps=1, **common),
    )
    checkpoint = json.loads(
        (run_dir / "optimizer_checkpoint.json").read_text(encoding="utf-8")
    )
    assert first.selected_step_model == "lbfgs"
    assert first.final_hessian_path is None
    assert first.initial_hessian_source == "limited-memory-no-dense-hessian"
    assert checkpoint["next_iteration"] == 2
    assert checkpoint["lbfgs_state"]["dimension"] == 3

    resumed = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,
        engine_command=command,
        settings=OptimizerSettings(max_steps=6, resume=True, **common),
    )
    summary = json.loads(resumed.summary_path.read_text(encoding="utf-8"))
    assert resumed.converged
    assert resumed.final_coordinates_angstrom[0, 0] == pytest.approx(0.2, abs=1.0e-7)
    assert summary["selected_step_model"] == "lbfgs"
    assert len(resumed.iterations) >= 2
