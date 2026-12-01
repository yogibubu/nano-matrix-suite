from __future__ import annotations

import numpy as np
import pytest


class ZeroEvaluator:
    def energy_gradient(self, coordinates_bohr):
        from matrix_mifune import AnalyticEvaluation

        return AnalyticEvaluation(0.0, np.zeros_like(coordinates_bohr))


def _single_site_state(center=(0.0, 0.0, 0.0)):
    from matrix_mifune import RigidBodyState

    return RigidBodyState.from_body_geometries(
        (np.asarray((center,), dtype=float),),
        (np.ones(1),),
    )


def test_log_volume_move_contains_proposal_and_molecular_jacobians():
    from matrix_mifune import HomotheticEllipsoidVolumeMove

    ratio = HomotheticEllipsoidVolumeMove.log_acceptance_ratio(
        energy_change_hartree=0.0,
        volume_change_bohr3=0.0,
        log_volume_change=0.02,
        scaled_molecule_count=7,
        temperature_kelvin=300.0,
        external_pressure_hartree_per_bohr3=0.0,
    )

    assert ratio == pytest.approx(8 * 0.02)


def test_log_shape_basis_is_traceless_and_orthonormal():
    from matrix_mifune import ellipsoid_log_axis_change

    pure_volume = ellipsoid_log_axis_change(0.03, np.zeros(2))
    first_shape = ellipsoid_log_axis_change(0.0, np.asarray((0.02, 0.0)))
    second_shape = ellipsoid_log_axis_change(0.0, np.asarray((0.0, 0.02)))

    np.testing.assert_allclose(pure_volume, 0.01, atol=2.0e-15)
    assert np.sum(first_shape) == pytest.approx(0.0, abs=2.0e-15)
    assert np.sum(second_shape) == pytest.approx(0.0, abs=2.0e-15)
    assert np.linalg.norm(first_shape) == pytest.approx(0.02)
    assert np.linalg.norm(second_shape) == pytest.approx(0.02)
    assert np.dot(first_shape, second_shape) == pytest.approx(0.0, abs=2.0e-18)


def test_ellipsoid_surface_area_is_exact_for_sphere_and_homothetic_scaling():
    from matrix_mifune import ellipsoid_surface_area_bohr2

    sphere = ellipsoid_surface_area_bohr2(np.full(3, 2.5))
    axes = np.asarray((4.0, 3.0, 2.0))
    reference = ellipsoid_surface_area_bohr2(axes)

    assert sphere == pytest.approx(4.0 * np.pi * 2.5**2, rel=2.0e-14)
    assert ellipsoid_surface_area_bohr2(1.7 * axes) == pytest.approx(
        1.7**2 * reference,
        rel=2.0e-14,
    )


def test_cell_surface_energy_enters_metropolis_ratio_once():
    from matrix_mifune import (
        HomotheticEllipsoidState,
        HomotheticEllipsoidVolumeMove,
    )

    state = _single_site_state()
    cell = HomotheticEllipsoidState.from_axes(np.full(3, 4.0), seed=4)
    move = HomotheticEllipsoidVolumeMove(300.0, 0.0, 0.03)
    gamma = 2.0e-5
    _updated, _new_cell, _active, report = move.attempt(
        state,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.03,
        cell_energy_hartree=(lambda axes: gamma * 4.0 * np.pi * float(axes[0]) ** 2),
    )
    expected = move.log_acceptance_ratio(
        energy_change_hartree=(report.new_cell_energy_hartree - report.old_cell_energy_hartree),
        volume_change_bohr3=report.new_volume_bohr3 - report.old_volume_bohr3,
        log_volume_change=report.log_volume_change,
        scaled_molecule_count=1,
        temperature_kelvin=300.0,
        external_pressure_hartree_per_bohr3=0.0,
    )

    assert report.log_acceptance_ratio == pytest.approx(expected)


def test_ideal_expansion_scales_centers_and_axes_but_not_rigid_geometry():
    from matrix_mifune import (
        HomotheticEllipsoidState,
        HomotheticEllipsoidVolumeMove,
    )

    state = _single_site_state((1.0, 0.0, 0.0))
    cell = HomotheticEllipsoidState.from_axes(np.full(3, 4.0), seed=8)
    move = HomotheticEllipsoidVolumeMove(300.0, 0.0, 0.03)
    evaluator = ZeroEvaluator()
    updated, new_cell, active, report = move.attempt(
        state,
        cell,
        evaluator,
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.03,
    )

    scale = np.exp(0.01)
    assert report.accepted
    assert active is not evaluator
    np.testing.assert_allclose(new_cell.semiaxes_bohr, 4.0 * scale)
    np.testing.assert_allclose(updated.centers_bohr[0], (scale, 0.0, 0.0))
    assert new_cell.attempted_moves == new_cell.accepted_moves == 1


def test_anisotropic_shape_move_changes_axis_ratios_at_constant_volume():
    from matrix_mifune import EllipsoidCellState, EllipsoidVolumeShapeMove

    state = _single_site_state((1.0, 1.0, 1.0))
    cell = EllipsoidCellState.from_axes(np.asarray((5.0, 4.0, 3.0)), seed=8)
    move = EllipsoidVolumeShapeMove(
        300.0,
        0.0,
        0.03,
        maximum_log_shape_step=0.03,
    )
    updated, new_cell, active, report = move.attempt(
        state,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.0,
        proposed_log_shape_change=np.asarray((0.02, -0.01)),
    )

    scale = np.exp(report.log_axis_change)
    assert report.accepted
    assert active is not None
    assert report.log_volume_change == 0.0
    assert np.prod(scale) == pytest.approx(1.0, rel=2.0e-15)
    assert new_cell.volume_bohr3 == pytest.approx(cell.volume_bohr3, rel=2.0e-15)
    np.testing.assert_allclose(new_cell.semiaxes_bohr, cell.semiaxes_bohr * scale)
    np.testing.assert_allclose(updated.centers_bohr[0], scale)
    assert not np.allclose(
        new_cell.semiaxes_bohr / new_cell.semiaxes_bohr[0],
        cell.semiaxes_bohr / cell.semiaxes_bohr[0],
    )


def test_anisotropic_shape_move_scales_in_rotated_cell_frame():
    from matrix_mifune import EllipsoidCellState, EllipsoidVolumeShapeMove

    rotation = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    local_center = np.asarray((1.0, 0.5, -0.25))
    state = _single_site_state(local_center @ rotation.T)
    cell = EllipsoidCellState.from_axes(
        np.asarray((5.0, 4.0, 3.0)),
        rotation=rotation,
        seed=9,
    )
    move = EllipsoidVolumeShapeMove(
        300.0,
        0.0,
        0.03,
        maximum_log_shape_step=0.03,
    )
    updated, new_cell, _active, report = move.attempt(
        state,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.0,
        proposed_log_shape_change=np.asarray((0.02, -0.01)),
    )

    assert report.accepted
    np.testing.assert_allclose(new_cell.rotation, rotation)
    np.testing.assert_allclose(
        updated.centers_bohr[0] @ rotation,
        local_center * np.exp(report.log_axis_change),
    )


def test_shape_move_and_its_inverse_recover_cell_and_centers():
    from matrix_mifune import EllipsoidCellState, EllipsoidVolumeShapeMove

    initial = _single_site_state((1.0, -0.5, 0.25))
    cell = EllipsoidCellState.from_axes(np.asarray((5.0, 4.0, 3.0)), seed=12)
    move = EllipsoidVolumeShapeMove(
        300.0,
        0.0,
        0.03,
        maximum_log_shape_step=0.03,
    )
    forward_state, forward_cell, forward_evaluator, forward = move.attempt(
        initial,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.0,
        proposed_log_shape_change=np.asarray((0.02, -0.01)),
    )
    reverse_state, reverse_cell, _reverse_evaluator, reverse = move.attempt(
        forward_state,
        forward_cell,
        forward_evaluator,
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.0,
        proposed_log_shape_change=np.asarray((-0.02, 0.01)),
    )

    assert forward.accepted and reverse.accepted
    np.testing.assert_allclose(reverse_cell.semiaxes_bohr, cell.semiaxes_bohr)
    np.testing.assert_allclose(reverse_state.centers_bohr, initial.centers_bohr)


def test_random_volume_and_shape_proposals_are_separate_reversible_kernels():
    from matrix_mifune import EllipsoidCellState, EllipsoidVolumeShapeMove

    state = _single_site_state()
    cell = EllipsoidCellState.from_axes(np.full(3, 6.0), seed=31)
    evaluator = ZeroEvaluator()
    move = EllipsoidVolumeShapeMove(
        300.0,
        0.0,
        0.02,
        maximum_log_shape_step=0.02,
        shape_move_probability=0.5,
    )
    kinds = set()
    for _ in range(40):
        state, cell, evaluator, report = move.attempt(
            state,
            cell,
            evaluator,
            lambda _axes: ZeroEvaluator(),
        )
        kinds.add(report.move_kind)
        assert report.move_kind != "coupled"
        if report.move_kind == "shape":
            assert report.log_volume_change == 0.0
        else:
            np.testing.assert_array_equal(report.log_shape_change, 0.0)

    assert kinds == {"volume", "shape"}


def test_move_tuner_adapts_kernels_separately_and_diminishes():
    from dataclasses import replace

    from matrix_mifune import (
        EllipsoidCellState,
        EllipsoidMoveTuner,
        EllipsoidVolumeShapeMove,
    )

    state = _single_site_state()
    cell = EllipsoidCellState.from_axes(np.full(3, 6.0), seed=41)
    move = EllipsoidVolumeShapeMove(
        300.0,
        0.0,
        0.002,
        maximum_log_shape_step=0.002,
    )
    tuner = EllipsoidMoveTuner.from_move(move)
    _state, _cell, _evaluator, volume_report = move.attempt(
        state,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.001,
        proposed_log_shape_change=np.zeros(2),
    )
    _state, _cell, _evaluator, shape_report = move.attempt(
        state,
        cell,
        ZeroEvaluator(),
        lambda _axes: ZeroEvaluator(),
        proposed_log_volume_change=0.0,
        proposed_log_shape_change=np.asarray((0.001, 0.0)),
    )

    after_volume = tuner.update(volume_report)
    after_shape = after_volume.update(shape_report)
    assert after_volume.maximum_log_volume_step > tuner.maximum_log_volume_step
    assert after_volume.maximum_log_shape_step == tuner.maximum_log_shape_step
    assert after_shape.maximum_log_shape_step > after_volume.maximum_log_shape_step
    assert after_shape.volume_attempts == after_volume.volume_attempts == 1
    assert after_shape.shape_attempts == 1

    rejected = replace(volume_report, accepted=False)
    before = after_shape
    changes = []
    for _ in range(20):
        updated = before.update(rejected)
        changes.append(
            abs(np.log(updated.maximum_log_volume_step) - np.log(before.maximum_log_volume_step))
        )
        before = updated
    assert changes[-1] < changes[0]
    tuned_move = before.apply(move)
    assert tuned_move.maximum_log_volume_step == before.maximum_log_volume_step
    assert tuned_move.maximum_log_shape_step == before.maximum_log_shape_step


def test_contraction_rejects_any_atomic_site_that_would_cross_wall():
    from matrix_mifune import (
        HomotheticEllipsoidState,
        HomotheticEllipsoidVolumeMove,
        RigidBodyState,
    )

    geometry = np.asarray(((3.79, 0.0, 0.0), (3.99, 0.0, 0.0)))
    state = RigidBodyState.from_body_geometries(
        (geometry,),
        (np.ones(2),),
    )
    cell = HomotheticEllipsoidState.from_axes(np.full(3, 4.0), seed=9)
    move = HomotheticEllipsoidVolumeMove(300.0, 0.0, 0.3)
    evaluator = ZeroEvaluator()
    updated, new_cell, active, report = move.attempt(
        state,
        cell,
        evaluator,
        lambda _axes: pytest.fail("outside proposal must not build evaluator"),
        proposed_log_volume_change=-0.3,
    )

    assert not report.accepted
    assert report.rejection_reason == "molecular site would cross the ellipsoid"
    assert active is evaluator
    np.testing.assert_allclose(updated.atomic_coordinates_bohr(), geometry)
    np.testing.assert_allclose(new_cell.semiaxes_bohr, 4.0)
    assert new_cell.attempted_moves == 1
    assert new_cell.accepted_moves == 0
