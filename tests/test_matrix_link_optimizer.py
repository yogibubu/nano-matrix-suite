from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_gaussian_symmetry_cannot_be_disabled_in_link():
    from matrix_link.scan import QMScanBackend

    with pytest.raises(ValueError, match="symmetry cannot be disabled"):
        QMScanBackend(name="gaussian", gaussian_nosymm_authorized=True)


def test_continuous_body_frame_exactly_removes_translation_and_rotation():
    from matrix_link.optimizer import _continuous_principal_axis_body_frame

    coordinates = np.array(
        [
            [1.8, 0.2, -0.1],
            [-1.1, 0.4, 0.3],
            [0.1, 1.7, -0.2],
            [0.2, -0.5, 1.3],
        ],
        dtype=float,
    )
    masses = np.array([12.0, 16.0, 14.0, 1.0], dtype=float)
    body_fixed = _continuous_principal_axis_body_frame(coordinates, masses)
    center = np.average(body_fixed, axis=0, weights=masses)
    centered = body_fixed - center
    inertia = sum(
        mass * (float(vector @ vector) * np.eye(3, dtype=float) - np.outer(vector, vector))
        for vector, mass in zip(centered, masses, strict=True)
    )

    assert np.max(np.abs(center)) < 1.0e-14
    assert np.max(np.abs(inertia - np.diag(np.diag(inertia)))) < 1.0e-12
    assert _continuous_principal_axis_body_frame(body_fixed, masses) == pytest.approx(
        body_fixed, abs=1.0e-13
    )


def test_link_mex_converges_with_energy_and_gradient_only():
    from matrix_link import MEXSurfaceEvaluation, optimize_mex

    def surface_a(q):
        value = float(q[0])
        return MEXSurfaceEvaluation(0.5 * (value + 1.0) ** 2, np.array([value + 1.0]))

    def surface_b(q):
        value = float(q[0])
        return MEXSurfaceEvaluation(0.5 * (value - 1.0) ** 2, np.array([value - 1.0]))

    result = optimize_mex(surface_a, surface_b, np.array([0.7]), max_iterations=80)
    assert result.converged
    assert result.coordinates[0] == pytest.approx(0.0, abs=1.0e-5)
    assert result.gap_hartree == pytest.approx(0.0, abs=1.0e-6)


def test_link_recovers_collapsed_near_singular_constrained_minimum_step():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import (
        StepProposal,
        _recover_tiny_minimum_step_from_tangent_gradient,
    )

    class LinearConstraintService:
        coordinate_model = SimpleNamespace(kind="sonic")

        def __init__(self):
            self.jacobian = np.asarray(
                [[-0.5, 0.0, 0.0, 0.5, 0.0, 0.0]],
                dtype=float,
            )
            self.reference = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

        def optimizer_step_from_cartesian(self, step, _coordinates):
            return np.linalg.pinv(self.jacobian.T) @ np.asarray(step, dtype=float)

        def cartesian_step_from_optimizer(self, step, _coordinates):
            return self.jacobian.T @ np.asarray(step, dtype=float)

        def coordinates_from_q(self, q):
            return self.reference + (
                self.jacobian.T @ np.asarray(q, dtype=float)
            ).reshape(self.reference.shape)

        def coordinate_realization_status(self, _coordinates, _settings):
            return "valid"

    service = LinearConstraintService()
    current = SimpleNamespace(
        coordinates_angstrom=service.reference.copy(),
        gradient_hartree_per_bohr=np.asarray(
            [-0.03, 0.0, 0.0, 0.03, 0.0, 0.0],
            dtype=float,
        ),
    )
    settings = OptimizerSettings(min_trust_radius=1.0e-4)
    proposal = StepProposal(
        step=np.asarray([-1.0e-4]),
        policy="test_rfo",
        hessian_min_eigenvalue=1.0,
        hessian_condition=1.0,
        cartesian_rmsd_angstrom=1.0e-4,
        trust_scale=1.0e-3,
    )
    cartesian_force = np.asarray(current.gradient_hartree_per_bohr)
    optimizer_gradient = service.jacobian @ cartesian_force * 1.8897261254578281

    recovered = _recover_tiny_minimum_step_from_tangent_gradient(
        proposal,
        service,
        current,
        np.asarray([0.0]),
        optimizer_gradient,
        cartesian_force,
        0.08,
        settings,
    )

    assert "projected_gradient_recovered_collapsed_chart_step" in recovered.policy
    realized = service.coordinates_from_q(recovered.step)
    displacement = realized - service.reference
    rmsd = np.sqrt(np.mean(np.sum(displacement * displacement, axis=1)))
    assert rmsd == pytest.approx(0.02, abs=5.0e-5)
    assert float(optimizer_gradient @ recovered.step) < 0.0


def test_link_meci_uses_regular_two_vector_branching_plane():
    from matrix_link import MECIManifoldEvaluation, optimize_meci

    def manifold(q):
        x, y, z = np.asarray(q, dtype=float)
        average = 0.5 * z * z
        return MECIManifoldEvaluation(
            np.asarray((average - x, average + x)),
            np.asarray(((-1.0, 0.0, z), (1.0, 0.0, z))),
            np.asarray((0.0, 1.0, 0.0)),
        )

    result = optimize_meci(
        manifold,
        np.asarray((0.24, 0.0, 0.31)),
        max_iterations=80,
        gap_tolerance=1.0e-8,
        seam_gradient_tolerance=1.0e-8,
    )
    assert result.converged
    assert result.gap_hartree == pytest.approx(0.0, abs=1.0e-8)
    assert result.coordinates[2] == pytest.approx(0.0, abs=1.0e-8)
    np.testing.assert_allclose(result.branching_plane.T @ result.branching_plane, np.eye(2))


def test_matrix_link_public_facade_is_complete_and_unique():
    import matrix_link

    assert len(matrix_link.__all__) == len(set(matrix_link.__all__))
    assert all(hasattr(matrix_link, name) for name in matrix_link.__all__)
    assert {
        "DirectRigidSoftBackTransform",
        "direct_rigid_soft_step",
        "GeometryEvaluationService",
        "hessian_input_from_engine_hessian",
    } <= set(matrix_link.__all__)


def test_automatic_sonic_router_skips_uncertified_large_global_symmetry(tmp_path):
    from matrix_link.optimizer import _automatic_sonic_symmetry_build_status

    small_group = tmp_path / "small.xyzin"
    small_group.write_text(
        "2\nsmall\nH 0 0 0\nH 1 0 0\n[AUTOMORPHISMS]\n"
        "MAP 1 PERMUTATION=1,2\nMAP 2 PERMUTATION=2,1\n",
        encoding="utf-8",
    )
    assert _automatic_sonic_symmetry_build_status(small_group, atom_count=60) == (
        True,
        "bounded_symmetry_build",
    )

    large_group = tmp_path / "large.xyzin"
    maps = "".join(f"MAP {index} PERMUTATION=1\n" for index in range(1, 121))
    large_group.write_text(
        "60\nC60\n[AUTOMORPHISMS]\n" + maps,
        encoding="utf-8",
    )
    accepted, status = _automatic_sonic_symmetry_build_status(large_group, atom_count=60)
    assert not accepted
    assert status.startswith(
        "certification_skipped:global_symmetry_requires_uncertified_dense_decomposition"
    )


def test_automatic_sonic_router_applies_partitioned_condition_gate():
    from matrix_link.optimizer import _automatic_sonic_condition_gate

    partitioned = SimpleNamespace(sonic_definition=SimpleNamespace(fragment_mode="PSEUDO_BONDS"))
    accepted, condition, status = _automatic_sonic_condition_gate(
        partitioned,
        "valid:rank=234/234:condition=2230.15:sparse",
    )
    assert not accepted
    assert condition == pytest.approx(2230.15)
    assert status == "invalid:condition_gate=2230.15>100"

    unpartitioned = SimpleNamespace(sonic_definition=SimpleNamespace(fragment_mode="NONE"))
    accepted, condition, status = _automatic_sonic_condition_gate(
        unpartitioned,
        "valid:rank=20/20:condition=2230.15:sparse",
    )
    assert accepted
    assert condition == pytest.approx(2230.15)
    assert status.startswith("valid:")


def test_link_is_the_only_public_optimizer_owner():
    import matrix_link
    import matrix_trinity

    assert matrix_link.optimize_geometry.__module__ == "matrix_link.optimizer"
    assert matrix_link.OptimizerSettings.__module__ == "matrix_link.optimizer"
    assert not hasattr(matrix_trinity, "optimize_geometry")
    assert not hasattr(matrix_trinity, "OptimizerSettings")


def test_link_is_the_only_public_point_evaluation_owner():
    import matrix_link
    import matrix_trinity

    assert matrix_link.run_qm_scan_points.__module__ == "matrix_link.scan"
    assert not hasattr(matrix_trinity, "run_qm_scan_points")


@pytest.mark.parametrize(
    ("energy", "max_force", "rms_force", "max_displacement", "rms_displacement", "expected"),
    [
        (False, True, True, False, False, True),
        (False, True, True, True, True, True),
        (True, True, True, False, False, True),
        (True, False, True, False, False, False),
        (True, True, False, False, False, False),
        (True, True, True, True, True, False),
    ],
)
def test_minimum_terminal_confirmation_starts_from_stationary_forces(
    energy,
    max_force,
    rms_force,
    max_displacement,
    rms_displacement,
    expected,
):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _minimum_terminal_confirmation_required

    convergence = {
        "energy": energy,
        "max_force": max_force,
        "rms_force": rms_force,
        "max_displacement": max_displacement,
        "rms_displacement": rms_displacement,
    }
    assert (
        _minimum_terminal_confirmation_required(
            OptimizerSettings(stationary_point="minimum"),
            convergence,
            phase_is_joint=True,
            early_force_confirmation=True,
        )
        is expected
    )
    assert not _minimum_terminal_confirmation_required(
        OptimizerSettings(stationary_point="transition_state"),
        convergence,
        phase_is_joint=True,
        early_force_confirmation=True,
    )
    assert not _minimum_terminal_confirmation_required(
        OptimizerSettings(stationary_point="minimum"),
        convergence,
        phase_is_joint=False,
        early_force_confirmation=True,
    )


def test_standard_minimum_terminal_confirmation_retains_energy_trigger():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _minimum_terminal_confirmation_required

    convergence = {
        "energy": False,
        "max_force": True,
        "rms_force": True,
        "max_displacement": False,
        "rms_displacement": False,
    }
    assert not _minimum_terminal_confirmation_required(
        OptimizerSettings(stationary_point="minimum"),
        convergence,
        phase_is_joint=True,
        early_force_confirmation=False,
    )
    convergence["energy"] = True
    assert _minimum_terminal_confirmation_required(
        OptimizerSettings(stationary_point="minimum"),
        convergence,
        phase_is_joint=True,
        early_force_confirmation=False,
    )


def test_one_sided_plateau_recovery_is_generic_and_protocol_preserving():
    from matrix_link.optimizer import _accepted_one_sided_plateau_needs_trust_recovery

    common = {
        "stationary_point": "minimum",
        "gradient_mode": "one-sided",
        "message": "accepted_energy_plateau",
        "energy_change_hartree": 3.0e-7,
        "trust_radius": 1.0e-4,
        "min_trust_radius": 1.0e-4,
        "previous_gradient_inf": 8.0e-4,
        "current_gradient_inf": 5.0e-4,
        "recoveries": 0,
        "maximum_recoveries": 2,
    }
    assert _accepted_one_sided_plateau_needs_trust_recovery(**common)
    assert not _accepted_one_sided_plateau_needs_trust_recovery(
        **{**common, "gradient_mode": "two-sided"}
    )
    assert not _accepted_one_sided_plateau_needs_trust_recovery(
        **{**common, "stationary_point": "transition_state"}
    )
    assert not _accepted_one_sided_plateau_needs_trust_recovery(
        **{**common, "current_gradient_inf": 9.0e-4}
    )
    assert not _accepted_one_sided_plateau_needs_trust_recovery(**{**common, "recoveries": 2})


def test_two_sided_plateau_recovery_continues_after_stall_fallback():
    from matrix_link.optimizer import _accepted_two_sided_plateau_needs_trust_recovery

    common = {
        "stationary_point": "minimum",
        "gradient_mode": "two-sided",
        "message": "accepted_energy_plateau",
        "energy_change_hartree": 1.6e-7,
        "trust_radius": 1.0e-4,
        "min_trust_radius": 1.0e-4,
        "previous_gradient_inf": 5.3e-4,
        "current_gradient_inf": 4.6e-4,
        "recoveries": 1,
        "maximum_recoveries": 2,
    }
    assert _accepted_two_sided_plateau_needs_trust_recovery(**common)
    assert not _accepted_two_sided_plateau_needs_trust_recovery(
        **{**common, "gradient_mode": "one-sided"}
    )
    assert not _accepted_two_sided_plateau_needs_trust_recovery(
        **{**common, "current_gradient_inf": 5.4e-4}
    )
    assert not _accepted_two_sided_plateau_needs_trust_recovery(**{**common, "recoveries": 2})


def test_analytic_plateau_restarts_then_stops_at_trust_floor():
    from matrix_link.optimizer import (
        _accepted_plateau_needs_restart,
        _plateau_restart_exhausted,
    )

    common = {
        "stationary_point": "minimum",
        "message": "accepted_energy_plateau",
        "plateau_count": 3,
        "patience": 3,
        "step_norm": 5.0e-7,
        "step_tolerance": 1.0e-6,
        "trust_radius": 1.0e-4,
        "min_trust_radius": 1.0e-4,
        "recoveries": 0,
        "maximum_recoveries": 2,
    }
    assert _accepted_plateau_needs_restart(**common)
    assert not _accepted_plateau_needs_restart(**{**common, "recoveries": 2})
    assert _plateau_restart_exhausted(**{**common, "recoveries": 2, "enabled": True})
    assert not _plateau_restart_exhausted(**{**common, "recoveries": 2, "enabled": False})


def test_interfragment_terminal_policy_is_selected_from_coordinate_families():
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(typed_onic_runtime=None)
    service._sonic_active_families = ("STRETCH", "BEND")
    assert not service.has_interfragment_coordinates()

    service._sonic_active_families = ("STRETCH", "PSEUDO_BOND_DISTANCE")
    assert service.has_interfragment_coordinates()


def test_same_epoch_optimizer_history_reuses_saved_sonic_covectors():
    from matrix_link import PointEvaluationResult
    from matrix_link.optimizer import OptimizerEvaluation, _transported_optimizer_history

    service = SimpleNamespace(
        cache=SimpleNamespace(chart_epoch=3),
        actual_q=lambda _coordinates: pytest.fail("same-epoch q must not be recomputed"),
        coordinate_directions=lambda _coordinates: pytest.fail(
            "same-epoch gradient must not be recomputed"
        ),
    )
    evaluation = OptimizerEvaluation(
        q=np.array([0.2, -0.1]),
        coordinates_angstrom=np.zeros((2, 3)),
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
            gradient_hartree_per_bohr=np.ones(6),
        ),
        chart_epoch=3,
    )
    saved_gradient = np.array([0.3, -0.4])

    transported = _transported_optimizer_history(service, [(evaluation, saved_gradient)])

    assert len(transported) == 1
    assert np.array_equal(transported[0][0], evaluation.q)
    assert transported[0][1] == pytest.approx(-1.0)
    assert np.array_equal(transported[0][2], saved_gradient)
    assert transported[0][0] is not evaluation.q
    assert transported[0][2] is not saved_gradient


def test_excited_state_tracking_follows_character_outside_small_gap():
    from threading import Lock

    from matrix_apoc import StateFingerprint
    from matrix_link import PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerEvaluation

    service = object.__new__(GeometryEvaluationService)
    service.backend = SimpleNamespace(
        electronic_state=1,
        state_tracking="apoc",
        state_tracking_minimum_overlap=0.70,
        state_tracking_ambiguity_margin=0.05,
        reuse_density_projection=False,
    )
    service._lock = Lock()
    service._state_reference = None
    service._state_anchor = None

    representation = "test-transition-density.v1"
    manifolds = {
        0: (
            StateFingerprint(1, np.asarray([1.0, 0.0]), representation, -9.90),
            StateFingerprint(2, np.asarray([0.0, 1.0]), representation, -9.80),
        ),
        1: (
            StateFingerprint(1, np.asarray([-0.6, 0.8]), representation, -9.91),
            StateFingerprint(2, np.asarray([0.8, 0.6]), representation, -9.82),
        ),
        2: (
            StateFingerprint(1, np.asarray([0.28, 0.96]), representation, -9.84),
            StateFingerprint(2, np.asarray([-0.96, 0.28]), representation, -9.93),
        ),
    }
    service._state_fingerprints = lambda result: manifolds[result.point_index]

    def follow(index: int) -> OptimizerEvaluation:
        result = service._follow_electronic_state(
            PointEvaluationResult(index, 0.0, energy_hartree=-10.0)
        )
        return OptimizerEvaluation(
            q=np.zeros(1),
            coordinates_angstrom=np.zeros((1, 3)),
            result=result,
        )

    initial = follow(0)
    assert initial.result.execution["state_anchor_overlap"] == pytest.approx(1.0)
    service.accept_electronic_state(initial)

    intermediate = follow(1)
    assert intermediate.result.execution["selected_electronic_state"] == 2
    assert intermediate.result.execution["state_overlap"] == pytest.approx(0.8)
    assert intermediate.result.execution["state_tracking_overlap_policy"] == "character_overlap"
    service.accept_electronic_state(intermediate)

    final = follow(2)
    audit = final.result.execution
    assert audit["selected_electronic_state"] == 1
    assert audit["state_reference_id"] == 2
    assert audit["state_overlap"] == pytest.approx(0.8)
    assert audit["state_anchor_reference_id"] == 1
    assert audit["state_anchor_overlap"] == pytest.approx(0.28)
    assert audit["state_anchor_status"] == "available"
    assert audit["state_reference_policy"] == ("previous_accepted_with_initial_anchor_audit")


def test_excited_state_tracking_adapts_overlap_gate_only_for_small_gap():
    from threading import Lock

    from matrix_apoc import StateFingerprint
    from matrix_link import PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.backend = SimpleNamespace(
        electronic_state=2,
        state_tracking="apoc",
        state_tracking_minimum_overlap=0.70,
        state_tracking_small_gap_minimum_overlap=0.50,
        state_tracking_ambiguity_margin=0.05,
    )
    service.settings = SimpleNamespace(
        excited_state_small_gap_hartree=0.015,
        excited_state_gap_recovery_factor=1.5,
    )
    service._lock = Lock()
    representation = "test-transition-density.v1"
    service._state_reference = StateFingerprint(
        2, np.asarray([1.0, 0.0, 0.0]), representation, -9.80
    )
    service._state_anchor = service._state_reference
    candidates = (
        StateFingerprint(1, np.asarray([0.0, 0.0, 1.0]), representation, -9.81),
        StateFingerprint(2, np.asarray([0.65, 0.76, 0.0]), representation, -9.80),
        StateFingerprint(3, np.asarray([0.45, -0.89, 0.0]), representation, -9.79),
    )
    service._state_fingerprints = lambda result: candidates

    followed = service._follow_electronic_state(PointEvaluationResult(1, 0.0, energy_hartree=-9.80))
    audit = followed.execution
    assert audit["selected_electronic_state"] == 2
    assert audit["state_overlap"] == pytest.approx(0.6499675024)
    assert audit["state_tracking_overlap_policy"] == "small_gap_same_symmetry_overlap"
    assert audit["state_tracking_overlap_threshold"] == pytest.approx(0.50)
    assert audit["state_local_gap_hartree"] == pytest.approx(0.01)


def test_excited_state_small_gap_with_different_irreps_filters_overlap_pool():
    from threading import Lock

    from matrix_apoc import StateFingerprint
    from matrix_link import PointEvaluationResult, QMScanBackend
    from matrix_link.optimizer import (
        GeometryEvaluationService,
        OptimizerEvaluation,
        _electronic_state_gap_hartree,
    )

    service = object.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(name="orca", electronic_state=2, state_tracking="apoc")
    service.settings = SimpleNamespace(excited_state_small_gap_hartree=0.015)
    service._lock = Lock()
    representation = "test-transition-density.v1"
    service._state_reference = StateFingerprint(2, np.asarray([1.0, 0.0]), representation, -9.80)
    service._state_anchor = service._state_reference
    service._state_reference_symmetry = "A'"
    candidates = (
        StateFingerprint(1, np.asarray([0.0, 1.0]), representation, -9.801),
        StateFingerprint(2, np.asarray([1.0, 0.0]), representation, -9.800),
    )
    service._state_fingerprints = lambda result: candidates
    result = PointEvaluationResult(
        1,
        0.0,
        energy_hartree=-9.8,
        execution={"state_ids": [1, 2], "state_symmetries": ["A''", "A'"]},
    )

    followed = service._follow_electronic_state(result)
    audit = followed.execution
    assert audit["selected_electronic_state"] == 2
    assert audit["state_overlap"] == pytest.approx(1.0)
    assert audit["state_tracking_overlap_policy"] == "small_gap_same_symmetry_overlap"
    assert audit["state_small_gap_symmetry_protected"] is True
    assert audit["state_tracking_requires_overlap"] is True
    evaluation = OptimizerEvaluation(np.zeros(1), np.zeros((1, 3)), followed)
    assert np.isinf(_electronic_state_gap_hartree(evaluation, service.backend))


def test_orca_state_tracking_uses_ao_transition_density_metric(monkeypatch):
    import matrix_apoc
    from matrix_apoc import StateFingerprint
    from matrix_link.optimizer import _follow_transferable_state_fingerprint

    identity = np.eye(2)
    monkeypatch.setattr(
        matrix_apoc,
        "electronic_state_from_molden",
        lambda path: SimpleNamespace(overlap_ao=identity),
    )
    monkeypatch.setattr(
        matrix_apoc,
        "cross_ao_overlap_from_molden",
        lambda reference, candidate: identity,
    )
    representation = "orca-tda-transition-density-ao"
    reference = StateFingerprint(
        2,
        np.asarray([[0.0, 1.0], [0.0, 0.0]]).reshape(-1),
        representation,
        energy_hartree=-9.8,
        source="reference.molden.input",
    )
    candidates = (
        StateFingerprint(
            1,
            np.asarray([[1.0, 0.0], [0.0, 0.0]]).reshape(-1),
            representation,
            energy_hartree=-9.9,
            source="candidate.molden.input",
        ),
        StateFingerprint(
            2,
            np.asarray([[0.0, 0.99], [0.01, 0.0]]).reshape(-1),
            representation,
            energy_hartree=-9.8,
            source="candidate.molden.input",
        ),
    )

    selected, match = _follow_transferable_state_fingerprint(
        reference,
        candidates,
        minimum_overlap=0.70,
        ambiguity_margin=0.05,
        strict=True,
    )
    assert selected.state_id == 2
    assert match.overlap > 0.99


@pytest.mark.parametrize("backend_name", ("gaussian", "orca", "et"))
def test_excited_state_gap_uses_nearest_reported_root(backend_name):
    from matrix_link import PointEvaluationResult, QMScanBackend
    from matrix_link.optimizer import OptimizerEvaluation, _electronic_state_gap_hartree

    evaluation = OptimizerEvaluation(
        q=np.zeros(1),
        coordinates_angstrom=np.zeros((1, 3)),
        result=PointEvaluationResult(
            0,
            0.0,
            energy_hartree=-10.0,
            execution={
                "selected_electronic_state": 2,
                "state_ids": [1, 2, 3, 4],
                "excitation_energies_hartree": [0.12, 0.20, 0.211, 0.35],
            },
        ),
    )
    backend = QMScanBackend(name=backend_name, electronic_state=2, state_tracking="fixed_root")

    assert _electronic_state_gap_hartree(evaluation, backend) == pytest.approx(0.011)


def test_excited_state_gap_controls_are_validated():
    from matrix_link import OptimizerSettings

    settings = OptimizerSettings()
    assert settings.excited_state_gap_control
    assert settings.excited_state_small_gap_hartree == pytest.approx(0.015)
    assert settings.excited_state_small_gap_trust_scale == pytest.approx(0.5)
    with pytest.raises(ValueError, match="small_gap_trust_scale"):
        OptimizerSettings(excited_state_small_gap_trust_scale=0.0)


@pytest.mark.parametrize("radius", [None, 0.001])
def test_matrix_free_sonic_rfo_matches_the_generalized_secular_equation(radius):
    from scipy.optimize import brentq

    from matrix_link.optimizer import _matrix_free_sonic_rfo_step
    from matrix_link.scan import ANGSTROM_TO_BOHR

    gradient = np.asarray([0.12, -0.08, 0.03])
    hessian_diagonal = np.asarray([0.5, 0.8, 1.1])
    metric_diagonal = np.asarray([2.0, 3.0, 4.0])

    class MatrixFreeService:
        reference_coordinates = np.zeros((1, 3))
        coordinate_model = SimpleNamespace(kind="sonic")
        _matrix_free_sonic = True
        _matrix_free_typed_onic = False

        def _sonic_sparse_inverse_operator(self, _coordinates):
            return SimpleNamespace(_row_scale=np.sqrt(metric_diagonal) / ANGSTROM_TO_BOHR)

        def optimizer_metric_action(self, vector, _coordinates):
            return metric_diagonal * np.asarray(vector, dtype=float)

        def optimizer_metric(self, _coordinates):
            raise AssertionError("matrix-free RFO must not materialize the metric")

    def secular_residual(shift):
        matrix_diagonal = hessian_diagonal + shift * metric_diagonal
        return shift - float(gradient @ (gradient / matrix_diagonal))

    shift = brentq(secular_residual, 0.0, 1.0, xtol=1.0e-14)
    expected = -gradient / (hessian_diagonal + shift * metric_diagonal)
    inverse_actions = []
    step, audit = _matrix_free_sonic_rfo_step(
        MatrixFreeService(),
        gradient,
        hessian_diagonal,
        np.zeros((1, 3)),
        inverse_action_sink=inverse_actions,
        trust_radius_angstrom=radius,
    )

    if radius is None:
        np.testing.assert_allclose(step, expected, rtol=2.0e-4, atol=2.0e-6)
    else:
        rmsd = np.sqrt(step @ (metric_diagonal * step)) / ANGSTROM_TO_BOHR
        assert 0.9 * radius <= rmsd <= radius
        assert audit["level_shift"] > audit["unrestricted_rfo_shift"]
    np.testing.assert_allclose(-inverse_actions[0](gradient), step)
    for rhs in (np.eye(3)[0], np.eye(3)[1], np.ones(3)):
        np.testing.assert_allclose(
            inverse_actions[0](rhs),
            rhs / (hessian_diagonal + audit["level_shift"] * metric_diagonal),
            rtol=1.0e-3,
            atol=1.0e-10,
        )
    assert float(gradient @ step) < 0.0
    assert audit["construction"] == "MATRIX_FREE_SH_GENERALIZED_RFO_SECULAR_KRYLOV"
    assert audit["dense_matrix_materialized"] is False
    assert audit["metric_materialized"] is False
    assert audit["hessian_materialized"] is False
    assert audit["augmented_rfo_matrix_materialized"] is False


def test_sycart_hessian_action_transfer_is_a_matrix_free_congruence():
    from matrix_link.optimizer import transfer_sycart_hessian_action_to_sonic

    cartesian_hessian = np.asarray([[2.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 0.8]])
    cartesian_from_sonic = np.asarray([[1.0, 0.0], [0.2, 0.8], [0.0, 0.6]])
    runtime = SimpleNamespace(
        cartesian_dimension=3,
        active_rank=3,
        project=lambda vector: np.asarray(vector, dtype=float),
    )
    source = SimpleNamespace(
        coordinate_model=SimpleNamespace(sycart_matrix_free_runtime=runtime),
        reference_coordinates=np.zeros((1, 3)),
        cartesian_covector_from_optimizer=lambda vector, _coordinates: np.asarray(
            vector, dtype=float
        ),
    )
    target = SimpleNamespace(
        coordinate_model=SimpleNamespace(kind="sonic", labels=("q1", "q2")),
        _matrix_free_sonic=True,
        reference_coordinates=np.zeros((1, 3)),
        cartesian_step_from_optimizer=lambda vector, _coordinates: (
            cartesian_from_sonic @ np.asarray(vector, dtype=float)
        ),
        optimizer_covector_from_cartesian=lambda vector, _coordinates: (
            cartesian_from_sonic.T @ np.asarray(vector, dtype=float)
        ),
    )
    action, audit = transfer_sycart_hessian_action_to_sonic(
        source,
        target,
        lambda vector: cartesian_hessian @ np.asarray(vector, dtype=float),
        np.zeros((1, 3)),
    )
    probe = np.asarray([0.4, -0.7])

    np.testing.assert_allclose(
        action(probe),
        cartesian_from_sonic.T @ cartesian_hessian @ cartesian_from_sonic @ probe,
        atol=1.0e-14,
    )
    assert audit["dense_cartesian_hessian_materialized"] is False
    assert audit["dense_coordinate_transform_materialized"] is False
    assert audit["linear_storage_for_fixed_lbfgs_history"] is True


def test_small_gap_gdiis_restarts_after_two_local_points():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _small_gap_gdiis_history_ready

    settings = OptimizerSettings(gdiis_start=2)
    assert not _small_gap_gdiis_history_ready(active=True, history_size=1, settings=settings)
    assert _small_gap_gdiis_history_ready(active=True, history_size=2, settings=settings)
    assert _small_gap_gdiis_history_ready(active=False, history_size=1, settings=settings)


def test_small_gap_trust_contraction_requires_gradient_growth_and_poor_model():
    from matrix_link.optimizer import (
        _small_gap_gradient_growth_requires_trust_reduction,
    )

    common = {
        "active": True,
        "previous_gradient_inf": 1.0e-3,
        "current_gradient_inf": 2.0e-3,
        "max_force_tolerance": 4.5e-4,
    }
    assert not _small_gap_gradient_growth_requires_trust_reduction(**common, trust_ratio=1.0)
    assert _small_gap_gradient_growth_requires_trust_reduction(**common, trust_ratio=3.0)
    assert _small_gap_gradient_growth_requires_trust_reduction(**common, trust_ratio=float("nan"))
    assert not _small_gap_gradient_growth_requires_trust_reduction(
        **{**common, "active": False}, trust_ratio=3.0
    )


def test_optimizer_obeys_backend_restart_reuse_contract():
    from matrix_link.optimizer import _restart_evaluation_kwargs

    disabled = SimpleNamespace(
        result=SimpleNamespace(
            execution={
                "restart_artifact": "/tmp/central.gbw",
                "restart_projection": "CMatrix",
                "restart_reuse_for_displacements": False,
            }
        )
    )
    enabled = SimpleNamespace(
        result=SimpleNamespace(
            execution={
                "restart_artifact": "/tmp/central.gbw",
                "restart_projection": "FMatrix",
                "restart_reuse_for_displacements": True,
            }
        )
    )

    assert _restart_evaluation_kwargs(disabled) == {}
    assert _restart_evaluation_kwargs(enabled) == {
        "restart_artifact": "/tmp/central.gbw",
        "restart_projection": "FMatrix",
    }


def test_link_trust_region_controller_has_backend_independent_contract():
    from matrix_link.optimizer_controller import (
        ControllerSettings,
        TrustRegionController,
    )

    controller = TrustRegionController(
        ControllerSettings(min_radius=0.01, max_radius=1.0, energy_noise=1.0e-8)
    )
    accepted = controller.assess(1.0, 0.8)
    assert accepted.accepted
    assert controller.radius_after(0.2, accepted, step_fraction=1.0) == pytest.approx(1.2 * 0.2)
    rejected = controller.assess(1.0, 0.02)
    assert not rejected.accepted
    assert rejected.reason == "low_model_quality"
    assert controller.radius_after(0.2, rejected, step_fraction=1.0) == pytest.approx(0.14)
    assert controller.radius_after_rejection(0.2, realized_step=0.066) == pytest.approx(0.0462)
    assert controller.radius_after_rejection(0.2, realized_step=0.3) == pytest.approx(0.14)

    plateau = controller.assess(1.0e-5, -4.2e-9)
    assert plateau.accepted
    assert plateau.reason == "accepted_energy_plateau"
    assert controller.radius_after(0.2, plateau, step_fraction=0.01) == pytest.approx(0.14)

    resolved_increase = controller.assess(1.0e-5, -2.0e-6)
    assert not resolved_increase.accepted
    assert resolved_increase.reason == "energy_increase"


def test_gradient_adaptive_trust_radius_uses_force_not_system_size():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gradient_adaptive_trust_radius

    settings = OptimizerSettings(trust_radius=0.2, min_trust_radius=1.0e-4)
    radius = _gradient_adaptive_trust_radius(
        0.2, np.asarray([16.0 * settings.max_force_tolerance]), settings
    )
    assert radius == pytest.approx(0.2 / 16.0 ** (1.0 / 3.0))
    extended = _gradient_adaptive_trust_radius(
        0.2,
        np.asarray([16.0 * settings.max_force_tolerance, 0.0, 0.0]),
        settings,
    )
    assert extended == pytest.approx(radius)


def test_gradient_adaptive_trust_radius_preserves_ts_and_converged_steps():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gradient_adaptive_trust_radius

    assert _gradient_adaptive_trust_radius(
        0.2, np.asarray([100.0]), OptimizerSettings(stationary_point="transition_state")
    ) == pytest.approx(0.2)
    settings = OptimizerSettings(max_force_tolerance=1.0)
    assert _gradient_adaptive_trust_radius(0.2, np.asarray([0.5]), settings) == pytest.approx(0.2)


def test_optional_line_search_halves_a_rejected_trial():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import OptimizerEvaluation, _evaluate_step_trials

    calls: list[float] = []

    class Service:
        @staticmethod
        def coordinates_from_q(q):
            return np.asarray([[float(q[0]), 0.0, 0.0]])

        @staticmethod
        def coordinate_realization_status(_coordinates, _settings):
            return "valid"

        def evaluate(self, q, *, tag, requested_properties):
            del tag, requested_properties
            value = float(q[0])
            calls.append(value)
            energy = 1.0 if value > 0.75 else -0.25
            return OptimizerEvaluation(
                q=np.asarray([value]),
                coordinates_angstrom=self.coordinates_from_q(q),
                result=PointEvaluationResult(len(calls), value, energy_hartree=energy),
            )

    current = OptimizerEvaluation(
        q=np.zeros(1),
        coordinates_angstrom=np.zeros((1, 3)),
        result=PointEvaluationResult(0, 0.0, energy_hartree=0.0),
    )
    trial, step, _predicted, _actual, _ratio, accepted, message, _rejected = _evaluate_step_trials(
        Service(),
        current,
        np.zeros(1),
        np.asarray([-1.0]),
        np.eye(1),
        np.ones(1),
        OptimizerSettings(
            line_search_reductions=2,
            prefer_analytic_gradient=False,
        ),
        iteration=1,
    )

    assert accepted is True
    assert step == pytest.approx([0.5])
    assert trial.q == pytest.approx([0.5])
    assert message.endswith("_geometry_reduction_1")
    assert calls == pytest.approx([1.0, 0.5, 0.5])


def test_delocalized_line_search_remains_active_after_the_first_step():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import OptimizerEvaluation, _evaluate_step_trials

    calls: list[float] = []

    class Service:
        coordinate_model = SimpleNamespace(kind="simple_delocalized")

        @staticmethod
        def coordinates_from_q(q):
            return np.asarray([[float(q[0]), 0.0, 0.0]])

        @staticmethod
        def coordinate_realization_status(_coordinates, _settings):
            return "valid"

        def evaluate(self, q, *, tag, requested_properties):
            del tag, requested_properties
            value = float(q[0])
            calls.append(value)
            energy = 1.0 if value > 0.75 else -0.25
            return OptimizerEvaluation(
                q=np.asarray([value]),
                coordinates_angstrom=self.coordinates_from_q(q),
                result=PointEvaluationResult(len(calls), value, energy_hartree=energy),
            )

    current = OptimizerEvaluation(
        q=np.zeros(1),
        coordinates_angstrom=np.zeros((1, 3)),
        result=PointEvaluationResult(0, 0.0, energy_hartree=0.0),
    )
    result = _evaluate_step_trials(
        Service(),
        current,
        np.zeros(1),
        np.asarray([-1.0]),
        np.eye(1),
        np.ones(1),
        OptimizerSettings(line_search_reductions=2, prefer_analytic_gradient=False),
        iteration=3,
    )

    assert result[5] is True
    assert result[6].endswith("_geometry_reduction_1")
    assert calls == pytest.approx([1.0, 0.5, 0.5])


def test_line_search_is_confined_to_first_optimization_step():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import OptimizerEvaluation, _evaluate_step_trials

    calls: list[float] = []

    class Service:
        @staticmethod
        def coordinates_from_q(q):
            return np.asarray([[float(q[0]), 0.0, 0.0]])

        @staticmethod
        def coordinate_realization_status(_coordinates, _settings):
            return "valid"

        def evaluate(self, q, *, tag, requested_properties):
            del tag, requested_properties
            value = float(q[0])
            calls.append(value)
            return OptimizerEvaluation(
                q=np.asarray([value]),
                coordinates_angstrom=self.coordinates_from_q(q),
                result=PointEvaluationResult(len(calls), value, energy_hartree=1.0),
            )

    current = OptimizerEvaluation(
        q=np.zeros(1),
        coordinates_angstrom=np.zeros((1, 3)),
        result=PointEvaluationResult(0, 0.0, energy_hartree=0.0),
    )
    result = _evaluate_step_trials(
        Service(),
        current,
        np.zeros(1),
        np.asarray([-1.0]),
        np.eye(1),
        np.ones(1),
        OptimizerSettings(line_search_reductions=3, prefer_analytic_gradient=False),
        iteration=2,
    )

    assert result[5] is False
    assert calls == pytest.approx([1.0])


def test_link_optimizer_accepts_sycart_and_rejects_raw_cartesian_variable_models():
    from matrix_link.optimizer import _require_sonic_optimizer_model

    _require_sonic_optimizer_model(SimpleNamespace(kind="sycart"))

    with pytest.raises(ValueError, match="requires SONIC or.*SYCART"):
        _require_sonic_optimizer_model(SimpleNamespace(kind="cartesian"))


def test_sycart_optimizer_model_reads_frozen_smith_tr_free_basis(monkeypatch, tmp_path):
    from matrix_link import coordinate_model_from_xyzin
    from matrix_link import optimizer as optimizer_module
    import matrix_smith

    monkeypatch.setattr(
        optimizer_module,
        "read_xyzin_geometry",
        lambda _path: SimpleNamespace(
            atoms=("O", "H", "H"),
            coordinates_angstrom=np.zeros((3, 3)),
        ),
    )
    vectors = np.eye(9, dtype=float)[:3]
    monkeypatch.setattr(
        matrix_smith,
        "read_sycart_definition_from_xyzin",
        lambda _path: SimpleNamespace(
            point_group="C2v",
            target_rank=3,
            vectors=tuple(tuple(row) for row in vectors),
            irreps=("A1", "B1", "B2"),
        ),
    )

    model = coordinate_model_from_xyzin(
        tmp_path / "water.xyzin",
        kind="cartesian-symmetry",
        task_regime="MINIMUM",
    )

    assert model.kind == "sycart"
    assert model.labels == ("SYC001",)
    np.testing.assert_allclose(model.directions_angstrom, vectors[:1])

    with pytest.raises(ValueError, match="only totally symmetric coordinates"):
        coordinate_model_from_xyzin(
            tmp_path / "water.xyzin",
            kind="sycart",
            coordinates=("SYC001", "SYC002"),
            task_regime="MINIMUM",
        )

    branch_model = coordinate_model_from_xyzin(
        tmp_path / "water.xyzin",
        kind="sycart",
        coordinates=("SYC001", "SYC002", "SYC003"),
        task_regime="SYMMETRY_LOWERED_BRANCH",
    )
    assert branch_model.labels == ("SYC001", "SYC002", "SYC003")


def test_matrix_free_sycart_matches_frozen_dense_total_symmetric_projector(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import coordinate_model_from_xyzin
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater matrix-free SYCART\n"
        "O  0.00000000  0.00000000  0.11730000\n"
        "H  0.00000000  0.75720000 -0.46920000\n"
        "H  0.00000000 -0.75720000 -0.46920000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)

    dense = coordinate_model_from_xyzin(xyzin, kind="sycart", task_regime="MINIMUM")
    matrix_free = coordinate_model_from_xyzin(
        xyzin,
        kind="sycart",
        task_regime="MINIMUM",
        matrix_free=True,
    )
    runtime = matrix_free.sycart_matrix_free_runtime
    assert runtime is not None
    assert matrix_free.directions_angstrom.shape == (9, 0)
    assert runtime.active_rank == len(dense.labels)
    dense_projector = dense.directions_angstrom.T @ dense.directions_angstrom
    probe = np.arange(1.0, 10.0)
    np.testing.assert_allclose(
        runtime.project(probe),
        dense_projector @ probe,
        rtol=0.0,
        atol=2.0e-11,
    )
    assert runtime.stored_value_count < dense_projector.size * 2


def test_ordinary_sonic_step_reuses_cached_tangent_without_rebuilding_b(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import OptimizerSettings, coordinate_model_from_xyzin
    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater cached SONIC tangent\n"
        "O  0.00000000  0.00000000  0.11730000\n"
        "H  0.00000000  0.75720000 -0.46920000\n"
        "H  0.00000000 -0.75720000 -0.46920000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    model = coordinate_model_from_xyzin(xyzin, kind="sonic", task_regime="MINIMUM")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        engine_command="true",
        settings=OptimizerSettings(),
    )
    q = np.zeros(len(model.labels))
    service.initialize_coordinate_projector(q, service.reference_coordinates)
    trial_q = q.copy()
    trial_q[0] = 1.0e-3

    coordinates = service.coordinates_from_q(trial_q)

    assert service._last_backtransform_diagnostics is not None
    assert service._last_backtransform_diagnostics["method"] == "CACHED_TANGENT_HARD_FIXED_POINT"
    assert service._last_backtransform_diagnostics["corrector_iterations"] == 0
    np.testing.assert_allclose(service.actual_q(coordinates), trial_q, atol=2.0e-12)


def test_default_sonic_chart_uses_unique_ids_when_display_names_repeat(tmp_path, monkeypatch):
    from dataclasses import replace
    import matrix_smith
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import coordinate_model_from_xyzin

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater duplicate display names\n"
        "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\n"
        "H 0.0 -0.7572 -0.4692\n", encoding="utf-8"
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    matrix_smith.write_gicforge_build_sections(xyzin)
    original = matrix_smith.read_gic_definition_from_xyzin
    frozen = original(xyzin)
    repeated = replace(
        frozen,
        gics=tuple(replace(gic, name="Repeated") for gic in frozen.gics),
    )
    monkeypatch.setattr(matrix_smith, "read_gic_definition_from_xyzin", lambda *a, **k: repeated)

    model = coordinate_model_from_xyzin(xyzin, kind="sonic", task_regime="MINIMUM")
    assert model.labels == tuple(gic.identifier for gic in repeated.gics)
    assert len(set(model.labels)) == len(model.labels)


def test_transition_state_trial_acceptance_matches_gdv_dxrfo():
    from matrix_link.optimizer_controller import ControllerSettings, TrustRegionController

    controller = TrustRegionController(ControllerSettings(acceptance_threshold=0.1))
    matched_uphill = controller.assess(-2.0e-3, -1.6e-3, stationary_point="transition_state")
    assert matched_uphill.accepted
    assert matched_uphill.ratio == pytest.approx(0.8)

    opposite_sign = controller.assess(-2.0e-3, 1.6e-3, stationary_point="transition_state")
    assert opposite_sign.accepted
    assert opposite_sign.reason == "gdv_dxrfo_step"
    assert opposite_sign.ratio == pytest.approx(-0.8)

    underestimated_by_100 = controller.assess(-1.0e-3, -1.0e-1, stationary_point="transition_state")
    assert underestimated_by_100.accepted
    assert underestimated_by_100.ratio == pytest.approx(100.0)


@pytest.mark.parametrize("ratio", [0.69, 0.80, 1.00, 1.20, 1.31])
def test_transition_state_default_keeps_gdv_dxmaxt_fixed(ratio):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _accepted_optimizer_trust_update

    damping, radius = _accepted_optimizer_trust_update(
        0.3,
        0.3,
        ratio,
        1.0,
        0.2,
        OptimizerSettings(
            stationary_point="transition_state",
            compute_final_hessian=False,
            verify_irc=False,
        ),
    )

    assert damping == 0.0
    assert radius == pytest.approx(0.3)


def test_transition_state_default_does_not_apply_upddxm_source_bounds():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _accepted_optimizer_trust_update

    settings = OptimizerSettings(
        stationary_point="transition_state",
        min_trust_radius=1.0e-8,
        max_trust_radius=0.3,
        compute_final_hessian=False,
        verify_irc=False,
    )
    _damping, lower = _accepted_optimizer_trust_update(0.0, 0.01, 0.0, 1.0, 0.0, settings)
    _damping, upper = _accepted_optimizer_trust_update(0.0, 4.0, 1.0, 1.0, 0.0, settings)

    assert lower == pytest.approx(0.01)
    assert upper == pytest.approx(4.0)


def test_pre_evaluation_rejection_contracts_from_rejected_candidate_not_roundoff():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import (
        OptimizerEvaluation,
        StepProposal,
        _rejected_optimizer_cartesian_step,
        _rejected_optimizer_trust_update,
    )

    coordinates = np.zeros((2, 3), dtype=float)
    current = OptimizerEvaluation(
        q=np.zeros(1, dtype=float),
        coordinates_angstrom=coordinates,
        result=PointEvaluationResult(0, 0.0, energy_hartree=-1.0),
    )
    numerical_alias = OptimizerEvaluation(
        q=current.q.copy(),
        coordinates_angstrom=coordinates + 1.0e-15,
        result=current.result,
    )
    proposal = StepProposal(
        step=np.asarray([0.2]),
        policy="unit_test",
        hessian_min_eigenvalue=1.0,
        hessian_condition=1.0,
        damping_shift=0.0,
        cartesian_rmsd_angstrom=0.1478,
    )

    rejected_size = _rejected_optimizer_cartesian_step(
        current,
        numerical_alias,
        proposal,
        "rejected_invalid_geometry",
    )
    assert rejected_size == pytest.approx(0.1478)
    _damping, radius = _rejected_optimizer_trust_update(
        0.0,
        0.2,
        rejected_size,
        OptimizerSettings(),
    )
    assert radius == pytest.approx(0.10346)
    assert radius > OptimizerSettings().min_trust_radius


def test_evaluated_energy_rejection_contracts_from_evaluated_trial():
    from matrix_link import PointEvaluationResult
    from matrix_link.optimizer import (
        OptimizerEvaluation,
        StepProposal,
        _rejected_optimizer_cartesian_step,
    )

    current = OptimizerEvaluation(
        q=np.zeros(1, dtype=float),
        coordinates_angstrom=np.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        result=PointEvaluationResult(0, 0.0, energy_hartree=-1.0),
    )
    trial = OptimizerEvaluation(
        q=np.ones(1, dtype=float),
        coordinates_angstrom=np.asarray([[-0.54, 0.0, 0.0], [0.54, 0.0, 0.0]]),
        result=PointEvaluationResult(1, 1.0, energy_hartree=-0.9),
    )
    proposal = StepProposal(
        step=np.asarray([0.2]),
        policy="unit_test",
        hessian_min_eigenvalue=1.0,
        hessian_condition=1.0,
        damping_shift=0.0,
        cartesian_rmsd_angstrom=0.15,
    )

    rejected_size = _rejected_optimizer_cartesian_step(
        current,
        trial,
        proposal,
        "rejected_energy_increase",
    )
    assert rejected_size == pytest.approx(0.04)


def test_transition_state_gdv_acceptance_does_not_depend_on_stationarity_override():
    from matrix_link.optimizer_controller import (
        ControllerSettings,
        TrustRegionController,
    )

    controller = TrustRegionController(ControllerSettings(acceptance_threshold=0.1))
    improved = controller.assess(
        -1.0e-3,
        1.0e-3,
        stationary_point="transition_state",
        current_stationarity_norm=5.0e-4,
        trial_stationarity_norm=2.0e-4,
        stationarity_resolution=1.0e-12,
    )
    worse = controller.assess(
        -1.0e-3,
        1.0e-3,
        stationary_point="transition_state",
        current_stationarity_norm=5.0e-4,
        trial_stationarity_norm=6.0e-4,
        stationarity_resolution=1.0e-12,
    )

    assert improved.accepted
    assert improved.reason == "gdv_dxrfo_step"
    assert improved.ratio == pytest.approx(-1.0)
    assert worse.accepted
    assert worse.reason == "gdv_dxrfo_step"
    assert worse.ratio == pytest.approx(-1.0)


def test_gdv_dxrfo_has_no_rejected_model_secant_path():
    from matrix_link.optimizer import _rejected_transition_state_secant_policy

    assert not _rejected_transition_state_secant_policy(
        "rejected_signed_model_mismatch",
        True,
    )
    assert not _rejected_transition_state_secant_policy(
        "rejected_low_model_quality",
        True,
    )
    assert not _rejected_transition_state_secant_policy(
        "rejected_invalid_geometry",
        True,
    )
    assert not _rejected_transition_state_secant_policy(
        "rejected_signed_model_mismatch",
        False,
    )


def test_rejected_transition_state_secant_uses_only_same_epoch_analytic_gradients():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerEvaluation,
        _hessian_secant_update_applied,
        _rejected_transition_state_secant_data,
        _update_hessian,
    )

    current_coordinates = np.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
    trial_coordinates = np.asarray([[-0.6, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
    current_cartesian_gradient = np.asarray([0.02, 0.0, 0.0, 0.0, 0.0, 0.0])
    trial_cartesian_gradient = np.asarray([0.20, 0.0, 0.0, 0.0, 0.0, 0.0])
    current = OptimizerEvaluation(
        q=np.zeros(1),
        coordinates_angstrom=current_coordinates,
        result=PointEvaluationResult(
            0,
            0.0,
            energy_hartree=-1.0,
            gradient_hartree_per_bohr=current_cartesian_gradient,
        ),
        chart_epoch=3,
    )
    trial = OptimizerEvaluation(
        q=np.asarray([0.2]),
        coordinates_angstrom=trial_coordinates,
        result=PointEvaluationResult(
            1,
            0.2,
            energy_hartree=-1.1,
            gradient_hartree_per_bohr=trial_cartesian_gradient,
        ),
        chart_epoch=3,
    )
    service = SimpleNamespace(
        coordinate_directions=lambda _coordinates: np.asarray(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float
        )
    )
    settings = OptimizerSettings(stationary_point="transition_state")
    current_covector = np.asarray([0.02 * ANGSTROM_TO_BOHR])

    secant = _rejected_transition_state_secant_data(
        service,
        current,
        trial,
        current_covector,
        settings,
    )
    assert secant is not None
    step, y, cartesian_step = secant
    updated, status = _update_hessian(
        np.asarray([[-0.1]]),
        step,
        y,
        settings,
        metric=np.ones((1, 1)),
        cartesian_step_bohr=cartesian_step,
    )
    assert _hessian_secant_update_applied(status)
    np.testing.assert_allclose(updated @ step, y, atol=1.0e-12)

    different_epoch = OptimizerEvaluation(
        q=trial.q,
        coordinates_angstrom=trial.coordinates_angstrom,
        result=trial.result,
        chart_epoch=4,
    )
    assert (
        _rejected_transition_state_secant_data(
            service,
            current,
            different_epoch,
            current_covector,
            settings,
        )
        is None
    )
    assert (
        _rejected_transition_state_secant_data(
            service,
            current,
            trial,
            current_covector,
            OptimizerSettings(stationary_point="minimum"),
        )
        is None
    )


def test_transition_mode_reference_does_not_depend_on_final_hessian_request():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _initial_transition_mode_reference

    hessian = np.diag((0.3, -0.2, 0.6))
    settings = OptimizerSettings(
        stationary_point="transition_state",
        transition_mode=0,
        compute_final_hessian=False,
    )

    reference = _initial_transition_mode_reference(
        hessian,
        np.eye(3),
        settings,
        coordinate_unit_scales=np.ones(3),
        coordinate_directions=np.eye(3),
        coordinates_angstrom=np.zeros((1, 3)),
    )

    assert reference is not None
    assert np.abs(reference.cartesian_vector[1]) == pytest.approx(1.0)


def test_transition_mode_tracks_a_near_degenerate_cartesian_subspace():
    from matrix_link.optimizer import OptimizerSettings, _select_transition_mode

    settings = OptimizerSettings(
        stationary_point="transition_state",
        min_hessian_eigenvalue=1.0e-4,
    )
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    initial = np.eye(6)[:, :3]
    _index, _overlap, reference = _select_transition_mode(
        initial,
        settings,
        None,
        coordinates,
        eigenvalues=np.asarray((-1.0, -0.99995, 0.5)),
    )
    angle = 0.61
    rotated = initial.copy()
    rotated[:, 0] = np.cos(angle) * initial[:, 0] + np.sin(angle) * initial[:, 1]
    rotated[:, 1] = -np.sin(angle) * initial[:, 0] + np.cos(angle) * initial[:, 1]
    _index, overlap, tracked = _select_transition_mode(
        rotated,
        settings,
        reference,
        coordinates,
        eigenvalues=np.asarray((-1.00002, -0.99998, 0.5)),
    )

    assert overlap == pytest.approx(1.0)
    assert reference.cartesian_subspace is not None
    assert tracked.cartesian_subspace is not None
    np.testing.assert_allclose(
        tracked.cartesian_subspace @ tracked.cartesian_subspace.T,
        reference.cartesian_subspace @ reference.cartesian_subspace.T,
        atol=1.0e-12,
    )


def test_exact_irc_mode_is_unique_negative_not_largest_tracked_overlap():
    from matrix_link.optimizer import (
        OptimizerSettings,
        TransitionModeReference,
        _select_exact_index_one_transition_mode,
    )

    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    candidates = np.eye(6)[:, :3]
    tracked_positive_mode = TransitionModeReference(
        cartesian_vector=candidates[:, 2],
        coordinates_angstrom=coordinates,
        optimizer_vector=np.eye(3)[:, 2],
    )

    index, overlap, selected = _select_exact_index_one_transition_mode(
        candidates,
        np.eye(3),
        np.asarray((0.2, -0.4, 0.7)),
        OptimizerSettings(stationary_point="transition_state"),
        tracked_positive_mode,
        coordinates,
    )

    assert index == 1
    assert overlap == pytest.approx(0.0)
    assert selected.selection_policy == "exact_unique_negative_mode"
    np.testing.assert_allclose(np.abs(selected.cartesian_vector), candidates[:, 1])


def test_exact_irc_mode_uses_cartesian_hessian_outside_active_symmetry_block():
    from matrix_link.optimizer import (
        _cartesian_mode_active_subspace_fraction,
        _select_exact_cartesian_transition_mode,
    )

    mode, overlap, frequencies = _select_exact_cartesian_transition_mode(
        ("H",),
        np.zeros((1, 3), dtype=float),
        np.diag((0.3, -0.2, 0.5)),
        None,
    )
    active_totally_symmetric_directions = np.asarray(
        ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=float,
    )

    assert overlap == pytest.approx(1.0)
    assert sum(value < -1.0e-6 for value in frequencies) == 1
    np.testing.assert_allclose(np.abs(mode), (0.0, 1.0, 0.0), atol=1.0e-12)
    assert _cartesian_mode_active_subspace_fraction(
        mode,
        active_totally_symmetric_directions,
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_irc_descent_releases_saddle_symmetry_and_normalizes_first_step():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import (
        _normalized_irc_descent,
        _release_irc_gradient_symmetry,
    )

    raw = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=np.ones((1, 3)),
        execution={"link_evaluation_tag": "irc-forward-000"},
    )
    released = _release_irc_gradient_symmetry(raw)
    descent = _normalized_irc_descent(
        np.asarray((1.0e-8, -2.0e-8, 1.0e-8)),
        metric=np.diag((1.0, 4.0, 9.0)),
        step_limit=0.05,
        settings=OptimizerSettings(),
    )

    np.testing.assert_allclose(released.gradient_hartree_per_bohr, raw.gradient_hartree_per_bohr)
    assert released.execution["gradient_symmetry_contract"] == "released_for_irc_descent"
    assert descent is not None
    assert np.sqrt(descent @ np.diag((1.0, 4.0, 9.0)) @ descent) == pytest.approx(0.05)
    assert np.dot(descent, np.asarray((1.0e-8, -2.0e-8, 1.0e-8))) < 0.0


def test_mass_weighted_irc_descent_is_invariant_to_linear_coordinate_change():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _normalized_irc_descent

    settings = OptimizerSettings()
    gradient = np.asarray((0.3, -0.2))
    metric = np.asarray(((2.0, 0.4), (0.4, 1.5)))
    transform = np.asarray(((2.0, 0.3), (-0.4, 1.2)))
    inverse = np.linalg.inv(transform)
    transformed_gradient = inverse.T @ gradient
    transformed_metric = inverse.T @ metric @ inverse

    step = _normalized_irc_descent(
        gradient,
        metric=metric,
        step_limit=0.07,
        settings=settings,
    )
    transformed_step = _normalized_irc_descent(
        transformed_gradient,
        metric=transformed_metric,
        step_limit=0.07,
        settings=settings,
    )

    assert step is not None and transformed_step is not None
    np.testing.assert_allclose(transformed_step, transform @ step, atol=1.0e-12)


def test_irc_predictor_corrector_is_stable_on_stiff_saddle_quadratic():
    from matrix_link.optimizer import (
        _irc_dwi_corrector,
        _irc_local_quadratic_predictor,
    )

    hessian = np.diag((-1.0, 10.0, 100.0))
    initial = np.asarray((0.05, 1.0e-3, 1.0e-3))
    gradient = hessian @ initial
    step_length = 0.05

    explicit = initial - step_length * gradient / np.linalg.norm(gradient)
    predictor, subdivisions = _irc_local_quadratic_predictor(
        initial,
        gradient,
        hessian,
        step_length,
    )
    predictor_gradient = hessian @ predictor
    corrected, error, corrector_subdivisions = _irc_dwi_corrector(
        initial,
        0.5 * initial @ hessian @ initial,
        gradient,
        hessian,
        predictor,
        0.5 * predictor @ hessian @ predictor,
        predictor_gradient,
        hessian,
        step_length,
    )

    energy = lambda value: 0.5 * value @ hessian @ value
    assert energy(explicit) > energy(initial)
    assert energy(predictor) < energy(initial)
    assert energy(corrected) < energy(initial)
    assert corrected[0] > initial[0]
    assert np.linalg.norm(corrected[1:]) < np.linalg.norm(initial[1:])
    assert subdivisions >= 32
    assert corrector_subdivisions >= subdivisions
    assert error < 1.0e-4


def test_irc_predictor_corrector_is_invariant_to_orthogonal_cartesian_frame():
    from matrix_link.optimizer import _irc_local_quadratic_predictor

    hessian = np.asarray(((-0.8, 0.1), (0.1, 20.0)))
    initial = np.asarray((0.08, 2.0e-3))
    gradient = hessian @ initial
    angle = 0.731
    rotation = np.asarray(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))

    predicted, _ = _irc_local_quadratic_predictor(
        initial,
        gradient,
        hessian,
        0.04,
    )
    rotated_predicted, _ = _irc_local_quadratic_predictor(
        rotation @ initial,
        rotation @ gradient,
        rotation @ hessian @ rotation.T,
        0.04,
    )

    np.testing.assert_allclose(rotated_predicted, rotation @ predicted, atol=1.0e-13)


def test_irc_minimum_convergence_requires_leaving_saddle_region():
    from matrix_link.optimizer import _irc_minimum_convergence_ready

    common = {
        "initial_gradient_norm": 4.0e-5,
        "nominal_step": 0.05,
        "tolerance": 1.0e-4,
    }
    assert not _irc_minimum_convergence_ready(
        gradient_norm=5.0e-5,
        peak_gradient_norm=8.0e-5,
        cumulative_arc=0.30,
        **common,
    )
    assert not _irc_minimum_convergence_ready(
        gradient_norm=5.0e-5,
        peak_gradient_norm=4.0e-4,
        cumulative_arc=0.10,
        **common,
    )
    assert _irc_minimum_convergence_ready(
        gradient_norm=5.0e-5,
        peak_gradient_norm=4.0e-4,
        cumulative_arc=0.30,
        **common,
    )


def test_irc_target_rmsd_accepts_only_oracle_topology_automorphisms():
    from matrix_link.optimizer import (
        _irc_target_topology_permutations,
        _minimum_permutation_aligned_rmsd,
    )

    atoms = ("O", "H", "H", "O", "H", "H")
    target = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.96, 0.0, 0.0),
            (-0.24, 0.93, 0.0),
            (2.9, 0.1, 0.0),
            (3.86, 0.1, 0.0),
            (2.66, 1.03, 0.0),
        )
    )
    exchanged = target[np.asarray((3, 5, 4, 0, 2, 1))]
    permutations = _irc_target_topology_permutations(atoms, target)

    assert len(permutations) == 8
    assert _minimum_permutation_aligned_rmsd(
        exchanged,
        target,
        permutations,
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_irc_target_assignment_is_bijective_when_both_branches_are_near_one_minimum():
    from matrix_link.optimizer import (
        _irc_distinct_target_assignment,
        _irc_target_topology_permutations,
    )

    atoms = ("H", "H")
    targets = (
        np.asarray(((-0.35, 0.0, 0.0), (0.35, 0.0, 0.0))),
        np.asarray(((-0.60, 0.0, 0.0), (0.60, 0.0, 0.0))),
    )
    branches = (
        np.asarray(((-0.355, 0.0, 0.0), (0.355, 0.0, 0.0))),
        np.asarray(((-0.36, 0.0, 0.0), (0.36, 0.0, 0.0))),
    )
    permutations = tuple(_irc_target_topology_permutations(atoms, target) for target in targets)

    rmsds, assignment = _irc_distinct_target_assignment(
        branches,
        targets,
        permutations,
    )

    assert assignment == (0, 1)
    assert rmsds[0] < 0.075
    assert rmsds[1] > 0.075


def test_irc_target_tolerance_is_tighter_than_basin_screening_distance():
    from matrix_link import OptimizerSettings

    settings = OptimizerSettings()
    assert settings.irc_target_rmsd_tolerance == pytest.approx(0.075)
    assert settings.irc_target_rmsd_tolerance < 0.25


def test_numerical_gradient_standard_is_one_sided_without_implicit_verification():
    from matrix_link import OptimizerSettings

    settings = OptimizerSettings()
    assert settings.one_sided_until_convergence
    assert settings.final_gradient_verification is False

    geometry_seed = OptimizerSettings(
        convergence_profile="geometry_seed",
        prefer_analytic_gradient=False,
        fd_stencil_policy="one_sided_only",
    )
    assert geometry_seed.two_sided is False
    assert geometry_seed.final_gradient_verification is False


def test_geometry_seed_convergence_profile_matches_xtb_normal_contract():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gaussian_like_convergence

    settings = OptimizerSettings(convergence_profile="geometry-seed")
    converged = _gaussian_like_convergence(
        settings,
        -5.0e-6,
        np.asarray([6.0e-4, 8.0e-4]),
        np.asarray([1.0]),
    )
    assert converged == {
        "energy": True,
        "gradient_norm": True,
        "nonincreasing_energy": True,
    }

    assert not all(
        _gaussian_like_convergence(
            settings,
            2.0e-10,
            np.asarray([0.0]),
            np.asarray([0.0]),
        ).values()
    )
    assert not all(
        _gaussian_like_convergence(
            settings,
            -1.0e-7,
            np.asarray([8.0e-4, 8.0e-4]),
            np.asarray([0.0]),
        ).values()
    )


def test_geometry_seed_never_uses_unevaluated_berny_convergence():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer_convergence import gaussian_minimum_prospective_convergence

    settings = OptimizerSettings(
        convergence_profile="geometry_seed",
        stationary_point="minimum",
    )

    assert (
        gaussian_minimum_prospective_convergence(
            settings,
            np.zeros(3),
            np.zeros(3),
        )
        is None
    )


def test_gdv_transition_state_convergence_does_not_require_energy_change():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gaussian_like_convergence

    convergence = _gaussian_like_convergence(
        OptimizerSettings(stationary_point="transition_state"),
        3.5e-6,
        np.asarray([4.49e-4, *([0.0] * 14)]),
        np.asarray([1.48e-3, *([0.0] * 14)]),
    )

    assert convergence["energy"] is True
    assert all(convergence.values())


def test_gdv_transition_state_tests_proposed_displacement_before_qm():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gdv_transition_state_prospective_convergence

    convergence = _gdv_transition_state_prospective_convergence(
        OptimizerSettings(stationary_point="transition_state"),
        np.asarray([4.49e-4, *([0.0] * 14)]),
        np.asarray([1.48e-3, *([0.0] * 20)]),
    )

    assert convergence is not None
    assert all(convergence.values())


def test_accepted_energy_change_preserves_downhill_sign():
    from matrix_link.optimizer import _signed_energy_change

    assert _signed_energy_change(-10.0, -10.2) == pytest.approx(-0.2)
    assert _signed_energy_change(-10.0, -9.8) == pytest.approx(0.2)


def test_geometry_seed_profile_is_role_based_and_minimum_only():
    from matrix_link import OptimizerSettings

    assert OptimizerSettings().convergence_profile == "stationary"
    assert OptimizerSettings(convergence_profile="geometry-seed").convergence_profile == (
        "geometry_seed"
    )
    with pytest.raises(ValueError, match="defined only for minima"):
        OptimizerSettings(
            convergence_profile="geometry-seed",
            stationary_point="transition_state",
        )


def test_numerical_geometry_seed_force_is_invariant_to_sonic_scaling():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import (
        GeometryEvaluationService,
        OptimizerCoordinateModel,
        _convergence_gradient,
    )

    physical_cartesian_gradient = np.asarray([4.0e-4, -3.0e-4, 0.0])
    coordinates = np.zeros((1, 3), dtype=float)
    evaluation = SimpleNamespace(
        coordinates_angstrom=coordinates,
        gradient_hartree_per_bohr=None,
    )
    settings = OptimizerSettings(convergence_profile="geometry-seed")

    recovered = []
    for scale in (0.5, 3.0):
        directions_angstrom = np.asarray([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
        service = GeometryEvaluationService.__new__(GeometryEvaluationService)
        service.coordinate_model = OptimizerCoordinateModel(
            kind="sonic",
            labels=("q1", "q2"),
            directions_angstrom=directions_angstrom,
            metric_diagonal=np.ones(2),
        )
        service.coordinate_directions = lambda _coordinates=None, value=directions_angstrom: value
        directions_bohr = directions_angstrom * 1.8897261254578281
        internal_gradient = directions_bohr @ physical_cartesian_gradient
        recovered.append(_convergence_gradient(evaluation, internal_gradient, settings, service))

    np.testing.assert_allclose(recovered[0], physical_cartesian_gradient, atol=1.0e-14)
    np.testing.assert_allclose(recovered[1], physical_cartesian_gradient, atol=1.0e-14)


def test_frozen_protocol_activates_gdiis_exactly_at_second_iteration():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gdiis_is_active

    settings = OptimizerSettings()
    assert settings.gdiis_start == 2
    assert not _gdiis_is_active(1, settings)
    assert _gdiis_is_active(2, settings)


def test_controlled_gdiis_oscillation_controls_are_validated_and_configurable():
    from matrix_link import OptimizerSettings

    settings = OptimizerSettings(
        gdiis_reference_cosine=0.15,
        gdiis_force_growth_factor=1.10,
        gdiis_guard_contraction_factor=0.8,
        trust_region_contraction_factor=0.7,
        trust_region_expansion_factor=1.2,
    )
    assert settings.gdiis_reference_cosine == 0.15
    assert settings.gdiis_force_growth_factor == 1.10
    assert settings.gdiis_guard_contraction_factor == 0.8
    with pytest.raises(ValueError, match="gdiis_reference_cosine"):
        OptimizerSettings(gdiis_reference_cosine=1.1)
    with pytest.raises(ValueError, match="gdiis_force_growth_factor"):
        OptimizerSettings(gdiis_force_growth_factor=0.9)


def test_controlled_gdiis_accepts_two_point_history():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _safeguarded_gdiis_step

    hessian = np.eye(2)
    history = [
        (np.asarray([1.0, 0.0]), 0.5, np.asarray([1.0, 0.0])),
        (np.asarray([0.0, 1.0]), 0.5, np.asarray([0.0, 1.0])),
    ]
    result = _safeguarded_gdiis_step(
        history,
        history[-1][0],
        history[-1][2],
        hessian,
        OptimizerSettings(),
    )

    assert result.attempted
    assert result.retained_history_size == 2


def test_frozen_protocol_never_activates_gdiis_for_transition_states():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gdiis_is_active

    settings = OptimizerSettings(stationary_point="transition_state")
    assert not _gdiis_is_active(settings.gdiis_start, settings)
    assert not _gdiis_is_active(settings.max_steps, settings)


def test_controlled_gdiis_retains_last_admissible_prefix_without_pruning_singular_history():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _safeguarded_gdiis_step

    e = np.eye(3)
    history = [(e[0], 0.5, e[0]), (e[0], 0.5, e[0]), (e[1], 0.5, e[1]), (e[2], 0.5, e[2])]
    result = _safeguarded_gdiis_step(history, e[2], e[2], np.eye(3), OptimizerSettings())
    assert result.step is not None
    assert "n=3:singular_overlap" in result.status
    assert result.discarded_history_size == 0
    assert result.retained_history_size == 4


def test_regularized_gdiis_coefficients_satisfy_affine_and_magnitude_bounds():
    from matrix_link.optimizer import _regularized_gdiis_coefficients

    gradients = np.asarray(
        ((1.0, 0.0, 0.0), (0.9, 0.1, 0.0), (0.8, 0.0, 0.1)),
        dtype=float,
    )
    overlap = gradients @ gradients.T
    overlap /= float(np.max(np.diag(overlap)))
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    coefficients, regularization = _regularized_gdiis_coefficients(
        eigenvalues,
        eigenvectors,
        2.0,
    )

    assert coefficients is not None
    assert regularization > 0.0
    np.testing.assert_allclose(np.sum(coefficients), 1.0, atol=1.0e-12)
    assert float(np.max(np.abs(coefficients))) <= 2.0 + 1.0e-12


def test_regularized_gdiis_must_improve_on_the_available_rfo_model_step():
    from matrix_link.optimizer import _regularized_gdiis_step_is_preferred

    gradient = np.asarray([1.0, 0.0])
    hessian = np.eye(2)
    better_model_step = np.asarray([-0.8, 0.0])
    weaker_regularized_step = np.asarray([-0.2, 0.0])

    assert not _regularized_gdiis_step_is_preferred(
        "accepted:regularized=0.01",
        gradient,
        hessian,
        weaker_regularized_step,
        better_model_step,
    )
    assert _regularized_gdiis_step_is_preferred(
        "accepted:regularized=0.01",
        gradient,
        hessian,
        better_model_step,
        weaker_regularized_step,
    )
    assert _regularized_gdiis_step_is_preferred(
        "accepted",
        gradient,
        hessian,
        weaker_regularized_step,
        better_model_step,
    )


def test_controlled_gdiis_prunes_opposite_direction_history():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _safeguarded_gdiis_step

    gradients = np.eye(3)
    history = [(np.asarray((10.0, 0.0, 0.0)), 0.0, g) for g in gradients]
    result = _safeguarded_gdiis_step(
        history,
        np.zeros(3),
        gradients[0],
        np.eye(3),
        OptimizerSettings(),
    )
    assert result.step is None
    assert "criterion_a" in result.status
    assert result.discarded_history_size == 2
    assert result.retained_history_size == 1


def test_sonic_optimizer_metric_is_the_complete_physical_wilson_metric():
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        GeometryEvaluationService,
        OptimizerCoordinateModel,
        OptimizerSettings,
    )

    directions_angstrom = np.asarray(
        [
            [2.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
        ]
    )
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("hard", "soft"),
        directions_angstrom=directions_angstrom,
        metric_diagonal=np.ones(2),
    )
    service.settings = OptimizerSettings()
    service._sonic_definition = SimpleNamespace(
        gics=(
            SimpleNamespace(family="STRETCH", irrep="A"),
            SimpleNamespace(family="FRAG_TRANSLATION", irrep="A"),
        )
    )
    service._sonic_coordinate_indices = (0, 1)
    service.coordinate_directions = lambda _coordinates=None: directions_angstrom

    directions_bohr = directions_angstrom * ANGSTROM_TO_BOHR
    expected = directions_bohr @ directions_bohr.T

    np.testing.assert_allclose(service.optimizer_metric(), expected, atol=1.0e-14)


def test_force_field_hessian_uses_oracle_atlas_source_before_target(monkeypatch, tmp_path):
    import matrix_chem
    import matrix_smith
    from matrix_link.optimizer import (
        OptimizerCoordinateModel,
        optimizer_hessian_from_cartesian,
        optimizer_hessian_from_force_field_cartesian,
    )
    import matrix_link.optimizer as optimizer_module

    target_definition = SimpleNamespace(
        symmetrize=False,
        point_group="C1",
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),),
    )
    target_direction_bohr = np.asarray([[1.0, 1.0, 1.0]]) / np.sqrt(3.0)
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("target",),
        directions_angstrom=target_direction_bohr / 1.8897261254578281,
        metric_diagonal=np.ones(1),
        sonic_definition=target_definition,
    )
    source_definition = SimpleNamespace(target_rank=2)
    observed = {}

    def build_source(_path, **kwargs):
        observed.update(kwargs)
        return source_definition

    monkeypatch.setattr(matrix_smith, "build_gic_definition_from_xyzin", build_source)
    monkeypatch.setattr(
        matrix_chem,
        "read_oracle_coordinate_atlas_contract",
        lambda _path: SimpleNamespace(task_regime="TRANSITION_STATE"),
    )
    monkeypatch.setattr(
        matrix_smith,
        "build_gic_b_matrix",
        lambda _definition, coordinates_angstrom: SimpleNamespace(
            rows=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        ),
    )
    monkeypatch.setattr(
        optimizer_module,
        "_optimizer_directions_at_geometry",
        lambda _model, _definition, _geometry: target_direction_bohr,
    )
    xyzin = tmp_path / "source.xyzin"
    xyzin.write_text("", encoding="utf-8")
    cartesian = np.diag([2.0, 3.0, 7.0])

    force_field = optimizer_hessian_from_force_field_cartesian(
        cartesian,
        model,
        xyzin_path=xyzin,
    )
    qm = optimizer_hessian_from_cartesian(cartesian, model)

    assert "fragment_mode" not in observed
    assert observed["symmetry_group"] == "C1"
    assert observed["fragment_context"] == "transition_state"
    assert force_field[0, 0] == pytest.approx(5.0 / 3.0)
    assert qm[0, 0] == pytest.approx(4.0)


def test_projected_sonic_unit_scales_require_an_explicit_projection():
    from matrix_link.optimizer import OptimizerCoordinateModel

    with pytest.raises(ValueError, match="require a SONIC projection"):
        OptimizerCoordinateModel(
            kind="sonic",
            labels=("q",),
            directions_angstrom=np.ones((1, 3)),
            metric_diagonal=np.ones(1),
            projected_unit_scales=np.ones(1),
        )


def test_projected_sonic_unit_scales_must_be_positive():
    from matrix_link.optimizer import OptimizerCoordinateModel

    with pytest.raises(ValueError, match="finite and positive"):
        OptimizerCoordinateModel(
            kind="sonic",
            labels=("q",),
            directions_angstrom=np.ones((1, 3)),
            metric_diagonal=np.ones(1),
            sonic_labels=("source",),
            sonic_from_coordinates=np.ones((1, 1)),
            projected_unit_scales=np.zeros(1),
        )


def test_exact_projected_targets_require_a_sonic_projection():
    from matrix_link.optimizer import OptimizerCoordinateModel

    with pytest.raises(ValueError, match="require a SONIC projection"):
        OptimizerCoordinateModel(
            kind="sonic",
            labels=("q",),
            directions_angstrom=np.ones((1, 3)),
            metric_diagonal=np.ones(1),
            exact_projected_targets=True,
        )


def test_qm_hessian_uses_the_declared_source_geometry_tangent(monkeypatch):
    import matrix_link.optimizer as optimizer_module
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerCoordinateModel,
        optimizer_hessian_from_cartesian,
    )

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q",),
        directions_angstrom=np.asarray([[1.0, 0.0, 0.0]]) / ANGSTROM_TO_BOHR,
        metric_diagonal=np.ones(1),
        sonic_definition=SimpleNamespace(),
    )
    source_geometry = np.asarray(((0.0, 0.0, 0.0),))
    monkeypatch.setattr(
        optimizer_module,
        "_optimizer_directions_at_geometry",
        lambda _model, _definition, geometry: (
            np.asarray([[0.0, 2.0, 0.0]])
            if np.array_equal(geometry, source_geometry)
            else np.asarray([[1.0, 0.0, 0.0]])
        ),
    )

    target_tangent = optimizer_hessian_from_cartesian(np.diag((2.0, 3.0, 4.0)), model)
    source_tangent = optimizer_hessian_from_cartesian(
        np.diag((2.0, 3.0, 4.0)),
        model,
        coordinates_angstrom=source_geometry,
    )

    assert target_tangent[0, 0] == pytest.approx(2.0)
    assert source_tangent[0, 0] == pytest.approx(12.0)


def test_gaussian_hessian_seed_prefers_full_precision_checkpoint(tmp_path, monkeypatch):
    import matrix_gaussian
    import matrix_link.optimizer as optimizer_module
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerCoordinateModel,
        build_optimizer_hessian_from_gaussian_job,
    )

    coordinates = np.asarray([[0.0, 0.0, 0.0], [0.8, -0.2, 0.1]])
    geometry = SimpleNamespace(atoms=("H", "H"), coordinates_angstrom=coordinates)
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=tuple(f"q{i}" for i in range(6)),
        directions_angstrom=np.eye(6) / ANGSTROM_TO_BOHR,
        metric_diagonal=np.ones(6),
    )
    full_precision_hessian = np.diag(np.linspace(-0.123456789012, 0.654321098765, 6))
    observed = {}

    monkeypatch.setattr(optimizer_module, "read_xyzin_geometry", lambda _path: geometry)

    def fake_write(path, atoms, point_coordinates, **kwargs):
        del atoms, point_coordinates
        observed["link0"] = kwargs["link0"]
        path.write_text("Gaussian seed input\n", encoding="utf-8")
        return path

    monkeypatch.chdir(tmp_path)

    def fake_run(root, **kwargs):
        assert root == (tmp_path / "seed").resolve()
        assert kwargs["input_path"] == root / "gauin.gjf"
        (root / "optimizer_hessian_seed.chk").write_bytes(b"checkpoint")
        log = root / "gauin.log"
        log.write_text("Normal termination of Gaussian\n", encoding="utf-8")
        return SimpleNamespace(success=True, message="", log_path=log)

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(matrix_gaussian, "run_gaussian_job", fake_run)
    monkeypatch.setattr(
        matrix_gaussian,
        "formchk_checkpoint",
        lambda _checkpoint, fchk, **_kwargs: fchk,
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_fchk",
        lambda _path: SimpleNamespace(
            cartesian_coordinates_bohr=coordinates / 0.529177210903,
            to_hessian_input=lambda: SimpleNamespace(cartesian_hessian=full_precision_hessian),
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "hessian_input_from_gaussian_log",
        lambda _path: (_ for _ in ()).throw(AssertionError("archive fallback used")),
    )

    updated, _log = build_optimizer_hessian_from_gaussian_job(
        tmp_path / "seed.xyzin",
        model,
        run_dir=Path("seed"),
    )

    assert observed["link0"] == ("%chk=optimizer_hessian_seed.chk",)
    np.testing.assert_allclose(updated, full_precision_hessian, atol=2.0e-15)


def test_matrix_gfn2_hessian_seed_is_resident_and_omits_b_prime_for_initial_guess(tmp_path, monkeypatch):
    import json
    import threading
    import time

    import matrix_link.optimizer as optimizer_module
    from matrix_link.optimizer import OptimizerCoordinateModel, build_optimizer_hessian_seed

    coordinates = np.asarray([[0.0, 0.0, 0.0]])
    geometry = SimpleNamespace(atoms=("H",), coordinates_angstrom=coordinates)
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q",),
        directions_angstrom=np.ones((1, 3)),
        metric_diagonal=np.ones(1),
        sonic_definition=SimpleNamespace(),
    )
    observed = {"evaluations": 0, "threads": set()}
    observed_lock = threading.Lock()

    class FakeMatrixGFN2Session:
        def __init__(self, atoms, **kwargs):
            observed["atoms"] = atoms
            observed["settings"] = kwargs

        def evaluate(self, point):
            with observed_lock:
                observed["evaluations"] += 1
                observed["threads"].add(threading.get_ident())
            time.sleep(0.01)
            flat = np.asarray(point, dtype=float).reshape(-1)
            return SimpleNamespace(
                gradient_hartree_per_bohr=(2.0 * optimizer_module.ANGSTROM_TO_BOHR * flat + 0.25)
            )

    def fake_transform(hessian, _model, **kwargs):
        observed["hessian"] = np.asarray(hessian)
        observed["gradient"] = kwargs.get("cartesian_gradient_hartree_per_bohr")
        observed["coordinates"] = np.asarray(kwargs["coordinates_angstrom"])
        return np.asarray([[3.0]])

    monkeypatch.setattr(optimizer_module, "read_xyzin_geometry", lambda _path: geometry)
    monkeypatch.setattr(
        optimizer_module,
        "create_resident_calculator",
        lambda _name, atoms, _coordinates, **kwargs: FakeMatrixGFN2Session(
            atoms, **kwargs
        ),
        raising=False,
    )
    import matrix_link.resident_calculators as resident_calculators
    monkeypatch.setattr(
        resident_calculators,
        "create_resident_calculator",
        lambda _name, atoms, _coordinates, **kwargs: FakeMatrixGFN2Session(
            atoms, **kwargs
        ),
    )
    monkeypatch.setattr(optimizer_module, "optimizer_hessian_from_cartesian", fake_transform)

    projected, artifact = build_optimizer_hessian_seed(
        tmp_path / "seed.xyzin",
        model,
        engine="matrix_gfn2",
        run_dir=tmp_path / "seed",
        method="MATRIX-GFN2",
        parallel_workers=2,
    )

    np.testing.assert_allclose(projected, [[3.0]])
    np.testing.assert_allclose(observed["hessian"], 2.0 * np.eye(3))
    assert observed["gradient"] is None
    np.testing.assert_allclose(observed["coordinates"], coordinates)
    assert observed["evaluations"] == 7
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["process_launches"] == 0
    assert payload["gradient_evaluations"] == 7
    assert payload["parallel_workers"] == 2
    assert payload["calculator_sessions"] == 7
    assert payload["point_group"] == "C1"
    assert payload["symmetry_operation_count"] == 1
    assert payload["molecular_symmetry_projection"] is False
    assert payload["initial_guess_transform"] == "linear_congruence_without_B_prime"
    assert len(observed["threads"]) == 3


@pytest.mark.parametrize(
    ("energy_tolerance", "force_tolerance", "expected_energy", "expected_wavefunction", "expected_mixer"),
    (
        (1.0e-8, 1.5e-5, 1.0e-10, 1.5e-7, 1.5e-7),
        (1.0e-6, 4.5e-4, 1.0e-8, 1.0e-6, 4.5e-6),
    ),
)
def test_link_resident_gfn2_scf_accuracy_tracks_optimization_tolerances(
    tmp_path, monkeypatch, energy_tolerance, force_tolerance,
    expected_energy, expected_wavefunction, expected_mixer,
):
    import matrix_link.optimizer as optimizer_module
    import matrix_link.resident_calculators as resident_calculators
    from matrix_link.optimizer import (
        GeometryEvaluationService, OptimizerCoordinateModel, OptimizerSettings,
    )
    from matrix_link.scan import QMScanBackend

    observed = {}
    monkeypatch.setattr(
        optimizer_module, "read_xyzin_geometry",
        lambda _path: SimpleNamespace(
            atoms=("H",), coordinates_angstrom=np.zeros((1, 3)),
        ),
    )
    monkeypatch.setattr(
        resident_calculators, "create_resident_calculator",
        lambda _name, _atoms, _coordinates, **kwargs: observed.update(kwargs),
    )
    model = OptimizerCoordinateModel(
        kind="sycart", labels=("x", "y", "z"),
        directions_angstrom=np.eye(3), metric_diagonal=np.ones(3),
    )
    GeometryEvaluationService(
        xyzin_path=tmp_path / "hydrogen.xyzin",
        run_dir=tmp_path / "run",
        coordinate_model=model,
        backend=QMScanBackend(name="matrix_gfn2"),
        settings=OptimizerSettings(
            energy_tolerance=energy_tolerance,
            max_force_tolerance=force_tolerance,
        ),
    )
    assert observed["scf_energy_tolerance_hartree"] == pytest.approx(expected_energy)
    assert observed["scf_wavefunction_tolerance_electron"] == pytest.approx(expected_wavefunction)
    assert observed["scf_mixer_tolerance"] == pytest.approx(expected_mixer)


def test_resident_gfn2_session_applies_requested_scf_accuracy() -> None:
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    session = MatrixGFN2Session(
        ("O", "H", "H"),
        scf_energy_tolerance_hartree=1.0e-10,
        scf_wavefunction_tolerance_electron=1.5e-7,
        scf_mixer_tolerance=1.5e-7,
    )
    calculator = session._calculator
    assert calculator.scf_energy_tolerance_hartree == pytest.approx(1.0e-10)
    assert calculator.scf_wavefunction_tolerance_electron == pytest.approx(1.5e-7)
    assert calculator.scf_mixer_tolerance == pytest.approx(1.5e-7)


def test_optimizer_matrix_gfn2_point_bypasses_generic_scan_artifacts(tmp_path, monkeypatch):
    import matrix_link.optimizer as optimizer_module
    from matrix_link import PointEvaluationResult, QMScanBackend, ScanPoint
    from matrix_link.optimizer import GeometryEvaluationService

    class Session:
        def evaluate(self, coordinates):
            np.testing.assert_allclose(coordinates, [[0.0, 0.0, 0.0]])
            return SimpleNamespace(
                energy_hartree=-1.25,
                gradient_hartree_per_bohr=np.asarray([0.1, 0.2, 0.3]),
                charges=np.asarray([0.0]),
                bond_orders=np.zeros((1, 1)),
            )

    monkeypatch.setattr(
        optimizer_module,
        "run_qm_scan_points",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("resident MATRIX-GFN2 entered the generic scan path")
        ),
    )
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(name="matrix_gfn2", method="MATRIX-GFN2")
    service._matrix_gfn2_session = Session()
    point = ScanPoint(0, 0.0, np.zeros((1, 3)))

    result = service._evaluate_builtin_backend(point, tag="initial")

    assert isinstance(result, PointEvaluationResult)
    assert result.energy_hartree == pytest.approx(-1.25)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, [0.1, 0.2, 0.3])
    assert result.execution["process_launches"] == 0
    assert result.execution["optimizer_transport"] == "direct_in_process_no_scan_artifacts"
    assert result.execution["initial_population_analysis"] is True
    assert not (tmp_path / "backend_points").exists()


def test_optimizer_matrix_gfn2_sf_tda_point_writes_apoc_manifold(tmp_path):
    from matrix_link import PointEvaluationResult, QMScanBackend, ScanPoint
    from matrix_link.optimizer import GeometryEvaluationService

    class Session:
        effective_processors = 1
        population_analysis = "never"
        statistics = SimpleNamespace(backend_evaluations=1, scc_retries=0)

        def evaluate_sf_tda(self, coordinates, *, target_state_id, roots):
            np.testing.assert_allclose(
                coordinates,
                ((0.0, 0.0, 0.0), (0.9, 0.0, 0.0)),
            )
            assert target_state_id == 2
            assert roots == 4
            return SimpleNamespace(
                energy_hartree=-1.8,
                gradient_hartree_per_bohr=np.arange(6, dtype=float),
                ground_energy_hartree=-2.0,
                excitation_energies_hartree=np.asarray((0.1, 0.2, 0.3, 0.4)),
                transition_density_vectors=np.eye(4),
                difference_density_vectors=-np.eye(4),
                cache_hit=False,
            )

    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(
        name="matrix_gfn2",
        method="SF-TDA-MATRIX-GFN2-R",
        multiplicity=2,
        electronic_state=2,
        excited_states=4,
        state_spin="spin-flip",
        state_tracking="apoc",
    )
    service._matrix_gfn2_session = Session()
    service.run_dir = tmp_path
    point = ScanPoint(7, 0.0, np.asarray(((0.0, 0.0, 0.0), (0.9, 0.0, 0.0))))

    result = service._evaluate_builtin_backend(point, tag="sf-test")

    assert isinstance(result, PointEvaluationResult)
    assert result.energy_hartree == pytest.approx(-1.8)
    assert result.execution["gradient_electronic_state"] == 2
    assert result.execution["state_ids"] == [1, 2, 3, 4]
    archive = Path(result.execution["state_fingerprint_file"])
    assert archive.is_file()
    with np.load(archive, allow_pickle=False) as payload:
        assert str(payload["representation"].item()) == (
            "matrix-gfn2-sf-tda-transition-density-ao.v1"
        )
        np.testing.assert_allclose(payload["vectors"], np.eye(4))


def test_cartesian_hessian_and_gradient_are_averaged_over_molecular_symmetry():
    from matrix_link.optimizer import (
        _point_group_average_cartesian_gradient,
        _point_group_average_cartesian_hessian,
    )

    identity = SimpleNamespace(rotation=np.eye(3), permutation=(1, 2))
    inversion = SimpleNamespace(rotation=-np.eye(3), permutation=(2, 1))
    operations = (identity, inversion)
    raw_hessian = np.arange(36, dtype=float).reshape(6, 6)
    raw_hessian = 0.5 * (raw_hessian + raw_hessian.T)
    raw_gradient = np.arange(6, dtype=float)

    averaged_hessian = _point_group_average_cartesian_hessian(
        raw_hessian, operations=operations, natoms=2
    )
    averaged_gradient = _point_group_average_cartesian_gradient(
        raw_gradient, operations=operations, natoms=2
    )

    cartesian_inversion = np.zeros((6, 6), dtype=float)
    cartesian_inversion[:3, 3:] = -np.eye(3)
    cartesian_inversion[3:, :3] = -np.eye(3)
    np.testing.assert_allclose(
        cartesian_inversion.T @ averaged_hessian @ cartesian_inversion,
        averaged_hessian,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        cartesian_inversion.T @ averaged_gradient,
        averaged_gradient,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(averaged_hessian, averaged_hessian.T, atol=1.0e-14)


def test_initial_qm_seed_adds_existing_exact_b_prime_correction(
    monkeypatch,
):
    from matrix_link import optimizer as optimizer_module
    from matrix_link.optimizer import (
        OptimizerCoordinateModel,
        _initial_qm_b_prime_correction,
    )

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1", "q2"),
        directions_angstrom=np.eye(2, 6),
        metric_diagonal=np.ones(2),
        sonic_definition=SimpleNamespace(fragment_mode="PSEUDO_BONDS"),
    )
    gradient = np.arange(6, dtype=float) * 1.0e-4
    observed = {}

    def exact_transform(cartesian_hessian, supplied_model, **kwargs):
        observed["cartesian_hessian"] = np.asarray(cartesian_hessian)
        observed["model"] = supplied_model
        observed.update(kwargs)
        return np.asarray([[0.4, 0.1], [0.1, -0.2]])

    monkeypatch.setattr(
        optimizer_module,
        "optimizer_hessian_from_cartesian",
        exact_transform,
    )
    correction = _initial_qm_b_prime_correction(
        model,
        np.zeros((2, 3)),
        gradient,
        workers=3,
    )

    np.testing.assert_allclose(correction, [[0.4, 0.1], [0.1, -0.2]])
    np.testing.assert_allclose(observed["cartesian_hessian"], np.zeros((6, 6)))
    np.testing.assert_allclose(observed["cartesian_gradient_hartree_per_bohr"], gradient)
    assert observed["model"] is model
    assert observed["b_prime_parallel_workers"] == 3


def test_initial_qm_b_prime_lifts_an_energy_only_sonic_gradient(monkeypatch):
    from matrix_link import optimizer as optimizer_module
    from matrix_link.optimizer import (
        OptimizerCoordinateModel,
        _initial_qm_b_prime_correction,
    )

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1",),
        directions_angstrom=np.eye(1, 3),
        metric_diagonal=np.ones(1),
        sonic_definition=SimpleNamespace(fragment_mode="SPECIAL_COORDINATES"),
    )
    observed = {}
    monkeypatch.setattr(
        optimizer_module,
        "_optimizer_directions_at_geometry",
        lambda *_args, **_kwargs: np.asarray([[2.0, 0.0, 0.0]]),
    )

    def exact_transform(_cartesian_hessian, _model, **kwargs):
        observed.update(kwargs)
        return np.asarray([[0.25]])

    monkeypatch.setattr(
        optimizer_module,
        "optimizer_hessian_from_cartesian",
        exact_transform,
    )

    correction = _initial_qm_b_prime_correction(
        model,
        np.zeros((1, 3)),
        None,
        optimizer_gradient=np.asarray([0.4]),
    )

    np.testing.assert_allclose(correction, [[0.25]])
    np.testing.assert_allclose(
        observed["cartesian_gradient_hartree_per_bohr"],
        [0.2, 0.0, 0.0],
    )


def test_qm_b_prime_builds_only_the_active_sonic_rows(monkeypatch):
    import matrix_zaff
    from matrix_link.optimizer import (
        OptimizerCoordinateModel,
        optimizer_hessian_from_cartesian,
    )

    definition = SimpleNamespace(
        gics=(
            SimpleNamespace(identifier="G1", name="q1"),
            SimpleNamespace(identifier="G2", name="q2"),
            SimpleNamespace(identifier="G3", name="q3"),
        )
    )
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q2",),
        directions_angstrom=np.asarray([[1.0, 0.0, 0.0]]),
        metric_diagonal=np.ones(1),
        sonic_definition=definition,
    )
    observed = {}

    def sparse_transform(*_args, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(hessian_internal=np.asarray([[0.75]]))

    monkeypatch.setattr(
        matrix_zaff,
        "curvilinear_internal_hessian_from_cartesian",
        sparse_transform,
    )
    transformed = optimizer_hessian_from_cartesian(
        np.eye(3),
        model,
        cartesian_gradient_hartree_per_bohr=np.zeros(3),
        b_prime_parallel_workers=4,
    )

    np.testing.assert_allclose(transformed, [[0.75]])
    assert observed["coordinate_indices"] == (1,)
    assert observed["parallel_workers"] == 4


def test_canonical_model_hessian_uses_oracle_atlas_source(tmp_path):
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_xyzin_geometry,
        write_validation_section,
    )
    from matrix_fragments import write_fragment_build_section
    from matrix_link.optimizer import (
        OptimizerSettings,
        _initial_optimizer_hessian_selection,
        _sonic_family_diagonal_seed,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water-dimer.xyz"
    xyz.write_text(
        "6\nwater dimer source-coordinate contract\n"
        "O -1.29843366 -0.02829720  0.09484283\n"
        "H -1.89045639 -0.47633517 -0.50930087\n"
        "H -1.36840894  0.89645453 -0.14216302\n"
        "O  1.44453123 -0.10433901  0.00057088\n"
        "H  0.49141671 -0.19269170 -0.00003229\n"
        "H  1.59866811  0.83366202 -0.11181348\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water-dimer.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
    )
    model = coordinate_model_from_xyzin(
        xyzin, kind="sonic", allow_legacy_out_of_plane=True
    )
    geometry = read_xyzin_geometry(xyzin)

    hessian, source = _initial_optimizer_hessian_selection(
        model,
        OptimizerSettings(),
        initial_hessian=None,
        atoms=geometry.atoms,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom),
        xyzin_path=xyzin,
    )
    eigenvalues = np.linalg.eigvalsh(hessian)
    _diagonal, audit = _sonic_family_diagonal_seed(
        model,
        xyzin_path=xyzin,
        atoms=geometry.atoms,
    )

    assert definition.rank == 12
    assert source == "sonic-hessian-sh-xtb-anc-congruence"
    assert np.all(np.isfinite(hessian))
    assert np.all(eigenvalues > 0.0)
    from matrix_smith.sonic_hessian import build_sonic_hessian

    expected = build_sonic_hessian(xyzin).dense(model.directions_angstrom.T)
    np.testing.assert_allclose(hessian, expected, atol=1.0e-8)
    assert np.linalg.norm(hessian - np.diag(np.diag(hessian))) > 1.0e-6
    assert audit["name"] == "SH"
    assert audit["chemical_typing"]["status"] == "COMPLETE_FROZEN_ORACLE_INPUT"
    assert all(record["atoms"] for record in audit["chemical_typing"]["local_parameters"])


def test_sycart_reuses_the_frozen_smith_definition_for_its_seed(tmp_path, monkeypatch):
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_xyzin_geometry,
        write_validation_section,
    )
    from matrix_link.optimizer import (
        OptimizerSettings,
        _initial_optimizer_hessian_selection,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater SYCART Hessian contract\n"
        "O  0.00000000  0.00000000  0.11730000\n"
        "H  0.00000000  0.75720000 -0.46920000\n"
        "H  0.00000000 -0.75720000 -0.46920000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    model = coordinate_model_from_xyzin(xyzin, kind="sycart", task_regime="MINIMUM")
    geometry = read_xyzin_geometry(xyzin)

    def forbidden_reconstruction(*args, **kwargs):
        raise AssertionError("the frozen SMITH definition must be reused")

    monkeypatch.setattr(
        "matrix_smith.construct_gic_definition_from_xyzin",
        forbidden_reconstruction,
    )

    hessian, source = _initial_optimizer_hessian_selection(
        model,
        OptimizerSettings(initial_hessian_model="lindh_swart_special"),
        initial_hessian=None,
        atoms=geometry.atoms,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom),
        xyzin_path=xyzin,
    )

    assert source == "sonic-hessian-sh-oracle-primitives-normalized-congruence"
    assert hessian.shape == (len(model.labels), len(model.labels))
    assert np.linalg.eigvalsh(hessian).min() > 0.0


def test_linear_sycart_hessian_uses_the_frozen_physical_point_group(tmp_path):
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_xyzin_geometry,
        write_validation_section,
    )
    from matrix_link.optimizer import (
        OptimizerSettings,
        _initial_optimizer_hessian_selection,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "acetylene.xyz"
    xyz.write_text(
        "4\nlinear SYCART Hessian contract\n"
        "H  0.00000000  0.00000000 -1.66300000\n"
        "C  0.00000000  0.00000000 -0.60300000\n"
        "C  0.00000000  0.00000000  0.60300000\n"
        "H  0.00000000  0.00000000  1.66300000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "acetylene.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sycart",
        task_regime="MINIMUM",
    )
    geometry = read_xyzin_geometry(xyzin)

    hessian, source = _initial_optimizer_hessian_selection(
        model,
        OptimizerSettings(initial_hessian_model="lindh_swart_special"),
        initial_hessian=None,
        atoms=geometry.atoms,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom),
        xyzin_path=xyzin,
    )

    assert source == "sonic-hessian-sh-oracle-primitives-normalized-congruence"
    assert hessian.shape == (len(model.labels), len(model.labels))
    assert np.linalg.eigvalsh(hessian).min() > 0.0


def test_lindh_swart_eta3_is_built_directly_in_sonic_coordinates(tmp_path, monkeypatch):
    import matrix_chem
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_xyzin_geometry,
        write_validation_section,
    )
    from matrix_fragments import (
        HapticInteractionRequest,
        write_interaction_center_section,
    )
    from matrix_link.optimizer import (
        _lindh_swart_special_hessian,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    source = tmp_path / "eta3.xyz"
    source.write_text(
        "7\neta3 allyl\n"
        "Ni 0.0 -1.50 0.0\n"
        "C -1.20 0.0 0.0\nC 0.0 0.70 0.0\nC 1.20 0.0 0.0\n"
        "H -2.10 0.60 0.0\nH 0.0 1.78 0.0\nH 2.10 0.60 0.0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "eta3.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_interaction_center_section(
        xyzin,
        haptic_interactions=(
            HapticInteractionRequest(
                metal_atom=1,
                donor_atoms=(2, 3, 4),
                effective_order=0.35,
                source="TEST_ETA3",
            ),
        ),
    )
    write_gicforge_build_sections(xyzin, symmetrize=True)
    geometry = read_xyzin_geometry(xyzin)
    model = coordinate_model_from_xyzin(
        xyzin, kind="sonic", allow_legacy_out_of_plane=True
    )

    def forbidden_cartesian_hessian(*args, **kwargs):
        raise AssertionError("SONIC initialization must remain in primitive coordinates")

    monkeypatch.setattr(
        matrix_chem,
        "lindh_1995_cartesian_hessian",
        forbidden_cartesian_hessian,
    )
    hessian = _lindh_swart_special_hessian(
        model,
        geometry.atoms,
        np.asarray(geometry.coordinates_angstrom),
        xyzin_path=xyzin,
    )

    # Frozen SOOP rows have no legacy U/H Swart curvature.  Returning no
    # internal seed deliberately routes this fragment through the Cartesian
    # initializer instead of inventing an out-of-plane force constant.
    assert hessian is None


def test_minimum_auto_update_is_full_bfgs_and_preserves_the_secant():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    hessian = np.asarray([[1.4, 0.2], [0.2, 0.8]])
    step = np.asarray([0.17, -0.11])
    gradient_change = np.asarray([0.31, -0.04])
    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        OptimizerSettings(hessian_update="auto"),
    )

    assert status == "auto_bfgs"
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-13)


def test_interfragment_minimum_bfgs_self_scales_unobserved_curvature():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    hessian = np.eye(2)
    step = np.asarray([1.0, 0.0])
    gradient_change = np.asarray([0.5, 0.0])
    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        OptimizerSettings(hessian_update="auto", bfgs_damping=False),
        self_scale_minimum=True,
    )

    assert status == "auto_bfgs_self_scaled=0.5"
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)
    assert updated[1, 1] == pytest.approx(0.5)


def test_inter_intra_schedule_classifies_all_pseudobond_pose_families():
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerCoordinateModel

    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("Str", "PBD", "PBA", "PBT", "Bend"),
        directions_angstrom=np.eye(5),
        metric_diagonal=np.ones(5),
    )
    service._sonic_active_families = (
        "STRETCH",
        "PSEUDO_BOND_DISTANCE",
        "PSEUDO_BOND_BEND",
        "PSEUDO_BOND_TORSION",
        "BEND",
    )

    phases = service.coordinate_phase_masks("inter-intra-micro")

    assert tuple(name for name, _mask in phases) == ("inter", "intra", "joint")
    assert np.array_equal(phases[0][1], [False, True, True, True, False])
    assert np.array_equal(phases[1][1], [True, False, False, False, True])
    assert np.all(phases[2][1])


def test_exact_final_minimum_hessian_is_required_in_cartesian_space(tmp_path):
    from types import SimpleNamespace

    from matrix_link import OptimizerCoordinateModel
    from matrix_link.optimizer import _validate_final_minimum, optimizer_hessian_from_cartesian

    coordinates = np.zeros((1, 3), dtype=float)
    exact = SimpleNamespace(
        result=SimpleNamespace(hessian_hartree_per_bohr2=np.eye(3)),
        gradient_hartree_per_bohr=np.zeros(3),
        coordinates_angstrom=coordinates,
    )

    class Service:
        atoms = ("H",)

        def evaluate(self, *args, **kwargs):
            return exact

    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X1", "X2", "X3"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    hessian, is_exact, path, frequencies, validation = _validate_final_minimum(
        Service(),
        SimpleNamespace(coordinates_angstrom=coordinates),
        np.zeros(3),
        model,
        2.0 * np.eye(3),
        tmp_path,
    )

    np.testing.assert_allclose(
        hessian,
        optimizer_hessian_from_cartesian(np.eye(3), model),
    )
    assert is_exact is True
    assert path == tmp_path / "final_cartesian_hessian.json"
    assert len(frequencies) == 3
    assert all(value > 0.0 for value in frequencies)
    assert validation == {
        "exact_hessian": True,
        "zero_imaginary_frequencies": True,
    }


def test_final_minimum_hessian_uses_gradient_fd_when_native_hessian_is_missing(tmp_path, monkeypatch):
    import matrix_link.resident_calculators as resident_calculators

    from matrix_link import OptimizerCoordinateModel, PointEvaluationResult, QMScanBackend
    from matrix_link.optimizer import (
        OptimizerEvaluation,
        _validate_final_minimum,
        optimizer_hessian_from_cartesian,
    )

    coordinates = np.zeros((1, 3), dtype=float)
    force_constants = np.diag([1.0, 2.0, 3.0])
    calls = []

    class FakeMatrixGFN2Session:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def restart_from(self, other):
            assert isinstance(other, FakeMatrixGFN2Session)

        def evaluate(self, point):
            point_bohr = np.asarray(point, dtype=float).reshape(-1) * 1.8897261254578281
            calls.append(np.asarray(point, dtype=float).copy())
            return SimpleNamespace(
                energy_hartree=0.5 * float(point_bohr @ force_constants @ point_bohr),
                gradient_hartree_per_bohr=force_constants @ point_bohr,
            )

    monkeypatch.setattr(
        resident_calculators,
        "create_resident_calculator",
        lambda *_args, **_kwargs: FakeMatrixGFN2Session(),
    )

    class Service:
        atoms = ("H",)
        backend = QMScanBackend(name="matrix_gfn2")
        hessian_evaluations = 0
        qm_evaluations = 0
        final_hessian_energy_evaluations = 0
        gradient_evaluations = 0
        fd_displacements = 0
        settings = SimpleNamespace(include_cv_exponential_field=False)
        _assigned_cartesian_symmetry = None

        def evaluate(self, *args, **kwargs):
            assert kwargs["requested_properties"] == ("energy", "gradient", "hessian")
            return SimpleNamespace(result=SimpleNamespace(hessian_hartree_per_bohr2=None))

    current = OptimizerEvaluation(
        q=np.zeros(3),
        coordinates_angstrom=coordinates,
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=0.0,
            gradient_hartree_per_bohr=np.zeros(3),
        ),
    )
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X1", "X2", "X3"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )

    service = Service()
    hessian, is_exact, path, frequencies, validation = _validate_final_minimum(
        service,
        current,
        np.zeros(3),
        model,
        4.0 * np.eye(3),
        tmp_path,
    )

    np.testing.assert_allclose(
        hessian,
        optimizer_hessian_from_cartesian(force_constants, model),
        atol=1.0e-10,
    )
    assert len(calls) == 7
    assert service.qm_evaluations == 7
    assert service.final_hessian_energy_evaluations == 7
    assert service.gradient_evaluations == 7
    assert service.fd_displacements == 6
    assert service.hessian_evaluations == 1
    assert is_exact is True
    assert path == tmp_path / "final_cartesian_hessian.json"
    assert len(frequencies) == 3
    assert all(value > 0.0 for value in frequencies)
    assert validation == {
        "exact_hessian": True,
        "zero_imaginary_frequencies": True,
    }


def test_minimum_update_is_not_overwritten_by_step_model_conditioning():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    step = np.asarray([1.0, 0.0])
    gradient_change = np.asarray([0.01, 0.0])
    updated, status = _update_hessian(
        np.eye(2),
        step,
        gradient_change,
        OptimizerSettings(
            hessian_update="bfgs",
            bfgs_damping=False,
            min_hessian_eigenvalue=0.1,
        ),
    )

    assert status == "bfgs"
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)
    assert np.linalg.eigvalsh(updated).min() == pytest.approx(0.01)


def test_minimum_bfgs_uses_positive_full_metric_base_for_globally_indefinite_seed():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    # The accepted step has positive directional curvature although the
    # orthogonal mode is negative. Checking only s.T H s therefore misses the
    # condition required for the BFGS positive-definiteness guarantee.
    hessian = np.diag([2.0, -1.0])
    step = np.asarray([1.0, 0.0])
    gradient_change = np.asarray([3.0, 0.0])
    assert float(step @ hessian @ step) > 0.0

    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        OptimizerSettings(bfgs_damping=False),
        metric=np.eye(2),
    )

    assert status == "auto_bfgs_from_positive_step_model"
    assert np.linalg.eigvalsh(updated).min() > 0.0
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_minimum_bfgs_keeps_positive_base_below_rfo_step_floor():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    positive_below_step_floor = 9.998e-5
    hessian = np.diag([2.0, positive_below_step_floor])
    step = np.asarray([1.0, 0.0])
    gradient_change = np.asarray([3.0, 0.0])
    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        OptimizerSettings(
            bfgs_damping=False,
            min_hessian_eigenvalue=1.0e-4,
        ),
        metric=np.eye(2),
    )

    assert status == "auto_bfgs"
    assert np.linalg.eigvalsh(updated).min() == pytest.approx(positive_below_step_floor)
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_transition_state_bofill_is_the_canonical_msp_update():
    from matrix_link.optimizer import _bofill_update

    hessian = np.asarray([[1.2, 0.1], [0.1, -0.4]])
    step = np.asarray([0.23, -0.17])
    gradient_change = np.asarray([0.08, 0.19])
    residual = gradient_change - hessian @ step
    step2 = float(step @ step)
    residual_step = float(residual @ step)
    ms = np.outer(residual, residual) / residual_step
    psb = (np.outer(residual, step) + np.outer(step, residual)) / step2 - residual_step * np.outer(
        step, step
    ) / (step2 * step2)
    cosine2 = residual_step**2 / (float(residual @ residual) * step2)
    expected = hessian + cosine2 * ms + (1.0 - cosine2) * psb

    updated, status = _bofill_update(
        hessian,
        step,
        gradient_change,
        damp=False,
    )

    assert status.startswith("bofill_msp_phi=")
    np.testing.assert_allclose(updated, expected, atol=1.0e-14)
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_bfgs_bofill_blend_is_secant_exact_and_reports_weight():
    from matrix_link.optimizer_hessian_updates import bfgs_bofill_update

    hessian = np.asarray([[1.2, 0.1], [0.1, 0.8]])
    step = np.asarray([0.23, -0.17])
    gradient_change = np.asarray([0.31, 0.04])

    updated, status = bfgs_bofill_update(hessian, step, gradient_change)

    assert status.startswith("bfgs_bofill_bfgs_weight=")
    weight = float(status.rsplit("=", 1)[1])
    assert 0.0 <= weight <= 1.0
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_bfgs_bofill_blend_activates_only_below_powell_curvature_boundary():
    from matrix_link.optimizer_hessian_updates import bfgs_bofill_update

    hessian = np.eye(2)
    step = np.asarray([1.0, 0.0])
    strong_y = np.asarray([0.3, 0.4])
    weak_y = np.asarray([0.1, 0.4])

    _strong, strong_status = bfgs_bofill_update(hessian, step, strong_y)
    weak, weak_status = bfgs_bofill_update(hessian, step, weak_y)

    assert strong_status.endswith("=1.000000")
    assert weak_status.endswith("=0.500000")
    np.testing.assert_allclose(weak @ step, weak_y, atol=1.0e-14)


def test_sella_ts_bfgs_update_is_secant_exact():
    from matrix_link.optimizer_hessian_updates import sella_ts_bfgs_update

    hessian = np.diag([0.4, 0.9, 1.3])
    step = np.array([0.2, -0.1, 0.3])
    gradient_change = np.array([0.11, -0.04, 0.28])

    updated, status = sella_ts_bfgs_update(hessian, step, gradient_change)

    assert status == "sella_ts_bfgs"
    np.testing.assert_allclose(updated, updated.T, atol=1.0e-14)
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_transition_state_bofill_common_weight_is_evaluated_in_gdv_units():
    from matrix_link.optimizer import OptimizerSettings, _bofill_update, _update_hessian

    hessian = np.asarray([[1.2, 0.1], [0.1, -0.4]])
    step = np.asarray([0.23, -0.17])
    gradient_change = np.asarray([0.08, 0.19])
    scales = np.asarray([1.8897261254578281, 1.0])
    inverse = 1.0 / scales
    gdv_hessian = inverse[:, None] * hessian * inverse[None, :]
    expected_gdv, _status = _bofill_update(
        gdv_hessian,
        scales * step,
        inverse * gradient_change,
    )
    expected = scales[:, None] * expected_gdv * scales[None, :]

    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        OptimizerSettings(stationary_point="transition_state"),
        coordinate_unit_scales=scales,
    )
    native_updated, _native_status = _bofill_update(hessian, step, gradient_change)

    assert status.startswith("auto_bofill_msp_phi=")
    assert status.endswith("_gdv_bohr_radian_units")
    np.testing.assert_allclose(updated, expected, atol=1.0e-14)
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)
    assert not np.allclose(updated, native_updated, atol=1.0e-12)


def test_transition_state_d2corx_replays_all_admissible_history_oldest_first():
    from matrix_link.optimizer import (
        OptimizerSettings,
        _bofill_update,
        _gdv_d2corx_history_update,
    )

    hessian = np.asarray([[-0.7, 0.08], [0.08, 0.45]])
    scales = np.asarray([2.0, 0.5])
    current_q = np.asarray([0.11, -0.08])
    current_gradient = np.asarray([0.07, -0.03])
    history = [
        (np.asarray([-0.05, 0.03]), np.asarray([-0.02, 0.01])),
        (np.asarray([0.04, -0.02]), np.asarray([0.01, -0.01])),
    ]
    inverse = 1.0 / scales
    expected = inverse[:, None] * hessian * inverse[None, :]
    for history_q, history_gradient in history:
        expected, _status = _bofill_update(
            expected,
            scales * (current_q - history_q),
            inverse * (current_gradient - history_gradient),
        )
    expected = scales[:, None] * expected * scales[None, :]

    updated, status = _gdv_d2corx_history_update(
        hessian,
        current_q=current_q,
        current_gradient=current_gradient,
        history=history,
        settings=OptimizerSettings(stationary_point="transition_state"),
        coordinate_unit_scales=scales,
    )

    assert "d2corx_points=3" in status
    np.testing.assert_allclose(updated, expected, atol=1.0e-14)


def test_transition_state_d2corx_rmax_exempts_only_immediate_previous_point():
    from matrix_link.optimizer import (
        OptimizerSettings,
        _bofill_update,
        _gdv_d2corx_history_update,
    )

    hessian = np.asarray([[-0.4, 0.03], [0.03, 0.6]])
    current_q = np.zeros(2)
    current_gradient = np.asarray([0.05, -0.02])
    distant_oldest = (np.asarray([-0.9, 0.0]), np.asarray([-0.08, 0.01]))
    distant_previous = (np.asarray([-0.8, 0.0]), np.asarray([-0.03, 0.04]))
    expected, _status = _bofill_update(
        hessian,
        current_q - distant_previous[0],
        current_gradient - distant_previous[1],
    )

    updated, status = _gdv_d2corx_history_update(
        hessian,
        current_q=current_q,
        current_gradient=current_gradient,
        history=[distant_oldest, distant_previous],
        settings=OptimizerSettings(stationary_point="transition_state"),
        coordinate_unit_scales=np.ones(2),
    )

    assert "d2corx_points=2" in status
    np.testing.assert_allclose(updated, expected, atol=1.0e-14)


def test_transition_state_bofill_skips_subresolution_cartesian_secant():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    hessian = np.asarray([[1.2, 0.1], [0.1, -0.4]])
    settings = OptimizerSettings(stationary_point="transition_state")
    updated, status = _update_hessian(
        hessian,
        np.asarray([9.0e-6, -4.0e-6]),
        np.asarray([0.08, -0.03]),
        settings,
        cartesian_step_bohr=np.asarray([3.0e-6, -2.0e-6, 1.0e-6]),
    )

    assert status == "auto_bofill_skipped_subresolution_cartesian_step"
    np.testing.assert_allclose(updated, hessian, atol=0.0)


def test_transition_state_bofill_keeps_informative_cartesian_secant():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    hessian = np.asarray([[1.2, 0.1], [0.1, -0.4]])
    step = np.asarray([0.23, -0.17])
    gradient_change = np.asarray([0.08, 0.19])
    settings = OptimizerSettings(stationary_point="transition_state")
    cartesian_step = np.zeros(12)
    cartesian_step[0] = 2.0 * settings.max_displacement_tolerance
    updated, status = _update_hessian(
        hessian,
        step,
        gradient_change,
        settings,
        cartesian_step_bohr=cartesian_step,
    )

    assert status.startswith("auto_bofill_msp_phi=")
    np.testing.assert_allclose(updated @ step, gradient_change, atol=1.0e-14)


def test_transition_state_bofill_keeps_finite_curvature_independent_of_step_floor():
    from matrix_link.optimizer import (
        OptimizerSettings,
        _hessian_is_usable,
        _update_hessian,
    )

    settings = OptimizerSettings(stationary_point="transition_state")
    previous = np.asarray([[-1.0]])
    updated, status = _update_hessian(
        previous,
        np.asarray([1.0e-4]),
        np.asarray([2.0]),
        settings,
    )

    assert status.startswith("auto_bofill_msp_phi=")
    np.testing.assert_allclose(updated @ np.asarray([1.0e-4]), np.asarray([2.0]))
    assert _hessian_is_usable(np.diag([-1.0, 10_001.0]), settings) is True
    assert _hessian_is_usable(np.diag([1.0, 2.0]), settings) is True
    assert _hessian_is_usable(np.diag([-2.0, -1.0]), settings) is True


@pytest.mark.parametrize("hessian", [np.diag((1.0, 2.0)), np.diag((-2.0, -1.0))])
def test_transition_state_raw_index_is_diagnostic_not_convergence_gate(hessian):
    from matrix_link.optimizer import (
        OptimizerSettings,
        _transition_state_index_convergence_state,
    )

    settings = OptimizerSettings(stationary_point="transition_state")
    assert _transition_state_index_convergence_state(
        hessian, settings, refresh_attempted=False
    ) == (
        True,
        False,
        None,
    )


@pytest.mark.parametrize("approximate", [np.diag((1.0, 2.0, 3.0)), np.diag((-1.0, -2.0, 3.0))])
def test_transition_index_subspace_refresh_uses_only_targeted_analytic_probes(approximate):
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerCoordinateModel,
        OptimizerEvaluation,
        OptimizerSettings,
        _optimizer_hessian_index,
        _refresh_transition_index_subspace_from_analytic_gradients,
    )
    from matrix_link.scan import PointEvaluationResult

    exact = np.diag((-0.5, 0.8, 3.0))
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("x", "y", "z"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )

    class QuadraticService:
        coordinate_model = model
        calls = 0

        @staticmethod
        def optimizer_metric(_coordinates):
            return np.eye(3)

        @staticmethod
        def coordinate_directions(_coordinates):
            return np.eye(3)

        @staticmethod
        def evaluate(q, **_kwargs):
            QuadraticService.calls += 1
            vector = np.asarray(q, dtype=float)
            return OptimizerEvaluation(
                q=vector,
                coordinates_angstrom=vector.reshape((1, 3)),
                result=PointEvaluationResult(
                    point_index=0,
                    displacement=0.0,
                    energy_hartree=0.5 * float(vector @ exact @ vector),
                    gradient_hartree_per_bohr=(exact @ vector) / ANGSTROM_TO_BOHR,
                ),
            )

    current = QuadraticService.evaluate(np.zeros(3))
    QuadraticService.calls = 0
    settings = OptimizerSettings(stationary_point="transition_state")
    refreshed, status = _refresh_transition_index_subspace_from_analytic_gradients(
        QuadraticService(),
        current,
        np.zeros(3),
        approximate,
        settings,
        None,
    )

    assert _optimizer_hessian_index(refreshed, settings) == 1
    assert status.startswith("transition_index_subspace_refresh_")
    expected_probes = 2 if np.all(np.diag(approximate) > 0.0) else 4
    # One plus/minus pair for the tracked mode, plus every additional
    # negative mode in the approximate Hessian.
    assert QuadraticService.calls == expected_probes


def test_transition_state_bofill_preserves_ordinary_finite_secant():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    settings = OptimizerSettings(stationary_point="transition_state")
    step = np.asarray([0.1])
    gradient_change = np.asarray([999.0])
    updated, status = _update_hessian(
        np.asarray([[-1.0]]),
        step,
        gradient_change,
        settings,
    )

    assert status.startswith("auto_bofill_msp_phi=")


def test_primitive_guess_uses_the_physical_cartesian_tangent(monkeypatch):
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerCoordinateModel,
        _primitive_from_active_matrix,
    )

    sonic_from_primitive = np.asarray(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    primitive_b = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 2.0],
        ]
    )
    cartesian_from_active = np.linalg.inv(sonic_from_primitive @ primitive_b)
    physical_map = primitive_b @ cartesian_from_active
    coefficient_pseudoinverse = np.linalg.pinv(sonic_from_primitive)
    assert not np.allclose(physical_map, coefficient_pseudoinverse)

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1", "q2"),
        directions_angstrom=cartesian_from_active.T,
        metric_diagonal=np.ones(2),
    )
    monkeypatch.setattr(
        "matrix_smith.build_primitive_b_matrix",
        lambda *_args, **_kwargs: SimpleNamespace(rows=primitive_b),
    )
    monkeypatch.setattr(
        "matrix_link.optimizer._optimizer_directions_at_geometry",
        lambda *_args, **_kwargs: cartesian_from_active.T * ANGSTROM_TO_BOHR,
    )

    transformed = _primitive_from_active_matrix(
        model,
        sonic_from_primitive,
        definition=object(),
        coordinates_angstrom=np.zeros((1, 3)),
    )

    np.testing.assert_allclose(transformed, physical_map, atol=1.0e-14)


def test_exploration_gradient_projection_uses_instantaneous_group_at_each_point():
    from matrix_chem import MolecularGeometry, analyze_molecular_symmetry
    from matrix_link import OptimizerSettings, PESExplorationPolicy, PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService

    atoms = ("O", "H", "H")
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.58, 0.0), (-0.75, 0.58, 0.0)))
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=coordinates),
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-8,
        max_rotation_order=6,
    )
    service = object.__new__(GeometryEvaluationService)
    service.atoms = atoms
    service.settings = OptimizerSettings()
    service.reference_coordinates = coordinates
    service._assigned_cartesian_symmetry = symmetry
    service._freeze_parent_cartesian_symmetry = True
    service._frozen_cartesian_symmetry_projector = None
    service.pes_exploration_policy = PESExplorationPolicy(
        pointwise_cartesian_symmetrization=False,
    )
    service._symmetry_thresholds = SimpleNamespace(
        distance_angstrom=1.0e-8,
        inertia_relative=1.0e-8,
        max_rotation_order=6,
    )
    broken = coordinates.copy()
    broken[1, 2] = 0.05
    result = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=np.arange(9.0).reshape((3, 3)),
    )

    projected = service._symmetrize_point_gradient(result, broken)

    assert projected.execution["gradient_symmetry_point_group"] == "Cs"
    assert projected.execution["gradient_symmetry_operation_count"] == 2
    assert projected.execution["gradient_symmetry_contract"] == ("instantaneous_exploration_group")


def test_gradient_projection_preserves_frozen_parent_group_on_parent_manifold():
    from matrix_chem import MolecularGeometry, analyze_molecular_symmetry
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService

    atoms = ("O", "H", "H")
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.58, 0.0), (-0.75, 0.58, 0.0)))
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=coordinates),
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-8,
        max_rotation_order=6,
    )
    service = object.__new__(GeometryEvaluationService)
    service.atoms = atoms
    service.settings = OptimizerSettings()
    service._assigned_cartesian_symmetry = symmetry
    service._freeze_parent_cartesian_symmetry = True
    service._frozen_cartesian_symmetry_projector = None
    service.pes_exploration_policy = None
    result = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=np.arange(9.0).reshape((3, 3)),
    )

    projected = service._symmetrize_point_gradient(result, coordinates)
    broken = coordinates.copy()
    broken[1, 2] = 0.05
    restored_coordinates = service._project_geometry_constraints(broken)
    restored_symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=restored_coordinates),
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-8,
        max_rotation_order=6,
    )

    assert projected.execution["gradient_symmetry_point_group"] == "C2v"
    assert projected.execution["gradient_symmetry_operation_count"] == 4
    assert projected.execution["gradient_symmetry_contract"] == "frozen_initial_group"
    assert restored_symmetry.point_group == "C2v"


def test_symmetry_lowered_all_irrep_branch_releases_gradient_projection():
    from matrix_link import OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.settings = OptimizerSettings(symmetry_lowered_branch_all_irreps=True)
    gradient = np.arange(9.0).reshape((3, 3))
    result = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=gradient,
    )

    released = service._symmetrize_point_gradient(result, np.zeros((3, 3)))

    np.testing.assert_allclose(released.gradient_hartree_per_bohr, gradient)
    assert released.execution["gradient_symmetry_contract"] == (
        "released_for_symmetry_lowered_all_irrep_branch"
    )


def test_electronic_branch_gradient_removes_rigid_motion_but_keeps_internal_mode():
    from matrix_link import OptimizerSettings, PointEvaluationResult, QMScanBackend
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.settings = OptimizerSettings(symmetry_lowered_branch_all_irreps=True)
    service.coordinate_model = SimpleNamespace(kind="sycart")
    service.backend = QMScanBackend(name="gdv")
    xyz = np.array(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    # A bond force is orthogonal to both rigid motion spaces.
    internal = np.zeros_like(xyz)
    internal[0, 2], internal[3, 2] = -1.0, 1.0
    gradient = internal + np.array([0.7, 0.9, 0.5]) + np.cross([0.2, -0.3, 0.7], xyz)
    result = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=gradient,
    )

    purified = service._symmetrize_point_gradient(result, xyz)

    np.testing.assert_allclose(purified.gradient_hartree_per_bohr, internal, atol=1e-12)
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr, gradient)
    assert purified.execution["gradient_removed_rigid_component_max_hartree_per_bohr"] > 0.0
    assert purified.execution["gradient_symmetry_contract"] == (
        "released_for_symmetry_lowered_all_irrep_branch"
    )


def test_optimizer_trace_reports_frozen_group_gradient_projection():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _symmetry_status

    definition = SimpleNamespace(
        symmetrize=True,
        point_group="Cs",
        gics=(SimpleNamespace(identifier="GIC001", name="ApStr001", irrep="A'"),),
    )
    model = SimpleNamespace(
        kind="sonic",
        sonic_definition=definition,
        sonic_labels=("ApStr001",),
        labels=("ApStr001",),
    )

    assert _symmetry_status(OptimizerSettings(), model) == (
        "frozen_initial_group_gradient_projection"
    )


def test_sonic_coordinate_rows_are_rank_reduced_deterministically():
    from matrix_link.optimizer import _independent_coordinate_rows

    directions = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    selected, dropped = _independent_coordinate_rows(directions, ("bond", "angle", "dependent"))

    assert selected == (0, 2)
    assert dropped == ("angle",)


def test_link_periodic_embedding_decodes_with_reference_and_preserves_branch():
    from matrix_link import decode_periodic_embedding
    from matrix_smith import PeriodicEmbeddingContract, periodic_embed

    contract = PeriodicEmbeddingContract(identifier="phi", period=2.0 * np.pi)
    reference = np.asarray([2.0 * np.pi - 0.03])
    embedded = periodic_embed(-0.03, contract)
    result = decode_periodic_embedding(
        embedded,
        (contract,),
        reference=reference,
    )

    assert result.unwrapped
    assert result.scalar_values == pytest.approx(reference)


def test_link_periodic_embedding_requires_explicit_contract_count():
    from matrix_link import decode_periodic_embedding

    with pytest.raises(ValueError, match="at least one"):
        decode_periodic_embedding(np.asarray([1.0, 0.0]), ())


def test_link_global_pes_entrypoint_uses_canonical_periodic_request(monkeypatch):
    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_smith import PeriodicEmbeddingContract

    captured = {}

    def fake_realize(self, values, request, **kwargs):
        captured["request"] = request
        captured["values"] = np.asarray(values)
        captured["contracts"] = kwargs["periodic_contracts"]
        return np.zeros((1, 3))

    monkeypatch.setattr(GeometryEvaluationService, "coordinates_from_representation", fake_realize)
    service = object.__new__(GeometryEvaluationService)
    contract = PeriodicEmbeddingContract(identifier="phi", period=2.0 * np.pi)
    result = service.coordinates_from_global_pes_embedding(
        np.asarray([1.0, 0.0]), periodic_contracts=(contract,)
    )

    assert result.shape == (1, 3)
    assert captured["request"].purpose == "GLOBAL_PES"
    assert captured["request"].mode == "PERIODIC_EMBEDDING"
    assert captured["request"].continuous


def test_link_trust_region_controller_rejects_nonpositive_model_reduction():
    from matrix_link.optimizer_controller import ControllerSettings, TrustRegionController

    controller = TrustRegionController(ControllerSettings())
    decision = controller.assess(-1.0, 0.5)
    assert not decision.accepted
    assert decision.reason == "nonpositive_prediction"


def _nonlinear_trust_service(coordinate_count=1):
    base = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [0.2, 0.9, 0.1],
            [-0.3, 0.1, 1.0],
        ],
        dtype=float,
    )

    class Service:
        def coordinates_from_q(self, q):
            values = np.asarray(q, dtype=float).reshape(-1)
            coordinates = base.copy()
            first = values[0] + 8.0 * values[0] ** 3
            coordinates[2, 0] += first
            coordinates[2, 2] += 0.35 * first
            if values.size > 1:
                second = values[1] + 5.0 * values[1] ** 3
                coordinates[1, 1] += second
                coordinates[3, 2] -= 0.25 * second
            return coordinates

        def optimizer_metric_diagonal(self, _coordinates):
            return np.ones(coordinate_count, dtype=float)

        def optimizer_metric(self, _coordinates):
            return np.eye(coordinate_count, dtype=float)

        def gdv_internal_coordinate_scales(self):
            return np.ones(coordinate_count, dtype=float)

        def gdv_internal_step_weights(self):
            return np.ones(coordinate_count, dtype=float)

        def gdv_uses_force_constant_step_weights(self):
            return False

        def coordinate_directions(self, _coordinates=None):
            directions = np.zeros((coordinate_count, base.size), dtype=float)
            directions[0, 6] = 1.0
            directions[0, 8] = 0.35
            if coordinate_count > 1:
                directions[1, 4] = 1.0
                directions[1, 11] = -0.25
            return directions

        def coordinate_realization_status(self, _coordinates, _settings):
            return "valid"

    return Service(), SimpleNamespace(coordinates_angstrom=base), np.zeros(coordinate_count)


def test_cartesian_trust_norm_is_aligned_atomic_rms_not_component_rms():
    from matrix_chem.geometry_alignment import aligned_cartesian_displacement
    from matrix_link.optimizer import _cartesian_rms_displacement_angstrom

    _service, current, _q = _nonlinear_trust_service()
    after = current.coordinates_angstrom.copy()
    after[2] += np.asarray([0.20, -0.07, 0.11])
    displacement = aligned_cartesian_displacement(current.coordinates_angstrom, after)

    expected = np.sqrt(np.sum(displacement * displacement) / displacement.shape[0])
    component_rms = np.sqrt(np.mean(displacement * displacement))
    assert _cartesian_rms_displacement_angstrom(
        current.coordinates_angstrom, after
    ) == pytest.approx(expected)
    assert expected == pytest.approx(np.sqrt(3.0) * component_rms)


def test_nonlinear_cartesian_trust_solver_brackets_realized_boundary():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _restrict_step_to_cartesian_trust

    service, current, q = _nonlinear_trust_service()
    radius = 0.08
    step, rmsd, scale, iterations = _restrict_step_to_cartesian_trust(
        service,
        current,
        q,
        np.asarray([1.0]),
        radius,
        OptimizerSettings(),
    )

    assert 0.0 < scale < 1.0
    assert iterations > 0
    assert rmsd <= radius
    assert rmsd >= 0.99 * radius
    np.testing.assert_allclose(step, scale * np.asarray([1.0]))


def test_cartesian_trust_uses_nonexhaustive_realization_probe():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _restrict_step_to_cartesian_trust

    service, current, q = _nonlinear_trust_service()
    production_realizer = service.coordinates_from_q
    probe_calls = 0
    production_calls = 0

    def production(q_value):
        nonlocal production_calls
        production_calls += 1
        return production_realizer(q_value)

    def probe(q_value):
        nonlocal probe_calls
        probe_calls += 1
        return production_realizer(q_value)

    service.coordinates_from_q = production
    service._coordinates_from_q_for_trust = probe
    _restrict_step_to_cartesian_trust(
        service,
        current,
        q,
        np.asarray([1.0]),
        0.08,
        OptimizerSettings(),
    )

    assert probe_calls > 0
    assert production_calls == 0


def test_cartesian_trust_retries_exhaustive_realization_after_probe_failure():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _restrict_step_to_cartesian_trust

    service, current, q = _nonlinear_trust_service()
    production_realizer = service.coordinates_from_q
    production_calls = 0

    def probe(_q_value):
        raise RuntimeError("bounded corrector budget exhausted")

    def production(q_value):
        nonlocal production_calls
        production_calls += 1
        return production_realizer(q_value)

    service._coordinates_from_q_for_trust = probe
    service.coordinates_from_q = production
    step, rmsd, scale, _iterations = _restrict_step_to_cartesian_trust(
        service,
        current,
        q,
        np.asarray([1.0]),
        0.08,
        OptimizerSettings(),
    )

    assert production_calls > 0
    assert 0.0 < scale < 1.0
    assert rmsd <= 0.08
    assert rmsd >= 0.99 * 0.08
    np.testing.assert_allclose(step, scale * np.asarray([1.0]))


def test_cartesian_trust_stops_at_first_valid_point_inside_chart_domain():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _restrict_step_to_cartesian_trust

    service, current, q = _nonlinear_trust_service()
    service.coordinate_realization_status = lambda coordinates, settings: (
        "valid"
        if float(coordinates[2, 0] - current.coordinates_angstrom[2, 0]) <= 0.30
        else "rank_deficient"
    )
    settings = OptimizerSettings(cartesian_trust_max_iterations=48)

    step, rmsd, scale, iterations = _restrict_step_to_cartesian_trust(
        service,
        current,
        q,
        np.asarray([1.0]),
        1.0,
        settings,
    )

    assert 0.0 < scale < 1.0
    assert rmsd < 1.0
    assert iterations < settings.cartesian_trust_max_iterations
    np.testing.assert_allclose(step, scale * np.asarray([1.0]))


def test_ts_reactive_zone_chart_realizes_nonzero_mixed_step_without_linear_bends(
    monkeypatch, tmp_path
):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        coordinate_model_from_xyzin,
    )
    from matrix_oracle import (
        write_oracle_sonic_contract_from_xyzin,
        write_oracle_transition_state_geometry_contract_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    source = tmp_path / "reactive-linear-center.xyz"
    source.write_text(
        "4\nreactive linear-center backtransform\n"
        "O   1.48748492  0.49111934  0.00000000\n"
        "C   1.15178093 -0.62968520  0.00000000\n"
        "Cl -1.08503840  0.04028814  0.00000000\n"
        "H   0.82841478 -1.70929779  0.00000000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "reactive-linear-center.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        fragment_context="transition_state",
        symmetrize=True,
    )
    labels = tuple(gic.name for gic in definition.gics)
    model = coordinate_model_from_xyzin(xyzin, kind="sonic", coordinates=labels)
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "link-runtime",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False, stationary_point="transition_state"),
    )
    origin = np.zeros(len(labels))
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    trial = np.asarray((-0.015, -0.005, -0.060, 0.040, 0.180, -0.010))
    realized_coordinates = service.coordinates_from_q(trial)
    realized = service.actual_q(realized_coordinates)

    assert not any(primitive.function == "L" for primitive in definition.primitives)
    assert np.linalg.norm(realized_coordinates - service.reference_coordinates) > 1.0e-2
    np.testing.assert_allclose(realized, trial, atol=1.0e-8)
    assert service._last_backtransform_diagnostics["linear_fallback"] is False

    uncached_directions = service._sonic_cartesian_from_q
    direction_calls = 0

    def counted_directions(*args, **kwargs):
        nonlocal direction_calls
        direction_calls += 1
        return uncached_directions(*args, **kwargs)

    monkeypatch.setattr(service, "_sonic_cartesian_from_q", counted_directions)
    first_directions = service.coordinate_directions(realized_coordinates)
    second_directions = service.coordinate_directions(realized_coordinates.copy())
    first_metric = service.optimizer_metric(realized_coordinates)
    second_metric = service.optimizer_metric(realized_coordinates.copy())

    assert direction_calls == 1
    np.testing.assert_allclose(second_directions, first_directions)
    np.testing.assert_allclose(second_metric, first_metric)

    service.initialize_coordinate_projector(trial, realized_coordinates)
    service.coordinate_directions(realized_coordinates)
    assert direction_calls == 3


def test_ts_sonic_force_map_is_literal_gdv_formgi_wilson_inverse(tmp_path):
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        coordinate_model_from_xyzin,
    )
    from matrix_link.internal_coordinates import cartesian_from_internal_jacobian
    from matrix_smith import build_gic_b_matrix

    xyzin = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/07_bicyclobutane.xyzin"
    )
    model = coordinate_model_from_xyzin(
        xyzin, kind="sonic", allow_legacy_out_of_plane=True
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "ts-formgi",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False, stationary_point="transition_state"),
    )
    coordinates = service.reference_coordinates
    definition = service._sonic_definition
    assert definition is not None
    assert service._acyclic_torsions
    b_matrix = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
        dtype=float,
    )
    if service._sonic_rotation_atlas is not None:
        _unused, transformed = service._sonic_rotation_atlas.transform(
            np.zeros(b_matrix.shape[0]), b_matrix
        )
        assert transformed is not None
        b_matrix = transformed
    expected = cartesian_from_internal_jacobian(b_matrix, rcond=1.0e-8).T

    np.testing.assert_allclose(
        service.coordinate_directions(coordinates),
        expected,
        rtol=2.0e-12,
        atol=2.0e-12,
    )


def test_non_c1_ts_model_preserves_the_complete_frozen_chart():
    from matrix_link.optimizer import (
        _validate_transition_state_task_model,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import read_gic_definition_from_xyzin

    xyzin = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/02_hcch.xyzin"
    )
    definition = read_gic_definition_from_xyzin(xyzin)
    expected = tuple(gic.name or gic.identifier for gic in definition.gics)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        task_regime="TRANSITION_STATE",
    )

    assert model.labels == expected
    _validate_transition_state_task_model(model)

    projected = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=expected[:-1],
    )
    with pytest.raises(ValueError, match="complete frozen SMITH"):
        _validate_transition_state_task_model(projected)


def test_explicit_ts_symmetry_rebuild_preserves_transition_state_context(monkeypatch):
    from matrix_link.optimizer import coordinate_model_from_xyzin
    import matrix_link.onic_contract_gate as contract_gate
    import matrix_smith

    xyzin = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/20_hconh3_cation.xyzin"
    )
    persisted = matrix_smith.read_gic_definition_from_xyzin(
        xyzin, allow_legacy_out_of_plane=True
    )
    captured = {}

    def rebuild(_path, **kwargs):
        captured.update(kwargs)
        return persisted

    monkeypatch.setattr(contract_gate, "has_frozen_oracle_sonic_contract", lambda _path: False)
    monkeypatch.setattr(matrix_smith, "build_gic_definition_from_xyzin", rebuild)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        symmetry_group="Cs",
        task_regime="TRANSITION_STATE",
        allow_legacy_out_of_plane=True,
    )

    assert len(model.labels) == 15
    assert captured["fragment_context"] == "transition_state"


def test_ordinary_initial_hessian_backend_is_not_a_composite_selector():
    from matrix_link.optimizer import _frozen_composite_initial_hessian_route_override

    assert (
        _frozen_composite_initial_hessian_route_override(
            selector="gdv",
            protocol_id="",
            protocol_sha256="",
            engine="gdv",
            route="#p PBE1PBE/def2SVP Freq",
        )
        is None
    )


def test_c1_ts_model_keeps_the_complete_frozen_chart():
    from matrix_link.optimizer import (
        _validate_transition_state_task_model,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import read_gic_definition_from_xyzin

    xyzin = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/07_bicyclobutane.xyzin"
    )
    definition = read_gic_definition_from_xyzin(
        xyzin, allow_legacy_out_of_plane=True
    )
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        task_regime="TRANSITION_STATE",
        allow_legacy_out_of_plane=True,
    )

    assert definition.point_group == "C1"
    assert model.labels == tuple(gic.name or gic.identifier for gic in definition.gics)
    _validate_transition_state_task_model(model)


def test_ts_redq2x_hard_failures_use_gdv_geometric_step_factors():
    from matrix_link.optimizer import GDV_REDQ2X_HARD_FAILURE_RETRY_FACTORS

    assert GDV_REDQ2X_HARD_FAILURE_RETRY_FACTORS == pytest.approx(
        (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125)
    )


def test_ts14_redq2x_replays_gdv_hard_failure_then_half_step(tmp_path):
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        coordinate_model_from_xyzin,
    )

    xyzin = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/14_vinyl_alcohol.xyzin"
    )
    model = coordinate_model_from_xyzin(
        xyzin, kind="sonic", allow_legacy_out_of_plane=True
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "ts14-redq2x-replay",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False, stationary_point="transition_state"),
    )
    # Accepted point 2 in the native ReadAllGIC audit.  The full point-3
    # DXRFO displacement fails in RedQ2X after 101 iterations; gdv.j32+
    # increments NErrs and retries the total GIC step with ScFact=0.5.
    coordinates = np.asarray(
        [
            [1.2407746119700809, 0.20801582591427942, -0.051528331353063644],
            [-0.0014950921130866836, -0.4918721689875569, -0.00022175927991122327],
            [-1.0556712568647992, 0.1791522678286517, 0.3063549463825567],
            [1.7269473873341883, 0.3526747123647949, 0.9269418187061814],
            [1.9418971616425946, -0.294493791380278, -0.734092236596005],
            [-0.1341103631160816, -1.5119676876578438, -0.3748978782676678],
            [-0.06395656642464992, 0.8772856467434579, -0.18267483504040075],
        ]
    )
    current_q = service.actual_q(coordinates)
    service.initialize_coordinate_projector(current_q, coordinates)
    full_step_gdv = np.asarray(
        [
            -0.04185565,
            -0.00598979,
            -0.00317963,
            0.01520935,
            -0.02409376,
            -0.21443930,
            -0.01591813,
            0.22554584,
            -0.09880906,
            -0.14214552,
            0.39643578,
            -0.04638881,
            0.04941598,
            0.00707030,
            -0.25164754,
        ]
    )
    unit_scales = service.gdv_internal_coordinate_scales()
    realized_coordinates = service.coordinates_from_q(current_q + full_step_gdv / unit_scales)
    realized_step_gdv = unit_scales * (service.actual_q(realized_coordinates) - current_q)

    diagnostics = service._last_backtransform_diagnostics
    assert diagnostics is not None
    assert diagnostics["retry_factor"] == pytest.approx(0.5)
    assert diagnostics["failed_attempt_iterations"] == (101,)
    assert diagnostics["corrector_iterations"] == 4
    np.testing.assert_allclose(
        realized_step_gdv,
        0.5 * full_step_gdv,
        rtol=0.0,
        atol=2.0e-8,
    )
    np.testing.assert_allclose(
        realized_coordinates,
        np.asarray(
            [
                [1.251846, 0.119839, -0.043410],
                [-0.006400, -0.528119, -0.008790],
                [-1.023647, 0.212654, 0.235859],
                [1.691880, 0.416965, 0.922320],
                [1.981048, -0.236472, -0.784037],
                [-0.191220, -1.558517, -0.345845],
                [-0.049121, 0.892445, -0.086214],
            ]
        ),
        rtol=0.0,
        atol=1.5e-6,
    )


def test_sonic_periodic_gics_use_one_gdv_phase_runtime_everywhere(monkeypatch):
    import matrix_smith
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(kind="sonic")
    service._sonic_definition = SimpleNamespace()
    service._sonic_rotation_atlas = None
    service._sonic_coordinate_indices = (1, 3)
    service._sonic_periodic_periods = {1: 2.0 * np.pi, 3: 2.0 * np.pi}
    service._sonic_primitive_phase_periods = {"D1": 2.0 * np.pi, "D3": 2.0 * np.pi}
    service._sonic_phase_reference_values = np.asarray([0.0, 3.11, 0.0, 6.22])
    service._sonic_periodic_primitive_ids = ("D1", "D3")
    service._sonic_primitive_phase_reference_values = {"D1": 3.11, "D3": 6.22}
    service._sonic_periodic_gic_components = {
        1: (("D1", 1.0),),
        3: (("D3", 1.0),),
    }
    service.settings = SimpleNamespace(coordinate_parallel_workers=1)
    raw = np.asarray([0.2, -3.10, 0.4, -0.04])

    monkeypatch.setattr(
        matrix_smith,
        "evaluate_gic_values",
        lambda *_args, **_kwargs: raw.copy(),
    )
    monkeypatch.setattr(
        matrix_smith,
        "evaluate_gic_values_subset",
        lambda _definition, indices, **_kwargs: raw[list(indices)].copy(),
    )
    monkeypatch.setattr(
        matrix_smith,
        "evaluate_gic_subset",
        lambda _definition, indices, **_kwargs: (
            raw[list(indices)].copy(),
            np.zeros((len(indices), 3)),
        ),
    )
    monkeypatch.setattr(
        matrix_smith,
        "evaluate_primitive_values",
        lambda *_args, **_kwargs: {"D1": raw[1], "D3": raw[3]},
    )
    monkeypatch.setattr(
        matrix_smith,
        "build_sparse_gic_b_matrix",
        lambda *_args, **kwargs: SimpleNamespace(
            to_dense=lambda: np.zeros((len(kwargs.get("coordinate_indices", raw)), 3))
        ),
    )

    expected = np.asarray([0.2, -3.10 + 2.0 * np.pi, 0.4, -0.04 + 2.0 * np.pi])
    full_values, _full_rows = service._evaluate_all_sonic(np.zeros((1, 3)))
    subset_values, _subset_rows = service._evaluate_sonic_subset(np.zeros((1, 3)), (3, 1))
    active_values, _active_rows = service._evaluate_active_sonic(np.zeros((1, 3)))
    np.testing.assert_allclose(full_values, expected)
    np.testing.assert_allclose(service._evaluate_all_sonic_values(np.zeros((1, 3))), expected)
    np.testing.assert_allclose(subset_values, expected[[3, 1]])
    np.testing.assert_allclose(
        service._evaluate_sonic_values_subset(np.zeros((1, 3)), (3, 1)),
        expected[[3, 1]],
    )
    np.testing.assert_allclose(active_values, expected[[1, 3]])

    phase_before_trial = service._sonic_phase_reference_values.copy()
    service._evaluate_all_sonic_values(np.ones((1, 3)))
    np.testing.assert_array_equal(service._sonic_phase_reference_values, phase_before_trial)
    service._update_sonic_phase_reference(np.ones((1, 3)))
    np.testing.assert_allclose(service._sonic_phase_reference_values, expected)
    assert service._sonic_primitive_phase_reference_values == pytest.approx(
        {"D1": expected[1], "D3": expected[3]}
    )


def test_gdv_periodic_gic_boundary_semantics_match_fixcrd():
    from matrix_link.periodic import (
        GDV_PERIODIC_TOLERANCE,
        gdv_match_dihedral_phase,
        gdv_principal_dihedral,
    )

    epsilon = 0.5 * GDV_PERIODIC_TOLERANCE
    assert gdv_principal_dihedral(-np.pi) == np.pi
    assert gdv_principal_dihedral(2.0 * np.pi - epsilon) == 0.0
    assert gdv_principal_dihedral(-2.0 * np.pi + epsilon) == 0.0
    assert gdv_match_dihedral_phase(-np.pi + epsilon, np.pi) == np.pi
    assert gdv_match_dihedral_phase(np.pi - epsilon, -np.pi) == -np.pi
    assert gdv_match_dihedral_phase(epsilon, 2.0 * np.pi) == 2.0 * np.pi
    methyl_period = 2.0 * np.pi / 3.0
    assert gdv_principal_dihedral(methyl_period, methyl_period) == 0.0
    assert gdv_match_dihedral_phase(
        -0.5 * methyl_period + epsilon,
        0.5 * methyl_period,
        methyl_period,
    ) == pytest.approx(0.5 * methyl_period)


def test_gdv_periodic_collective_gic_matches_primitives_before_combination():
    from matrix_link.optimizer import GeometryEvaluationService

    coefficient = 1.0 / np.sqrt(2.0)
    service = object.__new__(GeometryEvaluationService)
    service._sonic_periodic_periods = {0: 2.0 * np.pi, 1: 2.0 * np.pi}
    service._sonic_primitive_phase_periods = {"D1": 2.0 * np.pi, "D2": 2.0 * np.pi}
    service._sonic_phase_reference_values = np.asarray([0.0, 0.0])
    service._sonic_primitive_phase_reference_values = {"D1": 3.10, "D2": -3.10}
    service._sonic_periodic_gic_components = {
        0: (("D1", coefficient), ("D2", coefficient)),
        1: (("D1", coefficient), ("D2", -coefficient)),
    }
    primitive_values = {"D1": -3.10, "D2": 3.10}
    raw_gics = np.asarray(
        [
            coefficient * (primitive_values["D1"] + primitive_values["D2"]),
            coefficient * (primitive_values["D1"] - primitive_values["D2"]),
        ]
    )

    matched = service._phase_match_sonic_values(
        raw_gics,
        primitive_values=primitive_values,
    )
    expected_primitives = np.asarray([-3.10 + 2.0 * np.pi, 3.10 - 2.0 * np.pi])
    expected_collective = coefficient * (expected_primitives[0] - expected_primitives[1])
    np.testing.assert_allclose(
        matched,
        np.asarray(
            [
                coefficient * np.sum(expected_primitives),
                expected_collective - 2.0 * np.pi,
            ]
        ),
    )


def test_shared_torsional_primitive_allows_distinct_gic_periodicities():
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service._sonic_periodic_periods = {0: np.pi, 1: 2.0 * np.pi / 3.0}
    service._sonic_primitive_phase_periods = {"D1": 2.0 * np.pi}
    service._sonic_phase_reference_values = np.asarray([0.0, 0.0])
    service._sonic_primitive_phase_reference_values = {"D1": 2.8}
    service._sonic_periodic_gic_components = {
        0: (("D1", 1.0),),
        1: (("D1", 1.0),),
    }

    matched = service._phase_match_sonic_values(
        np.asarray([2.8, 2.8]),
        primitive_values={"D1": 2.8},
    )

    np.testing.assert_allclose(
        matched,
        np.asarray([2.8 - np.pi, 2.8 - 2.0 * np.pi / 3.0]),
    )


def test_hybrid_periodic_difference_uses_gdv_antipodal_gauge():
    from matrix_link.hybrid_backtransform import _periodic_difference

    assert _periodic_difference(np.pi, 0.0) == np.pi
    assert _periodic_difference(-np.pi, 0.0) == -np.pi
    assert _periodic_difference(2.0 * np.pi - 0.5e-6, 0.0) == 0.0


def test_coordinate_realization_is_reused_until_chart_state_changes(monkeypatch, tmp_path):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerCoordinateModel

    xyzin = tmp_path / "atom.xyzin"
    xyzin.write_text("1\nCartesian realization cache\nH 0.0 0.0 0.0\n", encoding="utf-8")
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X1", "X2", "X3"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "link-runtime",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False),
    )
    uncached_realization = service._realize_coordinates_from_q
    calls = 0

    def counted_realization(q, **kwargs):
        nonlocal calls
        calls += 1
        return uncached_realization(q, **kwargs)

    monkeypatch.setattr(service, "_realize_coordinates_from_q", counted_realization)
    q = np.asarray((0.1, -0.2, 0.3))
    first = service.coordinates_from_q(q)
    first[0, 0] = 99.0
    second = service.coordinates_from_q(q.copy())

    assert calls == 1
    np.testing.assert_allclose(second, np.asarray([[0.1, -0.2, 0.3]]))

    service.install_coordinate_model(model, service.reference_coordinates)
    third = service.coordinates_from_q(q)

    assert calls == 2
    np.testing.assert_allclose(third, second)


@pytest.mark.parametrize(
    "policy",
    [
        "restricted_RFO",
        "preconditioned_Cauchy",
        "controlled_GDIIS",
        "inter_intra_microiteration",
        "partitioned_RFO",
    ],
)
def test_single_cartesian_trust_enforcer_is_policy_independent(policy):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import StepProposal, _enforce_proposal_cartesian_trust

    service, current, q = _nonlinear_trust_service()
    proposal = _enforce_proposal_cartesian_trust(
        StepProposal(np.asarray([0.8]), policy, 0.1, 1.0),
        service,
        current,
        q,
        0.06,
        OptimizerSettings(),
    )

    assert proposal.cartesian_rmsd_angstrom <= 0.06
    assert proposal.applied_trust_radius_angstrom == pytest.approx(0.06)
    assert 0.0 < proposal.trust_scale < 1.0
    assert proposal.trust_iterations > 0


def test_terminal_minimum_trust_enforces_both_displacement_criteria():
    from matrix_chem.geometry_alignment import aligned_cartesian_displacement
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        StepProposal,
        _enforce_minimum_convergence_displacement_trust,
    )

    service, current, q = _nonlinear_trust_service()
    settings = OptimizerSettings()
    proposal = _enforce_minimum_convergence_displacement_trust(
        StepProposal(np.asarray([0.8]), "restricted_RFO", 0.1, 1.0),
        service,
        current,
        q,
        settings,
    )
    coordinates = service.coordinates_from_q(q + proposal.step)
    displacement = (
        aligned_cartesian_displacement(current.coordinates_angstrom, coordinates).reshape(-1)
        * ANGSTROM_TO_BOHR
    )

    assert np.max(np.abs(displacement)) <= settings.max_displacement_tolerance
    assert np.sqrt(np.mean(displacement * displacement)) <= (settings.rms_displacement_tolerance)
    assert "terminal_displacement_restricted" in proposal.policy


def test_minimum_rfo_obeys_nonlinear_cartesian_trust():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import (
        _enforce_proposal_cartesian_trust,
        _geometric_trust_region_step,
    )

    service, current, q = _nonlinear_trust_service()
    radius = 0.05
    minimum = _geometric_trust_region_step(
        service,
        current,
        q,
        np.asarray([[0.1]]),
        np.asarray([-1.0]),
        radius,
        OptimizerSettings(),
        metric=np.ones((1, 1)),
    )
    proposal = _enforce_proposal_cartesian_trust(
        minimum,
        service,
        current,
        q,
        radius,
        OptimizerSettings(),
    )
    assert proposal.cartesian_rmsd_angstrom <= radius
    assert proposal.applied_trust_radius_angstrom == pytest.approx(radius)


def test_partitioned_rfo_solves_distinct_maximum_and_minimum_roots():
    from matrix_link.saddle_rfo import generalized_rfo_subspace_step

    maximum_curvature = np.asarray([-1.0])
    maximum_gradient = np.asarray([0.8])
    maximum_step = generalized_rfo_subspace_step(
        maximum_curvature,
        maximum_gradient,
        maximize=True,
    )
    maximum_shift = float(maximum_gradient @ maximum_step)

    minimum_curvatures = np.asarray([2.0, 3.0])
    minimum_gradient = np.asarray([0.6, -0.2])
    minimum_step = generalized_rfo_subspace_step(
        minimum_curvatures,
        minimum_gradient,
        maximize=False,
    )
    minimum_shift = float(minimum_gradient @ minimum_step)

    assert maximum_shift > 0.0
    assert minimum_shift < 0.0
    np.testing.assert_allclose(
        (maximum_curvature - maximum_shift) * maximum_step,
        -maximum_gradient,
    )
    np.testing.assert_allclose(
        (minimum_curvatures - minimum_shift) * minimum_step,
        -minimum_gradient,
    )
    assert maximum_step != pytest.approx(-maximum_gradient / maximum_curvature)
    assert minimum_step != pytest.approx(-minimum_gradient / minimum_curvatures)


def test_partitioned_rfo_generalized_scale_restricts_and_rotates_step():
    from matrix_link.saddle_rfo import generalized_rfo_subspace_step

    curvatures = np.asarray([0.4, 3.0])
    gradient = np.asarray([0.9, -0.35])
    unrestricted = generalized_rfo_subspace_step(
        curvatures,
        gradient,
        maximize=False,
    )
    restricted = generalized_rfo_subspace_step(
        curvatures,
        gradient,
        maximize=False,
        alpha=25.0,
    )

    assert np.linalg.norm(restricted) < np.linalg.norm(unrestricted)
    determinant = float(unrestricted[0] * restricted[1] - unrestricted[1] * restricted[0])
    assert abs(determinant) > 1.0e-6


def test_transition_state_step_uses_literal_raw_gic_gdv_dxrfo():
    from types import SimpleNamespace

    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _transition_state_trust_region_step
    from matrix_link.saddle_rfo import gdv_dxrfo_step

    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    directions = np.zeros((2, coordinates.size), dtype=float)
    directions[0, 0] = 1.0
    directions[0, 3] = -1.0
    directions[1, 7] = 1.0
    directions[1, 10] = -1.0
    metric = (directions * ANGSTROM_TO_BOHR) @ (directions * ANGSTROM_TO_BOHR).T
    service = SimpleNamespace(
        coordinate_directions=lambda _coordinates=None: directions,
        optimizer_metric=lambda _coordinates=None: metric,
        gdv_internal_coordinate_scales=lambda: np.asarray((ANGSTROM_TO_BOHR, 1.0)),
    )
    current = SimpleNamespace(coordinates_angstrom=coordinates)
    settings = OptimizerSettings(
        stationary_point="transition_state",
        compute_final_hessian=False,
        verify_irc=False,
        min_hessian_eigenvalue=1.0e-12,
        max_hessian_condition=1.0e12,
    )
    hessian = np.asarray([[-0.35, 0.18], [0.18, 2.4]])
    gradient = np.asarray([0.8, -0.45])
    radius = 0.01
    restricted = _transition_state_trust_region_step(
        service,
        current,
        np.zeros(2),
        hessian,
        gradient,
        radius,
        settings,
        metric=metric,
    )
    unrestricted = _transition_state_trust_region_step(
        service,
        current,
        np.zeros(2),
        hessian,
        gradient,
        10.0,
        settings,
        metric=metric,
    )

    unit_scales = np.asarray((ANGSTROM_TO_BOHR, 1.0))
    inverse_unit_scales = 1.0 / unit_scales
    gdv_hessian = inverse_unit_scales[:, None] * hessian * inverse_unit_scales[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(gdv_hessian)
    projected_gradient = eigenvectors.T @ (inverse_unit_scales * gradient)
    expected = gdv_dxrfo_step(
        eigenvalues,
        projected_gradient,
        maximum_internal_step=radius,
    )
    expected_step = inverse_unit_scales * (eigenvectors @ expected.step)

    assert restricted.policy.startswith("gdv_dxrfo_raw_spectrum")
    assert unrestricted.policy.startswith("gdv_dxrfo_raw_spectrum")
    assert restricted.transition_ascending_shift == pytest.approx(expected.lambda0)
    assert restricted.transition_descending_shift == pytest.approx(expected.lambda_stable)
    np.testing.assert_allclose(restricted.step, expected_step, atol=1.0e-13)
    np.testing.assert_allclose(unrestricted.step, expected_step, atol=1.0e-13)
    assert restricted.prediction_hessian is not None
    np.testing.assert_allclose(restricted.prediction_hessian, hessian, atol=1.0e-14)


def test_sycart_transition_state_step_conditions_transverse_negative_modes():
    from types import SimpleNamespace

    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _transition_state_trust_region_step
    from matrix_link.saddle_rfo import dual_shift_partitioned_rfo_step

    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    directions = np.zeros((3, coordinates.size), dtype=float)
    directions[0, 0] = 1.0
    directions[0, 3] = -1.0
    directions[1, 7] = 1.0
    directions[1, 10] = -1.0
    directions[2, 2] = 1.0
    directions[2, 8] = -1.0
    unit_scales = np.full(3, ANGSTROM_TO_BOHR)
    service = SimpleNamespace(
        coordinate_model=SimpleNamespace(kind="sycart"),
        coordinate_directions=lambda _coordinates=None: directions,
        gdv_internal_coordinate_scales=lambda: unit_scales,
    )
    current = SimpleNamespace(coordinates_angstrom=coordinates)
    settings = OptimizerSettings(
        stationary_point="transition_state",
        compute_final_hessian=False,
        verify_irc=False,
        min_hessian_eigenvalue=1.0e-4,
        max_hessian_condition=1.0e4,
    )
    hessian = np.diag((-0.4, -0.03, 1.2))
    gradient = np.asarray((0.08, -0.05, 0.03))
    proposal = _transition_state_trust_region_step(
        service,
        current,
        np.zeros(3),
        hessian,
        gradient,
        0.3,
        settings,
    )

    inverse_scales = 1.0 / unit_scales
    raw_values, eigenvectors = np.linalg.eigh(
        inverse_scales[:, None] * hessian * inverse_scales[None, :]
    )
    projected = eigenvectors.T @ (inverse_scales * gradient)
    expected = dual_shift_partitioned_rfo_step(
        raw_values,
        projected,
        0,
        absolute_floor=settings.min_hessian_eigenvalue,
        maximum_condition=settings.max_hessian_condition,
    )
    expected_step = inverse_scales * (eigenvectors @ expected.step)

    assert proposal.policy == "sycart_index_one_prfo_raw_spectrum_index_2"
    np.testing.assert_allclose(proposal.step, expected_step, atol=1.0e-13)
    assert proposal.hessian_min_eigenvalue < 0.0
    assert proposal.prediction_hessian is not None
    np.testing.assert_allclose(proposal.prediction_hessian, hessian, atol=1.0e-14)


def test_quadraticized_transition_state_uses_one_ascending_partition():
    from types import SimpleNamespace

    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _transition_state_trust_region_step

    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    directions = np.zeros((3, coordinates.size), dtype=float)
    directions[0, 0] = directions[1, 4] = directions[2, 8] = 1.0
    service = SimpleNamespace(
        coordinate_model=SimpleNamespace(kind="sonic"),
        coordinate_directions=lambda _coordinates=None: directions,
        gdv_internal_coordinate_scales=lambda: np.ones(3),
    )
    proposal = _transition_state_trust_region_step(
        service,
        SimpleNamespace(coordinates_angstrom=coordinates),
        np.zeros(3),
        np.diag((-0.5, -0.1, 0.4)),
        np.asarray((0.02, 0.04, -0.03)),
        0.3,
        OptimizerSettings(
            stationary_point="transition_state",
            step_model="quadraticized_rfo",
            compute_final_hessian=False,
            verify_irc=False,
        ),
    )
    assert proposal.policy == "quadraticized_metric_index_one_prfo_raw_spectrum_index_2"
    assert np.all(np.isfinite(proposal.step))


def test_soop_displacement_uses_length_units_in_direct_and_projected_sonic():
    from types import SimpleNamespace

    from matrix_link.optimizer import ANGSTROM_TO_BOHR, GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service._sonic_definition = SimpleNamespace(
        gics=(
            SimpleNamespace(
                family="OUT_OF_PLANE", coefficients=(("SOOP_1", 1.0),),
                primitive_id="SOOP_1",
            ),
            SimpleNamespace(
                family="BEND", coefficients=(("ANGLE_1", 1.0),),
                primitive_id="ANGLE_1",
            ),
        ),
        primitives=(
            SimpleNamespace(identifier="SOOP_1", function="SOOP"),
            SimpleNamespace(identifier="ANGLE_1", function="A"),
        ),
    )
    service._sonic_coordinate_indices = (0, 1)
    service._sonic_active_families = ("OUT_OF_PLANE", "BEND")
    service.coordinate_model = SimpleNamespace(
        kind="sonic", labels=("soop", "angle"), projected_unit_scales=None
    )
    assert service.gdv_internal_coordinate_scales() == pytest.approx(
        (ANGSTROM_TO_BOHR, 1.0)
    )
    service.coordinate_model = SimpleNamespace(
        kind="sonic", labels=("projected",), projected_unit_scales=np.ones(1)
    )
    assert service.gdv_backtransform_coordinate_scales(2) == pytest.approx(
        (ANGSTROM_TO_BOHR, 1.0)
    )


def test_transition_state_initial_trust_honours_tighter_requested_radius():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _initial_optimizer_trust_radius

    normal = OptimizerSettings(stationary_point="minimum", trust_radius=0.12)
    tighter_ts = OptimizerSettings(
        stationary_point="transition_state",
        trust_radius=0.10,
        max_trust_radius=0.10,
        compute_final_hessian=False,
        verify_irc=False,
    )
    default_ts = OptimizerSettings(
        stationary_point="transition_state",
        trust_radius=0.30,
        max_trust_radius=0.30,
        compute_final_hessian=False,
        verify_irc=False,
    )

    assert _initial_optimizer_trust_radius(normal) == pytest.approx(0.12)
    assert _initial_optimizer_trust_radius(tighter_ts) == pytest.approx(0.10)
    assert _initial_optimizer_trust_radius(default_ts) == pytest.approx(0.30)


def test_gdv_internal_trust_matches_optdx_torsion_weighting():
    from types import SimpleNamespace

    from matrix_link.optimizer import (
        StepProposal,
        _enforce_proposal_gdv_internal_trust,
    )

    proposal = StepProposal(
        step=np.asarray((0.24, 1.8)),
        policy="gdv_dxrfo_raw_spectrum_index_1",
        hessian_min_eigenvalue=-0.1,
        hessian_condition=10.0,
        damping_shift=0.0,
    )
    service = SimpleNamespace(
        gdv_uses_force_constant_step_weights=lambda: False,
        gdv_internal_step_weights=lambda: np.asarray((1.0, 0.1)),
        gdv_internal_coordinate_scales=lambda: np.asarray((2.0, 1.0)),
        coordinates_from_q=lambda vector: np.asarray(((vector[0], vector[1], 0.0),)),
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3)))

    result = _enforce_proposal_gdv_internal_trust(
        proposal,
        service,
        current,
        np.zeros(2),
        0.15,
    )

    expected_scale = 0.15 / np.sqrt((2.0 * 0.24) ** 2 + 0.01 * 1.8**2)
    np.testing.assert_allclose(result.step, proposal.step * expected_scale)
    assert result.trust_scale == pytest.approx(expected_scale)
    assert "gdv_internal_trust_restricted" in result.policy


def test_gdv_internal_trust_retries_a_nonrealizable_chart_step():
    from types import SimpleNamespace

    from matrix_link.optimizer import (
        StepProposal,
        _enforce_proposal_gdv_internal_trust,
    )

    proposal = StepProposal(
        step=np.asarray((0.2,)),
        policy="gdv_dxrfo_raw_spectrum_index_2",
        hessian_min_eigenvalue=-0.1,
        hessian_condition=10.0,
        damping_shift=0.0,
    )

    def realize(vector):
        if abs(float(vector[0])) > 0.15:
            raise FloatingPointError("chart singularity")
        return np.asarray(((vector[0], 0.0, 0.0),))

    service = SimpleNamespace(
        gdv_uses_force_constant_step_weights=lambda: False,
        gdv_internal_step_weights=lambda: np.ones(1),
        gdv_internal_coordinate_scales=lambda: np.ones(1),
        coordinates_from_q=realize,
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3)))

    result = _enforce_proposal_gdv_internal_trust(
        proposal,
        service,
        current,
        np.zeros(1),
        0.3,
    )

    np.testing.assert_allclose(result.step, (0.1,))
    assert result.trust_scale == pytest.approx(0.5)
    assert result.trust_iterations == 1
    assert "gdv_internal_realization_retry_factor_0.5" in result.policy


def test_gdv_internal_trust_retries_redq2x_nonconvergence():
    from types import SimpleNamespace

    from matrix_link.optimizer import StepProposal, _enforce_proposal_gdv_internal_trust

    proposal = StepProposal(
        step=np.asarray((0.2,)), policy="gdv_dxrfo_raw_spectrum_index_1",
        hessian_min_eigenvalue=-0.1, hessian_condition=10.0, damping_shift=0.0,
    )

    def realize(vector):
        if abs(float(vector[0])) > 0.15:
            raise RuntimeError("GDV RedQ2X back-transformation did not converge")
        return np.asarray(((vector[0], 0.0, 0.0),))

    service = SimpleNamespace(
        gdv_uses_force_constant_step_weights=lambda: False,
        gdv_internal_step_weights=lambda: np.ones(1),
        gdv_internal_coordinate_scales=lambda: np.ones(1),
        coordinates_from_q=realize,
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3)))
    result = _enforce_proposal_gdv_internal_trust(
        proposal, service, current, np.zeros(1), 0.3
    )
    np.testing.assert_allclose(result.step, (0.1,))
    assert "gdv_internal_realization_retry_factor_0.5" in result.policy


def test_gdv_crdgro_force_constant_weights_are_source_exact():
    from matrix_link.optimizer import _gdv_crdgro_step_weights

    step = np.asarray((0.2, 0.71, -0.05))
    hessian = np.asarray(
        (
            (0.2, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (0.0, 0.0, 0.02),
        )
    )

    row_norms = np.linalg.norm(hessian, axis=1)
    base = np.clip(
        row_norms * np.sqrt(3.0) / np.linalg.norm(row_norms),
        0.1,
        1.0,
    )
    blend = 0.5 * (1.0 + np.tanh(10.0 * (np.abs(step) - 0.7)))
    expected = base + (1.0 - base) * blend

    np.testing.assert_allclose(
        _gdv_crdgro_step_weights(step, hessian),
        expected,
        atol=1.0e-15,
    )


def test_gdv_internal_trust_uses_crdgro_for_generic_gics():
    from matrix_link.optimizer import (
        StepProposal,
        _enforce_proposal_gdv_internal_trust,
        _gdv_crdgro_step_weights,
    )

    step = np.asarray((0.4, 0.35))
    hessian = np.asarray(((0.02, 0.0), (0.0, 2.0)))
    proposal = StepProposal(
        step=step,
        policy="gdv_dxrfo_raw_spectrum_index_1",
        hessian_min_eigenvalue=-0.1,
        hessian_condition=100.0,
        prediction_hessian=hessian,
    )
    service = SimpleNamespace(
        gdv_uses_force_constant_step_weights=lambda: True,
        gdv_internal_step_weights=lambda: np.ones(2),
        gdv_internal_coordinate_scales=lambda: np.ones(2),
        coordinates_from_q=lambda vector: np.asarray(((vector[0], vector[1], 0.0),)),
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3)))

    weights = _gdv_crdgro_step_weights(step, hessian)
    expected_scale = 0.15 / np.linalg.norm(weights * step)
    result = _enforce_proposal_gdv_internal_trust(
        proposal,
        service,
        current,
        np.zeros(2),
        0.15,
    )

    np.testing.assert_allclose(result.step, step * expected_scale)
    assert result.trust_scale == pytest.approx(expected_scale)


def test_gdv_generic_gics_select_crdgro_but_native_aliases_select_optdx():
    from matrix_link import GeometryEvaluationService
    from matrix_smith import read_gic_definition_from_xyzin

    service = object.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(kind="sonic")

    native_aliases = read_gic_definition_from_xyzin(
        Path("benchmarks/smith/baker_ts/gdv_sonic_reference/charts/01_hcn.xyzin")
    )
    service._sonic_definition = native_aliases
    service._sonic_coordinate_indices = tuple(range(len(native_aliases.gics)))
    assert not service.gdv_uses_force_constant_step_weights()

    generic_gics = read_gic_definition_from_xyzin(
        Path("benchmarks/smith/baker_ts/gdv_sonic_reference/charts/07_bicyclobutane.xyzin"),
        allow_legacy_out_of_plane=True,
    )
    service._sonic_definition = generic_gics
    service._sonic_coordinate_indices = tuple(range(len(generic_gics.gics)))
    assert service.gdv_uses_force_constant_step_weights()


def test_gdv_baker_coordinate_units_and_optdx_classes_are_source_exact():
    from types import SimpleNamespace

    from matrix_link.optimizer import ANGSTROM_TO_BOHR, GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(
        kind="sonic",
        labels=("R", "TSR", "A", "U", "D", "L"),
    )
    service._sonic_active_families = (
        "STRETCH",
        "TS_REACTION_DISTANCE",
        "BEND",
        "OUT_OF_PLANE",
        "TORSION",
        "LINEAR_BEND",
    )

    np.testing.assert_allclose(
        service.gdv_internal_coordinate_scales(),
        (ANGSTROM_TO_BOHR, ANGSTROM_TO_BOHR, 1.0, 1.0, 1.0, 1.0),
    )
    np.testing.assert_allclose(
        service.gdv_internal_step_weights(),
        (1.0, 1.0, 1.0, 1.0, 0.1, 1.0),
    )


def test_full_metric_conditioned_displacement_recovers_newton_step():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _minimum_effective_hessian_displacement

    hessian = np.asarray([[3.0, 0.4], [0.4, 1.7]])
    gradient = np.asarray([0.8, -0.3])
    metric = np.asarray([[2.0, 0.65], [0.65, 1.4]])
    step = _minimum_effective_hessian_displacement(
        hessian,
        gradient,
        OptimizerSettings(max_hessian_condition=1.0e12),
        metric=metric,
    )

    np.testing.assert_allclose(step, -np.linalg.solve(hessian, gradient), atol=1.0e-11)


def test_full_metric_rfo_step_is_invariant_to_active_coordinate_recombination():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _geometric_trust_region_step

    base_coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [0.2, 1.0, 0.0],
            [0.1, 0.3, 0.9],
        ]
    )
    directions = np.zeros((2, base_coordinates.size), dtype=float)
    directions[0, 0] = 1.0
    directions[0, 3] = -1.0
    directions[1, 7] = 1.0
    directions[1, 10] = -1.0
    recombination = np.asarray([[1.7, 0.25], [-0.35, 0.9]])
    inverse_recombination = np.linalg.inv(recombination)
    transformed_directions = inverse_recombination.T @ directions

    hessian = np.asarray([[2.4, 0.35], [0.35, 1.3]])
    gradient = np.asarray([0.18, -0.11])
    transformed_hessian = inverse_recombination.T @ hessian @ inverse_recombination
    transformed_gradient = inverse_recombination.T @ gradient

    def service_for(active_directions):
        return SimpleNamespace(
            coordinates_from_q=lambda q: (
                base_coordinates
                + (active_directions.T @ np.asarray(q, dtype=float)).reshape(base_coordinates.shape)
            ),
            coordinate_directions=lambda _coordinates=None: active_directions,
        )

    current = SimpleNamespace(coordinates_angstrom=base_coordinates)
    settings = OptimizerSettings(
        min_hessian_eigenvalue=1.0e-12,
        max_hessian_condition=1.0e12,
    )
    metric = (directions * ANGSTROM_TO_BOHR) @ (directions * ANGSTROM_TO_BOHR).T
    transformed_metric = (transformed_directions * ANGSTROM_TO_BOHR) @ (
        transformed_directions * ANGSTROM_TO_BOHR
    ).T
    original = _geometric_trust_region_step(
        service_for(directions),
        current,
        np.zeros(2),
        hessian,
        gradient,
        10.0,
        settings,
        metric=metric,
    )
    transformed = _geometric_trust_region_step(
        service_for(transformed_directions),
        current,
        np.zeros(2),
        transformed_hessian,
        transformed_gradient,
        10.0,
        settings,
        metric=transformed_metric,
    )
    np.testing.assert_allclose(
        directions.T @ original.step,
        transformed_directions.T @ transformed.step,
        atol=1.0e-11,
    )


def test_gdv_ts_step_uses_declared_raw_gic_basis_without_metric_recombination():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _geometric_trust_region_step

    base_coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [0.2, 1.0, 0.0],
            [0.1, 0.3, 0.9],
        ]
    )
    directions = np.zeros((2, base_coordinates.size), dtype=float)
    directions[0, 0] = 1.0
    directions[0, 3] = -1.0
    directions[1, 7] = 1.0
    directions[1, 10] = -1.0
    recombination = np.asarray([[1.7, 0.25], [-0.35, 0.9]])
    inverse_recombination = np.linalg.inv(recombination)
    transformed_directions = inverse_recombination.T @ directions

    hessian = np.asarray([[-1.4, 0.25], [0.25, 1.1]])
    gradient = np.asarray([0.18, -0.11])
    transformed_hessian = inverse_recombination.T @ hessian @ inverse_recombination
    transformed_gradient = inverse_recombination.T @ gradient

    def service_for(active_directions):
        return SimpleNamespace(
            coordinates_from_q=lambda q: (
                base_coordinates
                + (active_directions.T @ np.asarray(q, dtype=float)).reshape(base_coordinates.shape)
            ),
            coordinate_directions=lambda _coordinates=None: active_directions,
            optimizer_metric=lambda _coordinates=None: (
                (active_directions * ANGSTROM_TO_BOHR) @ (active_directions * ANGSTROM_TO_BOHR).T
            ),
            gdv_internal_coordinate_scales=lambda: np.ones(2),
        )

    current = SimpleNamespace(coordinates_angstrom=base_coordinates)
    settings = OptimizerSettings(
        stationary_point="transition_state",
        compute_final_hessian=False,
        verify_irc=False,
        min_hessian_eigenvalue=1.0e-12,
        max_hessian_condition=1.0e12,
    )
    metric = (directions * ANGSTROM_TO_BOHR) @ (directions * ANGSTROM_TO_BOHR).T
    transformed_metric = (transformed_directions * ANGSTROM_TO_BOHR) @ (
        transformed_directions * ANGSTROM_TO_BOHR
    ).T
    original = _geometric_trust_region_step(
        service_for(directions),
        current,
        np.zeros(2),
        hessian,
        gradient,
        10.0,
        settings,
        metric=metric,
    )
    transformed = _geometric_trust_region_step(
        service_for(transformed_directions),
        current,
        np.zeros(2),
        transformed_hessian,
        transformed_gradient,
        10.0,
        settings,
        metric=transformed_metric,
    )
    tracked_transformed = _geometric_trust_region_step(
        service_for(transformed_directions),
        current,
        np.zeros(2),
        transformed_hessian,
        transformed_gradient,
        10.0,
        settings,
        metric=transformed_metric,
        transition_mode_reference=original.transition_mode_vector,
    )

    assert not np.allclose(
        directions.T @ original.step,
        transformed_directions.T @ transformed.step,
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        transformed_directions.T @ transformed.step,
        transformed_directions.T @ tracked_transformed.step,
        atol=1.0e-11,
    )
    assert 0.0 <= tracked_transformed.transition_mode_overlap <= 1.0
    assert transformed.hessian_min_eigenvalue != pytest.approx(original.hessian_min_eigenvalue)


def test_preconditioned_cauchy_is_the_quadratic_cauchy_point():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _preconditioned_cauchy_step

    service, current, q = _nonlinear_trust_service(coordinate_count=2)
    hessian = np.diag([2.0, 1.0])
    gradient = np.asarray([2.0, 1.0])
    proposal = _preconditioned_cauchy_step(
        service,
        current,
        q,
        hessian,
        gradient,
        10.0,
        OptimizerSettings(),
    )

    alpha = float(gradient @ gradient) / float(gradient @ hessian @ gradient)
    np.testing.assert_allclose(proposal.step, -alpha * gradient, atol=1.0e-12)
    assert proposal.policy == "full_metric_cauchy_control"


def test_first_gdiis_step_must_beat_the_cauchy_control():
    from matrix_link.optimizer import _gdiis_step_passes_cauchy_control

    gradient = np.asarray([1.0, 0.0])
    hessian = np.eye(2)
    assert not _gdiis_step_passes_cauchy_control(
        gradient,
        hessian,
        np.asarray([-0.2, 0.0]),
        np.asarray([-0.8, 0.0]),
    )
    assert _gdiis_step_passes_cauchy_control(
        gradient,
        hessian,
        np.asarray([-0.8, 0.0]),
        np.asarray([-0.2, 0.0]),
    )


def test_redundant_torsion_expansion_restores_distinct_berny_rows():
    from matrix_link.optimizer import _missing_redundant_torsion_primitives

    def primitive(function, atoms, family="STRETCH"):
        return SimpleNamespace(function=function, atoms=atoms, family=family)

    def definition(left_substituents, right_substituents, retained_torsions):
        bonds = [primitive("R", (1, 2))]
        bonds.extend(primitive("R", (1, atom)) for atom in left_substituents)
        bonds.extend(primitive("R", (2, atom)) for atom in right_substituents)
        torsions = [primitive("D", atoms, "TORSION") for atoms in retained_torsions]
        return SimpleNamespace(primitives=tuple((*bonds, *torsions)), pseudo_bonds=())

    three_by_one = definition((3, 4, 5), (6,), ((3, 1, 2, 6),))
    additions = _missing_redundant_torsion_primitives(
        three_by_one, {len(three_by_one.primitives) - 1: 1.0}
    )
    assert len(additions) == 2
    assert {primitive.atoms for primitive, _curvature in additions} == {
        (4, 1, 2, 6),
        (5, 1, 2, 6),
    }
    assert all(curvature == pytest.approx(1.0) for _primitive, curvature in additions)

    three_by_three = definition((3, 4, 5), (6, 7, 8), ((3, 1, 2, 6),))
    additions = _missing_redundant_torsion_primitives(
        three_by_three, {len(three_by_three.primitives) - 1: 1.0}
    )
    assert len(additions) == 8

    all_torsions = tuple((left, 1, 2, right) for left in (3, 4, 5) for right in (6, 7, 8))
    redundant = definition((3, 4, 5), (6, 7, 8), all_torsions)
    torsion_start = len(redundant.primitives) - len(all_torsions)
    additions = _missing_redundant_torsion_primitives(
        redundant,
        {index: 1.0 for index in range(torsion_start, len(redundant.primitives))},
    )
    assert additions == ()


def test_berny_swart_seed_supports_ring_out_of_plane_height(tmp_path):
    from matrix_link.optimizer import _berny_swart_primitive_curvature

    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    curvature = _berny_swart_primitive_curvature(
        SimpleNamespace(
            function="H",
            family="RING_PUCKER_COMPONENT",
            atoms=(1, 2, 3, 4),
        ),
        atomic_numbers=(6, 6, 6, 6),
        atoms=("C", "C", "C", "C"),
        coordinates_angstrom=coordinates,
        definition=SimpleNamespace(pseudo_bonds=()),
        xyzin_path=tmp_path / "unused.xyzin",
    )

    assert np.isfinite(curvature)
    assert curvature > 0.0


def test_compact_torsion_curvature_preserves_redundant_berny_weight():
    from matrix_link.optimizer import _compact_torsion_curvatures

    def primitive(function, atoms, family="STRETCH"):
        return SimpleNamespace(function=function, atoms=atoms, family=family)

    primitives = (
        primitive("R", (1, 2)),
        primitive("R", (1, 3)),
        primitive("R", (1, 4)),
        primitive("R", (1, 5)),
        primitive("R", (2, 6)),
        primitive("R", (2, 7)),
        primitive("R", (2, 8)),
        primitive("D", (3, 1, 2, 6), "TORSION"),
    )
    definition = SimpleNamespace(primitives=primitives, pseudo_bonds=())
    curvatures = np.arange(1.0, len(primitives) + 1.0)

    compact = _compact_torsion_curvatures(definition, curvatures)

    np.testing.assert_allclose(compact[:-1], curvatures[:-1])
    assert compact[-1] == pytest.approx(9.0 * curvatures[-1])
    np.testing.assert_allclose(curvatures, np.arange(1.0, len(primitives) + 1.0))


def test_hessian_reset_rebuilds_declared_seed_without_metric_diagonal(monkeypatch):
    from matrix_link import OptimizerCoordinateModel, OptimizerSettings
    from matrix_link.optimizer import _rebuild_optimizer_hessian_at_geometry

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("stiff", "soft"),
        directions_angstrom=np.ones((2, 6)),
        metric_diagonal=np.asarray([100.0, 0.01]),
    )
    chemical_seed = np.asarray([[4.0, 0.8], [0.8, 2.0]])
    monkeypatch.setattr(
        "matrix_link.optimizer._initial_optimizer_hessian",
        lambda *_args, **_kwargs: chemical_seed,
    )

    rebuilt, status = _rebuild_optimizer_hessian_at_geometry(
        model,
        OptimizerSettings(),
        np.eye(2),
        atoms=("H", "H"),
        coordinates_angstrom=np.zeros((2, 3)),
        xyzin_path="unused.xyzin",
    )

    assert status == "canonical_chemical_seed_rebuilt_at_current_geometry"
    np.testing.assert_allclose(rebuilt, chemical_seed)
    assert rebuilt[0, 1] != 0.0


def test_invalid_secant_update_preserves_previous_physical_hessian():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _update_hessian

    previous = np.asarray([[2.0, 0.3], [0.3, 0.7]])
    updated, status = _update_hessian(
        previous,
        np.asarray([0.1, -0.2]),
        np.asarray([np.nan, 0.1]),
        OptimizerSettings(),
    )

    np.testing.assert_allclose(updated, previous)
    assert status.endswith("_rejected")


def test_evaluation_cache_respects_requested_property_level():
    from matrix_link import (
        EvaluationCache,
        OptimizerEvaluation,
        PointEvaluationResult,
    )

    cache = EvaluationCache(metric_diagonal=(1.0,), tolerance=1.0e-10)
    energy_only = OptimizerEvaluation(
        q=np.asarray([0.0]),
        coordinates_angstrom=np.zeros((1, 3)),
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
        ),
    )
    cache.add(energy_only)

    assert cache.lookup(np.asarray([0.0]), requested_properties=("energy",)) is not None
    assert cache.lookup(np.asarray([0.0]), requested_properties=("gradient",)) is None


def test_evaluation_cache_resume_discards_only_a_truncated_final_record(tmp_path):
    from matrix_link import EvaluationCache, OptimizerEvaluation, PointEvaluationResult

    path = tmp_path / "optimizer_cache.jsonl"
    cache = EvaluationCache(
        metric_diagonal=(1.0,),
        tolerance=1.0e-10,
        path=path,
    )
    cache.add(
        OptimizerEvaluation(
            q=np.asarray([0.0]),
            coordinates_angstrom=np.zeros((1, 3)),
            result=PointEvaluationResult(
                point_index=0,
                displacement=0.0,
                energy_hartree=-1.0,
            ),
        )
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema":"matrix.link.optimizer.cache.v1"')

    resumed = EvaluationCache(
        metric_diagonal=(1.0,),
        tolerance=1.0e-10,
        path=path,
        resume=True,
    )

    assert len(resumed.records) == 1
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_finite_difference_workers_are_bounded_by_authorized_resources(tmp_path, monkeypatch):
    from matrix_core import (
        CALCULATION_AUTHORIZATION_BUNDLE_ENV,
        CalculationResources,
        authorize_calculation_launch,
        build_calculation_launch_plan,
        write_calculation_authorization_bundle,
    )
    from matrix_link.optimizer import _finite_difference_worker_allocation

    input_path = tmp_path / "input.xyzin"
    input_path.write_text("1\nh\nH 0 0 0\n", encoding="utf-8")
    plan = build_calculation_launch_plan(
        backend="LINK/test",
        host="local",
        workdir=tmp_path,
        input_path=input_path,
        command=("matrix", "link", "optimize"),
        resources=CalculationResources(
            process_count=1,
            threads_per_process=4,
            memory_per_job_gb=8.0,
            concurrent_jobs=3,
        ),
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "authorization.json",
        plan,
        authorization,
    )
    monkeypatch.setenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle))

    workers, audit = _finite_difference_worker_allocation(
        None,
        requested_workers=9,
        independent_calculations=20,
    )

    assert workers == 3
    assert audit["source"] == "authorized-parent-plan"
    assert audit["cpu_cap"] == 3
    assert audit["memory_cap"] == 3
    assert audit["job_cap"] == 3


def test_optimizer_cache_contract_rejects_changed_restart_identity(tmp_path):
    from matrix_link import OptimizerCoordinateModel, OptimizerSettings, QMScanBackend
    from matrix_link.optimizer import (
        _optimizer_cache_contract,
        _prepare_optimizer_cache_contract,
    )

    xyzin = tmp_path / "input.xyzin"
    xyzin.write_text("1\nh\nH 0 0 0\n", encoding="utf-8")
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X1",),
        directions_angstrom=np.asarray([[1.0, 0.0, 0.0]]),
        metric_diagonal=np.ones(1),
    )
    cache_path = tmp_path / "optimizer_cache.jsonl"
    cache_path.write_text("", encoding="utf-8")
    contract_path = tmp_path / "optimizer_cache_contract.json"
    first = _optimizer_cache_contract(
        xyzin_path=xyzin,
        model=model,
        backend=QMScanBackend(name="orca", method="HF", basis="STO-3G"),
        engine_command="",
        settings=OptimizerSettings(),
        protocol_sha256="a" * 64,
        initial_hessian=None,
        dynamic_chart_lifecycle=False,
    )
    _prepare_optimizer_cache_contract(
        contract_path,
        cache_path,
        first,
        resume=False,
    )
    _prepare_optimizer_cache_contract(
        contract_path,
        cache_path,
        first,
        resume=True,
    )
    changed = {
        **first,
        "backend_sha256": "b" * 64,
    }

    with pytest.raises(RuntimeError, match="backend_sha256"):
        _prepare_optimizer_cache_contract(
            contract_path,
            cache_path,
            changed,
            resume=True,
        )


def test_optimizer_cache_contract_hashes_electronic_restart_bytes(tmp_path):
    from matrix_link import OptimizerCoordinateModel, OptimizerSettings, QMScanBackend
    from matrix_link.optimizer import _optimizer_cache_contract

    xyzin = tmp_path / "input.xyzin"
    xyzin.write_text("1\nh\nH 0 0 0\n", encoding="utf-8")
    restart = tmp_path / "restart.gbw"
    restart.write_bytes(b"first electronic state")
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X1",),
        directions_angstrom=np.asarray([[1.0, 0.0, 0.0]]),
        metric_diagonal=np.ones(1),
    )
    arguments = {
        "xyzin_path": xyzin,
        "model": model,
        "backend": QMScanBackend(name="orca", restart_artifact=restart),
        "engine_command": "",
        "settings": OptimizerSettings(),
        "protocol_sha256": "a" * 64,
        "initial_hessian": None,
        "dynamic_chart_lifecycle": False,
    }
    first = _optimizer_cache_contract(**arguments)
    restart.write_bytes(b"different electronic state")
    second = _optimizer_cache_contract(**arguments)

    assert first["backend_sha256"] == second["backend_sha256"]
    assert first["electronic_restart_artifacts"] != second["electronic_restart_artifacts"]


def test_numerical_coordinate_differences_request_energy_only():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gradient_in_coordinate_space

    requested = []

    class Service:
        backend = None

        @staticmethod
        def coordinate_soft_mask(_hessian):
            return np.asarray([False])

        @staticmethod
        def evaluate(q, *, tag, requested_properties=(), **_kwargs):
            del tag
            requested.append(tuple(requested_properties))
            value = float(np.asarray(q, dtype=float)[0])
            return SimpleNamespace(energy_hartree=value * value)

    current = SimpleNamespace(
        energy_hartree=0.0,
        gradient_hartree_per_bohr=None,
    )
    gradient, info = _gradient_in_coordinate_space(
        Service(),
        current,
        np.asarray([0.0]),
        np.eye(1),
        OptimizerSettings(
            prefer_analytic_gradient=False,
            adaptive_fd_mode=False,
            fd_step=1.0e-3,
            fd_min_step=1.0e-4,
        ),
        force_explicit=True,
        selective_disabled=True,
    )

    assert requested == [("energy",)]
    assert gradient == pytest.approx([1.0e-3])
    assert info["gradient_policy"] == "coordinate_energy_fd_full"


def test_numerical_coordinate_differences_forward_central_restart_contract():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gradient_in_coordinate_space

    restart_requests = []

    class Service:
        backend = None

        @staticmethod
        def coordinate_soft_mask(_hessian):
            return np.asarray([False])

        @staticmethod
        def evaluate(q, *, tag, requested_properties=(), **kwargs):
            del tag
            assert requested_properties == ("energy",)
            restart_requests.append(dict(kwargs))
            value = float(np.asarray(q, dtype=float)[0])
            return SimpleNamespace(energy_hartree=value * value)

    current = SimpleNamespace(
        energy_hartree=0.0,
        gradient_hartree_per_bohr=None,
        result=SimpleNamespace(
            execution={
                "restart_artifact": "/tmp/central.gbw",
                "restart_projection": "CMatrix",
            }
        ),
    )
    _gradient_in_coordinate_space(
        Service(),
        current,
        np.asarray([0.0]),
        np.eye(1),
        OptimizerSettings(
            prefer_analytic_gradient=False,
            adaptive_fd_mode=False,
            fd_step=1.0e-3,
            fd_min_step=1.0e-4,
        ),
        force_explicit=True,
        selective_disabled=True,
    )

    assert restart_requests == [
        {
            "restart_artifact": "/tmp/central.gbw",
            "restart_projection": "CMatrix",
        }
    ]


def test_numerical_gradient_masks_non_total_sonic_coordinates():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _gradient_in_coordinate_space

    requested_q = []

    class Service:
        backend = None
        coordinate_model = SimpleNamespace(kind="sonic")
        _sonic_definition = SimpleNamespace(
            point_group="C2v",
            gics=(
                SimpleNamespace(irrep="A1"),
                SimpleNamespace(irrep="B1"),
            ),
        )
        _sonic_coordinate_indices = (0, 1)

        @staticmethod
        def coordinate_soft_mask(_hessian):
            return np.asarray([False, False])

        @staticmethod
        def evaluate(q, *, tag, requested_properties=(), **_kwargs):
            del tag
            requested_q.append(np.asarray(q, dtype=float).copy())
            value = np.asarray(q, dtype=float)
            return SimpleNamespace(energy_hartree=float(value[0] ** 2 + value[1] ** 2))

    current = SimpleNamespace(energy_hartree=0.0, gradient_hartree_per_bohr=None)
    gradient, info = _gradient_in_coordinate_space(
        Service(),
        current,
        np.zeros(2),
        np.eye(2),
        OptimizerSettings(
            prefer_analytic_gradient=False,
            adaptive_fd_mode=False,
            fd_totally_symmetric_only=True,
            fd_step=1.0e-3,
            fd_min_step=1.0e-4,
        ),
        force_explicit=True,
        selective_disabled=True,
    )

    assert len(requested_q) == 1
    assert requested_q[0] == pytest.approx([1.0e-3, 0.0])
    assert gradient == pytest.approx([1.0e-3, 0.0])
    assert info["symmetry_excluded_coordinate_count"] == 1


def test_xtb_energy_only_request_does_not_add_gradient_flag(tmp_path, monkeypatch):
    import matrix_xtb
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_xtb_scan_point

    captured = {}

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates, kwargs
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
        return path

    def fake_run(run_dir, **kwargs):
        del run_dir
        captured["args"] = kwargs["extra_args"]
        output = tmp_path / "xtb.out"
        output.write_text("", encoding="utf-8")
        return SimpleNamespace(success=True, output_path=output)

    monkeypatch.setattr(matrix_xtb, "write_xtb_point_input", fake_write)
    monkeypatch.setattr(matrix_xtb, "run_xtb_job", fake_run)
    monkeypatch.setattr(
        matrix_xtb,
        "read_xtb_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            normal_termination=True,
            energy_hartree=-0.5,
            gradient_hartree_per_bohr=None,
            hessian_hartree_per_bohr2=None,
            execution={},
        ),
    )
    point = ScanPoint(0, 0.0, np.zeros((1, 3)))
    result = _run_xtb_scan_point(
        QMScanBackend(name="xtb", route="--gfn 2", properties=("energy",)),
        ("H",),
        point,
        tmp_path / "point",
    )

    assert "--grad" not in captured["args"]
    assert result.energy_hartree == -0.5
    assert result.gradient_hartree_per_bohr is None


def test_pyscf_scan_point_forwards_the_canonical_reference(tmp_path, monkeypatch):
    import matrix_pyscf
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_pyscf_scan_point

    captured = {}

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates
        captured.update(kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# generated PySCF input\n", encoding="utf-8")
        return path

    def fake_run(run_dir, **kwargs):
        del run_dir, kwargs
        output = tmp_path / "pyscf.out"
        output.write_text("", encoding="utf-8")
        return SimpleNamespace(success=True, output_path=output)

    monkeypatch.setattr(matrix_pyscf, "write_pyscf_point_input", fake_write)
    monkeypatch.setattr(matrix_pyscf, "run_pyscf_job", fake_run)
    monkeypatch.setattr(
        matrix_pyscf,
        "read_pyscf_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            normal_termination=True,
            energy_hartree=-75.0,
            gradient_hartree_per_bohr=np.zeros(6),
            hessian_hartree_per_bohr2=None,
            execution={},
        ),
    )
    monkeypatch.setattr(
        matrix_pyscf,
        "read_pyscf_output_geometry",
        lambda *args, **kwargs: SimpleNamespace(coordinates_angstrom=np.zeros((2, 3))),
    )
    point = ScanPoint(0, 0.0, np.zeros((2, 3)))

    result = _run_pyscf_scan_point(
        QMScanBackend(
            name="pyscf",
            method="PBE0",
            reference="ROKS",
            basis="def2-SVP",
            multiplicity=2,
        ),
        ("O", "H"),
        point,
        tmp_path / "point",
    )

    assert captured["reference"] == "ROKS"
    assert captured["multiplicity"] == 2
    assert result.energy_hartree == -75.0


def test_pyscf_scan_point_honors_exact_hessian_property(tmp_path, monkeypatch):
    import matrix_pyscf
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_pyscf_scan_point

    captured = {}

    def fake_hessian_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates
        captured.update(kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# generated PySCF Hessian input\n", encoding="utf-8")
        return path

    def reject_point_writer(*args, **kwargs):
        del args, kwargs
        raise AssertionError("an exact Hessian request must use the Hessian writer")

    def fake_run(run_dir, **kwargs):
        del run_dir, kwargs
        output = tmp_path / "pyscf-hessian.out"
        output.write_text("", encoding="utf-8")
        return SimpleNamespace(success=True, output_path=output)

    monkeypatch.setattr(matrix_pyscf, "write_pyscf_hessian_input", fake_hessian_write)
    monkeypatch.setattr(matrix_pyscf, "write_pyscf_point_input", reject_point_writer)
    monkeypatch.setattr(matrix_pyscf, "run_pyscf_job", fake_run)
    monkeypatch.setattr(
        matrix_pyscf,
        "read_pyscf_point_result",
        lambda *args, **kwargs: matrix_pyscf.PySCFPointResult(
            path=tmp_path / "pyscf-hessian.out",
            energy_hartree=-75.0,
            gradient_hartree_per_bohr=np.zeros(6),
            normal_termination=True,
        ),
    )
    monkeypatch.setattr(
        matrix_pyscf,
        "hessian_input_from_pyscf_output",
        lambda *args, **kwargs: SimpleNamespace(cartesian_hessian=np.eye(6)),
    )
    monkeypatch.setattr(
        matrix_pyscf,
        "read_pyscf_output_geometry",
        lambda *args, **kwargs: SimpleNamespace(coordinates_angstrom=np.zeros((2, 3))),
    )

    result = _run_pyscf_scan_point(
        QMScanBackend(
            name="pyscf",
            method="PBE0",
            basis="def2-SVP",
            properties=("energy", "gradient", "hessian"),
        ),
        ("O", "H"),
        ScanPoint(0, 0.0, np.zeros((2, 3))),
        tmp_path / "point",
    )

    assert captured["method"] == "PBE0"
    assert result.hessian_hartree_per_bohr2.shape == (6, 6)
    assert result.execution["gradient_evaluations"] == 1
    assert result.execution["hessian_evaluations"] == 1


def test_gaussian_eom_link_point_uses_ccsd_reference_for_apoc(tmp_path, monkeypatch):
    import matrix_gaussian
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_gaussian_scan_point

    log = tmp_path / "eom.log"
    log.write_text(
        """ NBasis=    20
 SCF Done:  E(RHF) =  -100.0000000000 A.U.
 Final Eigenvalues for Irrep    1:
 Root       Hartree              eV                 nm
   1     0.100000000000     2.721138624599   455.633525000000
   2     0.200000000000     5.442277249198   227.816762500000

 EOM-CCSD transition properties
 Excited State   1:      Singlet-?Sym    2.7211 eV  455.63 nm  f=0.0000
 Right Eigenvector
 Alpha Singles Amplitudes
     I    SymI    A    SymA    Value
     7      1     9      1    0.650000
 Beta  Singles Amplitudes
 Total Energy, E(EOM-CCSD) =  -100.900000000000
 Excited State   2:      Singlet-?Sym    5.4423 eV  227.82 nm  f=0.1000
 Right Eigenvector
 Alpha Singles Amplitudes
     I    SymI    A    SymA    Value
     8      1    10      1    0.620000
 Beta  Singles Amplitudes
 Normal termination of Gaussian 16
""",
        encoding="utf-8",
    )

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates, kwargs
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#p EOMCCSD/STO-3G\n", encoding="utf-8")
        return path

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(
        matrix_gaussian,
        "run_gaussian_job",
        lambda *args, **kwargs: SimpleNamespace(success=True, log_path=log, message=""),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_log_geometry",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("no geometry")),
    )

    result = _run_gaussian_scan_point(
        QMScanBackend(
            name="gaussian",
            method="EOMCCSD=(NStates=2,Root=1)",
            basis="STO-3G",
            electronic_state=1,
            excited_states=2,
            gradient_mode="energy",
            state_tracking="apoc",
        ),
        ("H",),
        ScanPoint(0, 0.0, np.zeros((1, 3))),
        tmp_path / "point",
    )

    assert result.execution["ground_energy_hartree"] == pytest.approx(-101.0)
    assert result.execution["excitation_energies_hartree"] == pytest.approx([0.1, 0.2])
    assert result.execution["energy_protocol_id"] == (
        "gaussian.eom_ccsd.precise_manifold_energy.v1"
    )
    assert result.execution["requested_state_energy_hartree"] == pytest.approx(-100.9)
    assert result.execution["state_fingerprint_representation"] == (
        "gaussian-eom-ccsd-right-alpha-singles-v1"
    )

    fixed_root = _run_gaussian_scan_point(
        QMScanBackend(
            name="gaussian",
            method="EOMCCSD=(NStates=2,Root=2)",
            basis="STO-3G",
            electronic_state=2,
            excited_states=2,
            gradient_mode="energy",
            state_tracking="fixed_root",
        ),
        ("H",),
        ScanPoint(0, 0.0, np.zeros((1, 3))),
        tmp_path / "fixed-root-point",
    )
    assert fixed_root.execution["state_ids"] == [1, 2]
    assert fixed_root.execution["excitation_energies_hartree"] == pytest.approx([0.1, 0.2])
    assert "state_fingerprint_file" not in fixed_root.execution


def test_gaussian_cc_checkpoint_transports_scf_and_amplitudes(tmp_path, monkeypatch):
    from dataclasses import replace

    import matrix_gaussian
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_gaussian_scan_point

    routes = []
    link0_cards = []

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates
        routes.append(str(kwargs["route"]))
        link0_cards.append(tuple(kwargs["link0"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(kwargs["route"]) + "\n", encoding="utf-8")
        return path

    def fake_run(workdir, **kwargs):
        del kwargs
        directory = Path(workdir)
        checkpoint = directory / "gauin.chk"
        checkpoint.write_bytes(b"checkpoint with CC amplitudes")
        log = directory / "gauin.log"
        log.write_text(
            "Recovering and transforming amplitudes from chk file.\n"
            "Amplitudes recovered.\n"
            " DE(Corr)= -0.1 E(Corr)= -1.1\n"
            "Normal termination of Gaussian 16\n",
            encoding="utf-8",
        )
        return SimpleNamespace(success=True, log_path=log, message="")

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(matrix_gaussian, "run_gaussian_job", fake_run)
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            normal_termination=True,
            energy_hartree=-75.0,
            gradient_hartree_per_bohr=None,
            hessian_hartree_per_bohr2=None,
            execution={},
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_log_geometry",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("no geometry")),
    )

    backend = QMScanBackend(
        name="gaussian",
        method="CCSD",
        basis="cc-pVDZ",
        gradient_mode="energy",
        gaussian_native_checkpoint_restart=True,
    )
    central = _run_gaussian_scan_point(
        backend,
        ("H", "H"),
        ScanPoint(0, 0.0, np.zeros((2, 3))),
        tmp_path / "central",
    )
    displaced = _run_gaussian_scan_point(
        replace(backend, restart_artifact=Path(central.execution["restart_artifact"])),
        ("H", "H"),
        ScanPoint(1, 0.001, np.zeros((2, 3))),
        tmp_path / "displaced",
    )

    assert "IOp(9/77=1)" in routes[0]
    assert "Guess=Read" in routes[1]
    assert "IOp(9/77=1)" in routes[1]
    assert "IOp(8/24=1)" in routes[1]
    assert any(card.startswith("%OldChk=") for card in link0_cards[1])
    assert displaced.execution["cc_amplitudes_recovered"] is True
    assert displaced.execution["cc_iterations"] == 1


def test_private_restart_artifact_clone_preserves_source(tmp_path):
    from matrix_link.scan import _clone_or_copy_file

    source = tmp_path / "central.wfu"
    target = tmp_path / "displaced.wfu"
    source.write_bytes(b"central restart state")

    mode = _clone_or_copy_file(source, target)
    target.write_bytes(b"displaced state")

    assert mode in {"clonefile", "reflink", "copy"}
    assert source.read_bytes() == b"central restart state"
    assert target.read_bytes() == b"displaced state"


def test_orca_excited_state_reference_uses_requested_iroot():
    from matrix_link.scan import _orca_excited_state_reference_energy

    requested_s2_energy = -414.626997464863
    excitation_energies = np.asarray([0.130951, 0.175683, 0.193191])
    reference = _orca_excited_state_reference_energy(
        requested_s2_energy,
        np.asarray([1, 2, 3]),
        excitation_energies,
        2,
    )

    assert reference == pytest.approx(requested_s2_energy - excitation_energies[1])
    assert reference + excitation_energies[1] == pytest.approx(requested_s2_energy)


def test_gaussian_tda_route_tracks_requested_root_and_root_space():
    from matrix_link.scan import QMScanBackend, _gaussian_route

    route = _gaussian_route(
        QMScanBackend(
            name="gaussian",
            route="#p TDA=(NStates=6,Root=1) B3LYP/6-31G*",
            method="B3LYP",
            basis="6-31G*",
            electronic_state=2,
            excited_states=10,
        )
    )

    assert "TDA=(NStates=10,Root=2)" in route
    assert route.count("Root=") == 1
    assert route.count("NStates=") == 1


def test_gaussian_link_keeps_restored_force_axes_when_archive_geometry_is_rotated(
    tmp_path, monkeypatch
):
    import matrix_gaussian
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_gaussian_scan_point

    point_coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [-0.3, 0.9, 0.4]], dtype=float
    )
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    backend_coordinates = point_coordinates @ rotation
    restored_gradient = np.asarray(
        [[0.11, -0.07, 0.03], [-0.04, 0.02, -0.08], [0.06, 0.05, 0.01]],
        dtype=float,
    )
    log = tmp_path / "gaussian.log"
    log.write_text("Normal termination of Gaussian 16\n", encoding="utf-8")

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates, kwargs
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#p PBE1PBE/def2SVP Force\n", encoding="utf-8")
        return path

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(
        matrix_gaussian,
        "run_gaussian_job",
        lambda *args, **kwargs: SimpleNamespace(success=True, log_path=log, message=""),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            normal_termination=True,
            energy_hartree=-10.0,
            gradient_hartree_per_bohr=restored_gradient.reshape(-1),
            hessian_hartree_per_bohr2=None,
            execution={},
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_log_geometry",
        lambda *args, **kwargs: SimpleNamespace(coordinates_angstrom=backend_coordinates),
    )

    result = _run_gaussian_scan_point(
        QMScanBackend(
            name="gaussian",
            method="PBE1PBE",
            basis="def2SVP",
            gradient_mode="analytic",
        ),
        ("C", "O", "H"),
        ScanPoint(0, 0.0, point_coordinates),
        tmp_path / "point",
    )

    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        restored_gradient.reshape(-1),
        atol=0.0,
    )
    np.testing.assert_allclose(result.backend_coordinates_angstrom, backend_coordinates)
    assert result.frame_alignment_rms_angstrom < 1.0e-12


def test_gaussian_link_prefers_full_precision_checkpoint_gradient(tmp_path, monkeypatch):
    import matrix_gaussian
    from matrix_gaussian import GaussianPointResult
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_gaussian_scan_point

    captured = {}
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    precise_gradient = np.asarray((0.1234567890123456, 0.0, 0.0, -0.1234567890123456, 0.0, 0.0))
    log = tmp_path / "gaussian.log"
    log.write_text("Normal termination of Gaussian 16\n", encoding="utf-8")

    def fake_write(path, atoms, point_coordinates, **kwargs):
        del atoms, point_coordinates
        captured["link0"] = tuple(kwargs["link0"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#p PBE1PBE/def2SVP Force\n", encoding="utf-8")
        return path

    def fake_run(workdir, **kwargs):
        captured["gaussian_env"] = dict(kwargs["env"])
        (Path(workdir) / "gauin.chk").write_bytes(b"checkpoint")
        Path(kwargs["env"]["GAUSS_OFDEF"]).write_bytes(b"binary arrays")
        return SimpleNamespace(success=True, log_path=log, message="")

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(matrix_gaussian, "run_gaussian_job", fake_run)
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_point_result",
        lambda *args, **kwargs: GaussianPointResult(
            path=log,
            energy_hartree=-1.0,
            gradient_hartree_per_bohr=np.round(precise_gradient, 6),
            normal_termination=True,
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_faf_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            cartesian_gradient_hartree_per_bohr=precise_gradient,
            cartesian_coordinates_bohr=coordinates / 0.52917721092,
            total_energy_hartree=-1.0000000000001234,
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_log_geometry",
        lambda *args, **kwargs: SimpleNamespace(coordinates_angstrom=coordinates),
    )

    result = _run_gaussian_scan_point(
        QMScanBackend(
            name="gaussian",
            method="PBE1PBE",
            basis="def2SVP",
            gradient_mode="analytic",
        ),
        ("H", "H"),
        ScanPoint(0, 0.0, coordinates),
        tmp_path / "point",
    )

    assert "%Chk=gauin.chk" in captured["link0"]
    assert captured["gaussian_env"]["GAUSS_OFDEF"].endswith("/point/gauin.faf")
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr, precise_gradient)
    assert result.energy_hartree == -1.0000000000001234
    assert result.execution["derivative_transport_lossless_float64"] is True
    assert result.execution["derivative_transport"] == "gaussian_inprocess_faf_float64"
    assert result.execution["derivative_extraction_mode"] == "inprocess_faf"
    assert "derivative_transport_significant_digits" not in result.execution
    assert Path(result.execution["derivative_transport_artifact"]).is_file()


def test_gaussian_initial_density_projection_runs_inside_first_high_level_job(
    tmp_path, monkeypatch
):
    import matrix_gaussian
    import matrix_link.scan as scan_module
    from matrix_gaussian import GaussianPointResult
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_gaussian_scan_point

    captured = {}
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    gradient = np.asarray((0.01, 0.0, 0.0, -0.01, 0.0, 0.0))
    lower_rung = tmp_path / "hf_sto3g.chk"
    lower_rung.write_bytes(b"lower rung")
    log = tmp_path / "gaussian.log"
    log.write_text("Normal termination of Gaussian 16\n", encoding="utf-8")

    def fake_write(path, atoms, point_coordinates, **kwargs):
        del atoms, point_coordinates
        captured["route"] = kwargs["route"]
        captured["link0"] = tuple(kwargs["link0"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#p PBE1PBE/def2SVP Force\n", encoding="utf-8")
        return path

    def fake_run(workdir, **kwargs):
        (Path(workdir) / "gauin.chk").write_bytes(b"high level")
        Path(kwargs["env"]["GAUSS_OFDEF"]).write_bytes(b"binary arrays")
        return SimpleNamespace(success=True, log_path=log, message="")

    monkeypatch.setattr(matrix_gaussian, "write_gaussian_point_input", fake_write)
    monkeypatch.setattr(matrix_gaussian, "run_gaussian_job", fake_run)
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_point_result",
        lambda *args, **kwargs: GaussianPointResult(
            path=log,
            energy_hartree=-1.0,
            gradient_hartree_per_bohr=gradient,
            normal_termination=True,
        ),
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_faf_point_result",
        lambda *args, **kwargs: SimpleNamespace(
            cartesian_gradient_hartree_per_bohr=gradient,
            cartesian_coordinates_bohr=coordinates / 0.52917721092,
            total_energy_hartree=-1.0,
        ),
    )
    monkeypatch.setattr(
        scan_module,
        "_prepare_gaussian_joint_scf_guess",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("the initial density must not use a separate projection job")
        ),
    )

    result = _run_gaussian_scan_point(
        QMScanBackend(
            name="gaussian",
            method="PBE1PBE",
            basis="def2SVP",
            gradient_mode="analytic",
            initial_scf_density_artifact=lower_rung,
        ),
        ("H", "H"),
        ScanPoint(0, 0.0, coordinates),
        tmp_path / "point",
    )

    assert "Guess=(Read,NoFock,Translate,Project)" in captured["route"]
    assert f"%OldChk={lower_rung.resolve()}" in captured["link0"]
    assert result.execution["scf_state_reuse"] == "lower_rung_density_seed_projected"
    assert result.execution["wall_time_seconds_scf_guess_preparation"] == 0.0


def test_gaussian_same_basis_reuse_needs_no_auxiliary_projection_job(tmp_path, monkeypatch):
    import matrix_gaussian
    import matrix_link.scan as scan_module
    from matrix_link.scan import QMScanBackend, _prepare_gaussian_joint_scf_guess

    checkpoints = (tmp_path / "first.chk", tmp_path / "second.chk")
    fafs = (tmp_path / "first.faf", tmp_path / "second.faf")
    for path in (*checkpoints, *fafs):
        path.write_bytes(b"fixture")

    coordinates = {
        fafs[0]: np.asarray(((0.0, 0.0, -0.35), (0.0, 0.0, 0.35))),
        fafs[1]: np.asarray(((0.0, 0.0, -0.36), (0.0, 0.0, 0.36))),
    }
    identity = np.eye(2)
    density = np.diag((1.0, 0.0))
    fock = np.diag((-0.8, 0.2))
    arrays = {
        "ALPHA MO COEFFICIENTS": identity,
        "ALPHA DENSITY MATRIX": density,
        "ALPHA FOCK MATRIX": fock,
    }
    captured = {}

    monkeypatch.setattr(
        scan_module,
        "_gaussian_cached_faf_path",
        lambda checkpoint: fafs[checkpoints.index(Path(checkpoint))],
    )
    monkeypatch.setattr(
        matrix_gaussian,
        "read_gaussian_faf_point_result",
        lambda path: SimpleNamespace(
            atomic_numbers=np.asarray((1, 1)),
            cartesian_coordinates_bohr=coordinates[Path(path)] / 0.52917721092,
        ),
    )
    monkeypatch.setattr(matrix_gaussian, "read_gaussian_binary_arrays", lambda path: arrays)
    monkeypatch.setattr(matrix_gaussian, "gaussian_array_matrix", np.asarray)
    monkeypatch.setattr(
        matrix_gaussian,
        "overlap_from_complete_orbitals",
        lambda orbitals: identity,
    )

    def fake_inject(state, **kwargs):
        captured["state"] = state
        captured.update(kwargs)
        output = Path(kwargs["output_checkpoint"])
        output.write_bytes(b"guess")
        return output

    monkeypatch.setattr(matrix_gaussian, "inject_gaussian_projected_state", fake_inject)
    monkeypatch.setattr(
        matrix_gaussian,
        "run_gaussian_job",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("same-basis reuse must not launch Gaussian")
        ),
    )

    result = _prepare_gaussian_joint_scf_guess(
        QMScanBackend(name="gaussian", method="PBE1PBE", basis="def2SVP"),
        ("H", "H"),
        np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))),
        checkpoints,
        tmp_path / "guess",
    )

    assert result.projection_count == 0
    assert result.status.startswith("same_basis")
    assert Path(captured["template_faf"]) == fafs[-1]
    np.testing.assert_allclose(captured["state"].density_alpha, density, atol=1.0e-14)
    np.testing.assert_allclose(captured["state"].fock_alpha, fock, atol=1.0e-14)
    assert any("same_basis_identity_transport" in item for item in result.events)


@pytest.mark.parametrize(
    ("tier", "expected"),
    [
        ("coarse", "SCF=Conver=6 Integral=SG1Grid IOp(7/127=6)"),
        ("initial", "SCF=Conver=6 Integral=FineGrid IOp(7/127=6)"),
        ("intermediate", "SCF=Conver=7 Integral=FineGrid IOp(7/127=7)"),
        ("final", "SCF=Conver=8 Integral=UltraFineGrid IOp(7/127=8)"),
    ],
)
def test_gaussian_adaptive_accuracy_routes_are_frozen(tier, expected):
    from matrix_link.scan import QMScanBackend, _gaussian_route

    route = _gaussian_route(
        QMScanBackend(
            name="gdv",
            method="PBE0-D3BJ",
            basis="def2-SVP",
            route="#p Force",
            gaussian_accuracy_tier=tier,
        )
    )

    assert expected in route
    assert "Pop=CM5" in route


def test_scalar_energy_finite_difference_explicitly_authorizes_scf_tight():
    from matrix_link.scan import QMScanBackend, _gaussian_route, _gaussian_route_override

    backend = QMScanBackend(
        name="gdv",
        method="MP2(FC)",
        basis="Gen",
        route="#p Force",
        gradient_mode="energy",
        finite_difference_energy_scf_tight=True,
    )
    route = _gaussian_route(backend)
    assert "SCF=Tight" in route
    assert route.endswith("Pop=CM5")
    assert "NoSymm" not in route
    override = _gaussian_route_override(backend, route)
    assert override is not None
    assert "tight" in override.allowed_rules
    assert "nosymm" not in override.allowed_rules


def test_gaussian_two_level_schedule_is_fixed_by_point_index(tmp_path):
    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_link.scan import QMScanBackend, ScanPoint

    service = object.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(
        name="gdv",
        method="PBE0-D3BJ",
        basis="def2-SVP",
    )
    service._gaussian_first_point_relaxed_accuracy = True
    service._adaptive_electronic_accuracy = False
    observed = []

    def evaluate(point, *, backend_override, **_kwargs):
        observed.append((point.index, backend_override.gaussian_accuracy_tier))
        return SimpleNamespace()

    service._evaluate_builtin_backend = evaluate
    coordinates = np.zeros((1, 3))
    for index in (0, 1, 7):
        service._evaluate_builtin_backend_with_state_following(
            ScanPoint(index, 0.0, coordinates),
            tag=f"point-{index}",
        )

    assert observed == [(0, "initial"), (1, "final"), (7, "final")]


def test_gaussian_adaptive_accuracy_rejects_competing_route_ownership():
    from matrix_link.scan import QMScanBackend, _gaussian_route

    with pytest.raises(ValueError, match="owns SCF=, Integral="):
        _gaussian_route(
            QMScanBackend(
                name="gdv",
                method="PBE0-D3BJ",
                basis="def2-SVP",
                route="#p Force Integral=UltraFineGrid",
                gaussian_accuracy_tier="coarse",
            )
        )


def test_gaussian_adaptive_accuracy_can_skip_obsolete_intermediate_tier():
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service._adaptive_electronic_accuracy = True
    service._electronic_accuracy_tier = "coarse"
    service.settings = SimpleNamespace(
        max_force_tolerance=4.5e-4,
        freeze_inactive_sonic=False,
    )
    service.coordinate_model = SimpleNamespace(kind="sonic")
    accepted = []
    evaluated_tiers = []

    def make_evaluation(max_gradient):
        return SimpleNamespace(
            q=np.array([0.0]),
            coordinates_angstrom=np.zeros((1, 3)),
            result=SimpleNamespace(gradient_hartree_per_bohr=np.array([max_gradient, 0.0, 0.0])),
        )

    refinements = iter((make_evaluation(1.0e-3),))
    service.accept_electronic_state = accepted.append

    def evaluate(*_args, **kwargs):
        evaluated_tiers.append((service._electronic_accuracy_tier, kwargs))
        return next(refinements)

    service.evaluate = evaluate
    refined, promoted = service.refine_accepted_electronic_accuracy(
        make_evaluation(1.0e-3),
        tag="accepted",
    )

    assert promoted
    assert refined.result.gradient_hartree_per_bohr[0] == pytest.approx(1.0e-3)
    assert service._electronic_accuracy_tier == "final"
    assert [tier for tier, _kwargs in evaluated_tiers] == ["final"]
    assert len(accepted) == 1
    assert all(not kwargs["use_cache"] for _tier, kwargs in evaluated_tiers)


@pytest.mark.parametrize(
    ("max_atomic_force", "expected_tier"),
    [
        (1.0e-2, "coarse"),
        (3.0e-3, "intermediate"),
        (1.0e-3, "final"),
    ],
)
def test_gaussian_initial_accuracy_uses_existing_lower_rung_force(
    max_atomic_force,
    expected_tier,
):
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service._adaptive_electronic_accuracy = True
    service._electronic_accuracy_tier = "coarse"
    service.settings = SimpleNamespace(
        max_force_tolerance=4.5e-4,
        freeze_inactive_sonic=False,
    )
    service.coordinate_model = SimpleNamespace(kind="sonic")
    service.reference_coordinates = np.zeros((1, 3))

    service.initialize_electronic_accuracy_tier(np.array([max_atomic_force, 0.0, 0.0]))

    assert service._electronic_accuracy_tier == expected_tier


def test_gaussian_accuracy_switch_ignores_frozen_sonic_force_components():
    from matrix_link.optimizer import GeometryEvaluationService

    service = object.__new__(GeometryEvaluationService)
    service.settings = SimpleNamespace(freeze_inactive_sonic=True)
    service.coordinate_model = SimpleNamespace(kind="sonic")
    service.coordinate_directions = lambda _coordinates: np.array([[1.0, 0.0, 0.0]])

    max_force = service._electronic_accuracy_max_force(
        np.array([1.0e-4, 2.0e-2, 3.0e-2]),
        np.zeros((1, 3)),
    )

    assert max_force == pytest.approx(1.0e-4)


def test_gaussian_scf_history_advances_only_through_accepted_service_hook(tmp_path):
    from threading import Lock

    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_link.scan import PointEvaluationResult, QMScanBackend, ScanPoint

    checkpoint = tmp_path / "accepted.chk"
    checkpoint.write_bytes(b"checkpoint")
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(
        name="gaussian",
        method="PBE1PBE",
        basis="def2SVP",
        reuse_density_projection=True,
    )
    service._lock = Lock()
    service._accepted_scf_restart_artifacts = []
    service._state_reference = None
    accepted = SimpleNamespace(
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
            execution={"restart_artifact": str(checkpoint)},
        )
    )

    # Merely evaluating/rejecting a point never calls this hook.  Only the
    # optimizer's accepted branch advances the reusable checkpoint history.
    assert service._accepted_scf_restart_artifacts == []
    service.accept_electronic_state(accepted)
    assert service._accepted_scf_restart_artifacts == [checkpoint.resolve()]

    captured = {}

    def evaluate(point, **kwargs):
        captured["backend"] = kwargs["backend_override"]
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=-1.0,
        )

    service._evaluate_builtin_backend = evaluate
    service._evaluate_builtin_backend_with_state_following(
        ScanPoint(1, 0.0, np.zeros((1, 3))),
        tag="trial",
        requested_properties=("energy", "gradient"),
    )
    assert captured["backend"].restart_history_artifacts == (checkpoint.resolve(),)


def test_nwchem_database_restart_advances_only_after_accepted_step(tmp_path):
    from threading import Lock

    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_link.scan import PointEvaluationResult, QMScanBackend, ScanPoint

    database = tmp_path / "accepted.db"
    database.write_bytes(b"nwchem-rtdb")
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(name="nwchem", method="PBE0", basis="def2-SVP")
    service._lock = Lock()
    service._accepted_scf_restart_artifacts = []
    service._state_reference = None
    accepted = SimpleNamespace(
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
            execution={"restart_artifact": str(database)},
        )
    )

    captured = {}

    def evaluate(point, **kwargs):
        captured["backend"] = kwargs["backend_override"]
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=-1.0,
        )

    service._evaluate_builtin_backend = evaluate
    service._evaluate_builtin_backend_with_state_following(
        ScanPoint(1, 0.0, np.zeros((1, 3))),
        tag="rejected-trial",
        requested_properties=("energy", "gradient"),
    )
    assert service._accepted_scf_restart_artifacts == []
    assert captured["backend"].restart_artifact is None

    service.accept_electronic_state(accepted)
    service._evaluate_builtin_backend_with_state_following(
        ScanPoint(2, 0.0, np.zeros((1, 3))),
        tag="next-trial",
        requested_properties=("energy", "gradient"),
    )
    assert captured["backend"].restart_artifact == database.resolve()


def test_gaussian_lower_rung_density_seed_is_one_shot_and_not_history(tmp_path):
    from threading import Lock

    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_link.scan import PointEvaluationResult, QMScanBackend, ScanPoint

    lower_rung = tmp_path / "hf_sto3g.chk"
    lower_rung.write_bytes(b"checkpoint")
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.backend = QMScanBackend(
        name="gaussian",
        method="PBE1PBE",
        basis="def2SVP",
        reuse_density_projection=False,
        initial_scf_density_artifact=lower_rung,
    )
    service._lock = Lock()
    service._accepted_scf_restart_artifacts = []
    service._initial_scf_density_seed_used = False
    service._state_reference = None
    captured = []

    def evaluate(point, **kwargs):
        captured.append(kwargs["backend_override"])
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=-1.0,
        )

    service._evaluate_builtin_backend = evaluate
    for index in range(2):
        service._evaluate_builtin_backend_with_state_following(
            ScanPoint(index, 0.0, np.zeros((1, 3))),
            tag=f"trial_{index}",
            requested_properties=("energy", "gradient"),
        )

    assert captured[0].initial_scf_density_artifact == lower_rung
    assert captured[0].restart_history_artifacts == ()
    assert captured[1].initial_scf_density_artifact is None
    assert captured[1].restart_history_artifacts == ()


def test_backend_independent_full_precision_derivative_artifact_round_trips(tmp_path):
    from matrix_link.scan import (
        PointEvaluationResult,
        ScanPoint,
        _prefer_full_precision_derivative_artifact,
        write_full_precision_derivative_artifact,
    )

    point = ScanPoint(3, 0.0, np.zeros((2, 3)))
    gradient = np.asarray(
        [
            0.1234567890123456,
            -0.2345678901234567,
            0.3456789012345678,
            -0.4567890123456789,
            0.5678901234567891,
            -0.6789012345678912,
        ]
    )
    hessian = np.diag(np.linspace(-0.1234567890123456, 0.6543210987654321, 6))
    write_full_precision_derivative_artifact(
        tmp_path / "matrix_derivatives.json",
        energy_hartree=-75.12345678901234,
        gradient_hartree_per_bohr=gradient,
        hessian_hartree_per_bohr2=hessian,
    )

    updated = _prefer_full_precision_derivative_artifact(
        PointEvaluationResult(
            point_index=3,
            displacement=0.0,
            energy_hartree=-75.123457,
            gradient_hartree_per_bohr=np.round(gradient, 8),
        ),
        point,
        tmp_path,
    )

    assert updated.energy_hartree == -75.12345678901234
    np.testing.assert_array_equal(updated.gradient_hartree_per_bohr, gradient)
    np.testing.assert_array_equal(updated.hessian_hartree_per_bohr2, hessian)
    assert updated.execution["derivative_transport_lossless_float64"] is True


def test_link_point_result_round_trips_cm5_charges(tmp_path):
    from matrix_link.scan import PointEvaluationResult, read_point_result, write_point_result

    path = tmp_path / "point.json"
    expected = np.asarray((-0.42, 0.21, 0.21))
    write_point_result(
        path,
        PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
            cm5_charges=expected,
        ),
    )

    observed = read_point_result(path)
    np.testing.assert_array_equal(observed.cm5_charges, expected)
