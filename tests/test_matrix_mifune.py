from __future__ import annotations

import itertools
import json
import numpy as np
import pytest


def test_dmso_exppe_pair_repulsion_at_contact_and_radial_gradient():
    from matrix_mifune.dmso_bordat import _exppe_pair_value_derivative

    r_min = np.asarray([7.0])
    epsilon = np.asarray([0.0003])
    alpha = np.asarray([np.sqrt(160.0)])
    contact, _ = _exppe_pair_value_derivative(
        np.asarray([0.0]), r_min, epsilon, alpha
    )
    expected = epsilon * (np.exp(alpha) - 3.0 * np.exp(alpha / 2.0))
    np.testing.assert_allclose(contact, expected, rtol=1.0e-12)
    assert contact[0] > 0.0
    distance = np.asarray([0.4 * r_min[0]])
    value, derivative = _exppe_pair_value_derivative(distance, r_min, epsilon, alpha)
    step = 1.0e-5
    plus, _ = _exppe_pair_value_derivative(distance + step, r_min, epsilon, alpha)
    minus, _ = _exppe_pair_value_derivative(distance - step, r_min, epsilon, alpha)
    np.testing.assert_allclose(derivative, (plus - minus) / (2.0 * step), rtol=1.0e-8)
    assert value[0] > 0.0


def test_mifune_workflow_translates_representation_config_once():
    from matrix_mifune.workflow import _representation_request_from_config

    request = _representation_request_from_config(
        {"representation": {"mode": "PERIODIC_EMBEDDING", "purpose": "GLOBAL_PES"}}
    )
    assert request is not None
    assert request.mode == "PERIODIC_EMBEDDING"
    assert request.purpose == "GLOBAL_PES"

    with pytest.raises(ValueError, match="must be a mapping"):
        _representation_request_from_config({"representation": "scalar"})


def test_mifune_trajectory_records_representation_metadata():
    from matrix_mifune import CartesianState, VelocityVerlet, run_dynamics

    class Evaluator:
        def energy_gradient(self, coordinates_bohr):
            from matrix_mifune import AnalyticEvaluation
            return AnalyticEvaluation(0.0, np.zeros_like(coordinates_bohr))

    state = CartesianState(
        coordinates_bohr=np.zeros((1, 3)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    trajectory = run_dynamics(
        state, VelocityVerlet(1.0e-4), Evaluator(), steps=1,
    )
    assert trajectory.metadata["representation_mode"] == "CARTESIAN"


def test_mifune_runner_accepts_only_shared_continuous_sampling_requests():
    from matrix_mifune import validate_sampling_representation
    from matrix_smith import RepresentationRequest

    request = RepresentationRequest(
        mode="PERIODIC_EMBEDDING", purpose="GLOBAL_PES", continuous=True
    )
    assert validate_sampling_representation(request) is request

    with pytest.raises(ValueError, match="GLOBAL_PES or RIGID_EXPLORATION"):
        validate_sampling_representation(
            RepresentationRequest(mode="SCALAR", purpose="LOCAL_OPTIMIZATION")
        )

from matrix_mifune import (
    BUFFER,
    FLEXIBLE,
    RIGID,
    AdaptiveSolventShells,
    KB_HARTREE_PER_KELVIN,
    AnalyticEvaluation,
    BAOABLangevin,
    CSVRVelocityVerlet,
    CartesianEllipsoidalReflectingBoundary,
    CartesianState,
    CollectiveVariableBiasedEvaluator,
    DistanceConstraint,
    DynamicsRequirements,
    EvaluatorCapabilities,
    MultiResolutionShells,
    MultipleTimeStepSchedule,
    ReversibleRESPA,
    RigidBodyBAOABLangevin,
    RigidBodyCollisionGuard,
    RigidBodyEllipsoidalReflectingBoundary,
    RigidBodyState,
    RigidBodyTopology,
    RigidBodyVelocityVerlet,
    UmbrellaRestraint,
    VelocityVerlet,
    WellTemperedMetadynamics,
    analyze_checkpoint_ensemble,
    analyze_energy_conservation,
    quaternion_from_rotation_matrix,
    quaternion_from_rotation_vector,
    quaternion_rotation_matrix,
    run_dynamics,
    run_configured_dynamics,
    run_replica_dynamics,
    summarize_replica_progress,
)
from matrix_chem import evaluate_collective_variable


def test_mifune_public_facade_is_unique_and_resolvable() -> None:
    import matrix_mifune

    assert len(matrix_mifune.__all__) == len(set(matrix_mifune.__all__))
    assert all(hasattr(matrix_mifune, name) for name in matrix_mifune.__all__)


def test_multiple_time_step_schedule_is_nested_and_restartable() -> None:
    schedule = MultipleTimeStepSchedule(
        ("flexible", "rigid", "coarse-grained"),
        (0.5, 2.0, 8.0),
    )
    assert schedule.nesting_ratios == (4, 4)
    assert schedule.evaluations_per_outer_step() == {
        "flexible": 16,
        "rigid": 4,
        "coarse-grained": 1,
    }
    assert (
        MultipleTimeStepSchedule.from_state_dict(schedule.state_dict())
        == schedule
    )
    with pytest.raises(ValueError, match="ratios"):
        MultipleTimeStepSchedule(("fast", "slow"), (0.6, 2.0))


class _HarmonicComponent:
    def __init__(self, stiffness: float) -> None:
        self.stiffness = float(stiffness)
        self.calls = 0

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        self.calls += 1
        return AnalyticEvaluation(
            0.5 * self.stiffness * float(np.sum(coordinates_bohr**2)),
            self.stiffness * coordinates_bohr,
        )


def _one_particle_state(
    coordinate: float = 0.7,
    velocity: float = -0.2,
) -> CartesianState:
    return CartesianState(
        coordinates_bohr=np.asarray([[coordinate, 0.0, 0.0]]),
        velocities_bohr_per_atomic_time=np.asarray([[velocity, 0.0, 0.0]]),
        masses_electron=np.asarray([1.0]),
        mobile_atoms=np.asarray([True]),
    )


def test_reversible_respa_matches_verlet_for_one_force_level() -> None:
    component = _HarmonicComponent(0.03)
    state = _one_particle_state()
    respa = ReversibleRESPA(
        MultipleTimeStepSchedule(("all",), (0.001,)),
        {"all": component},
    )
    verlet = VelocityVerlet.from_femtoseconds(0.001)
    expected, _ = verlet.step(state, _HarmonicComponent(0.03))
    actual, diagnostics = respa.step(state)
    assert np.allclose(actual.coordinates_bohr, expected.coordinates_bohr)
    assert np.allclose(
        actual.velocities_bohr_per_atomic_time,
        expected.velocities_bohr_per_atomic_time,
    )
    assert actual.energy_hartree == pytest.approx(expected.energy_hartree)
    assert diagnostics.total_energy_hartree == pytest.approx(
        expected.energy_hartree
        + 0.5
        * float(
            np.sum(
                expected.masses_electron[:, None]
                * expected.velocities_bohr_per_atomic_time**2
            )
        )
    )


def test_reversible_respa_is_time_reversible_and_uses_nested_clocks() -> None:
    fast = _HarmonicComponent(0.02)
    slow = _HarmonicComponent(0.01)
    integrator = ReversibleRESPA(
        MultipleTimeStepSchedule(("fast", "slow"), (0.001, 0.004)),
        {"fast": fast, "slow": slow},
    )
    initial = _one_particle_state()
    forward, _ = integrator.step(initial)
    reversed_state = CartesianState(
        coordinates_bohr=forward.coordinates_bohr,
        velocities_bohr_per_atomic_time=-forward.velocities_bohr_per_atomic_time,
        masses_electron=forward.masses_electron,
        mobile_atoms=forward.mobile_atoms,
    )
    backward, _ = integrator.step(reversed_state)
    assert np.allclose(
        backward.coordinates_bohr,
        initial.coordinates_bohr,
        atol=2.0e-14,
    )
    assert np.allclose(
        backward.velocities_bohr_per_atomic_time,
        -initial.velocities_bohr_per_atomic_time,
        atol=2.0e-14,
    )
    assert fast.calls == 10
    assert slow.calls == 4


def test_reversible_respa_projects_constraints_at_nested_kicks() -> None:
    constraint = DistanceConstraint(0, 1, 1.0)
    state = CartesianState(
        coordinates_bohr=np.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        velocities_bohr_per_atomic_time=np.asarray(
            [[0.0, 0.03, 0.0], [0.0, -0.03, 0.0]]
        ),
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
    )
    integrator = ReversibleRESPA(
        MultipleTimeStepSchedule(("fast", "slow"), (0.001, 0.002)),
        {
            "fast": _HarmonicComponent(0.02),
            "slow": _HarmonicComponent(0.01),
        },
        constraints=(constraint,),
    )
    updated, diagnostics = integrator.step(state)
    assert np.linalg.norm(
        updated.coordinates_bohr[0] - updated.coordinates_bohr[1]
    ) == pytest.approx(1.0, abs=1.0e-10)
    relative = (
        updated.velocities_bohr_per_atomic_time[0]
        - updated.velocities_bohr_per_atomic_time[1]
    )
    bond = updated.coordinates_bohr[0] - updated.coordinates_bohr[1]
    assert float(np.dot(relative, bond)) == pytest.approx(0.0, abs=1.0e-12)
    assert diagnostics.maximum_constraint_error_bohr <= 1.0e-10


def test_reversible_respa_energy_error_converges_with_clock_refinement() -> None:
    initial = _one_particle_state()

    def maximum_error(fast_step: float, slow_step: float, steps: int) -> float:
        integrator = ReversibleRESPA(
            MultipleTimeStepSchedule(
                ("fast", "slow"),
                (fast_step, slow_step),
            ),
            {
                "fast": _HarmonicComponent(0.02),
                "slow": _HarmonicComponent(0.01),
            },
        )
        state = initial
        reference_energy = (
            0.5 * 0.03 * float(np.sum(state.coordinates_bohr**2))
            + 0.5
            * float(
                np.sum(
                    state.masses_electron[:, None]
                    * state.velocities_bohr_per_atomic_time**2
                )
            )
        )
        errors = []
        for _ in range(steps):
            state, diagnostics = integrator.step(state)
            errors.append(abs(diagnostics.total_energy_hartree - reference_energy))
        return max(errors)

    coarse = maximum_error(0.002, 0.008, 100)
    fine = maximum_error(0.001, 0.004, 200)
    assert fine < 0.3 * coarse


def test_running_replica_monitor_is_provisional_and_sampler_neutral(tmp_path):
    records = [
        {
            "event": "progress",
            "completed_steps": 100 + index * 10,
            "total_steps": 400,
            "production_steps_completed": 50 + index * 10,
            "saved_frames": 5 + index,
            "temperature_kelvin": 295.0 + 5.0 * index,
            "elapsed_seconds": 20.0,
            "pair_list_rebuilds": 2,
            "pair_list_reuses": 98,
            "fmm_backend": "fmm",
        }
        for index in range(2)
    ]
    progress = summarize_replica_progress(records)
    assert progress.replica_count == 2
    assert progress.completed_steps_mean == pytest.approx(105.0)
    assert progress.electrostatic_backends == ("fmm",)
    assert progress.pair_list_reuse_fraction == pytest.approx(0.98)

    checkpoints = []
    for index in range(2):
        path = tmp_path / f"replica-{index + 1:02d}.npz.partial"
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                sample_temperature_kelvin=np.asarray(
                    [296.0, 298.0, 300.0, 302.0]
                )
                + index,
                sample_energy_kcal_per_mol=np.asarray(
                    [-20.0, -19.0, -18.0, -17.0]
                ),
            )
        checkpoints.append(path)
    diagnostic = analyze_checkpoint_ensemble(
        checkpoints,
        target_temperature_kelvin=298.15,
        particle_count=2,
    )
    assert diagnostic.replica_count == 2
    assert diagnostic.sampled_frames == 8
    assert diagnostic.temperature_mean_kelvin == pytest.approx(299.5)


def test_multi_resolution_shells_support_coarse_graining_and_continuum() -> None:
    policy = MultiResolutionShells(
        ("flexible", "rigid", "coarse-grained", "continuum"),
        (4.0, 8.0, 12.0),
        (2.0, 2.0, 2.0),
    )
    centers = np.asarray(
        ((2.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 0.0, 0.0),
         (12.0, 0.0, 0.0), (14.0, 0.0, 0.0))
    )
    result = policy.assign(centers, np.zeros((1, 3)))
    assert result.labels == ("flexible", "rigid", "coarse-grained", "continuum")
    assert np.allclose(np.sum(result.weights, axis=1), 1.0)
    assert result.weights[0].tolist() == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert result.weights[1].tolist() == pytest.approx((0.5, 0.5, 0.0, 0.0))
    assert result.weights[2].tolist() == pytest.approx((0.0, 0.5, 0.5, 0.0))
    assert result.weights[3].tolist() == pytest.approx((0.0, 0.0, 0.5, 0.5))
    assert result.weights[4].tolist() == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_adaptive_solvent_shells_are_c2_and_restartable() -> None:
    policy = AdaptiveSolventShells(4.0, 4.0, 0.25)
    centers = np.asarray(((0.0, 0.0, 0.0), (6.0, 0.0, 0.0), (9.0, 0.0, 0.0)))
    assignment = policy.assign(centers, np.zeros((1, 3)))
    assert assignment.region.tolist() == [FLEXIBLE, BUFFER, RIGID]
    assert assignment.flexible_weight.tolist() == pytest.approx((1.0, 0.5, 0.0))
    assert assignment.rigid_constraints_active.tolist() == [False, False, True]
    restored = type(assignment).from_state_dict(assignment.state_dict())
    assert np.array_equal(restored.region, assignment.region)
    # Hysteresis retains the constraint just inside the nominal outer radius.
    returning = policy.assign(
        np.asarray(((0.0, 0.0, 0.0), (6.0, 0.0, 0.0), (7.9, 0.0, 0.0))),
        np.zeros((1, 3)),
        previous=assignment,
    )
    assert returning.rigid_constraints_active.tolist() == [False, False, True]
    released = policy.assign(
        np.asarray(((0.0, 0.0, 0.0), (6.0, 0.0, 0.0), (7.7, 0.0, 0.0))),
        np.zeros((1, 3)),
        previous=returning,
    )
    assert released.rigid_constraints_active.tolist() == [False, False, False]


class HarmonicEvaluator:
    def __init__(self, force_constant: float = 1.0):
        self.force_constant = float(force_constant)

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(
            0.5 * self.force_constant * float(np.sum(coordinates**2)),
            self.force_constant * coordinates,
        )


class ZeroEvaluator:
    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(0.0, np.zeros_like(coordinates))


class PersistentLargeSystemEvaluator(ZeroEvaluator):
    mifune_capabilities = EvaluatorCapabilities(
        persistent_long_range=True,
        dynamic_pair_list=True,
        thread_safe=False,
        backend="test-persistent-fmm-pair-list",
    )


def test_collective_variable_gradients_are_analytic_and_translation_invariant():
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.1, 0.0), (2.7, 0.3, 0.2))
    )
    definition = {
        "name": "OH--O",
        "kind": "hydrogen-bond",
        "donor": 1,
        "hydrogen": 2,
        "acceptor": 3,
    }
    result = evaluate_collective_variable(
        definition,
        coordinates,
        require_gradient=True,
    )
    assert result.gradient_per_angstrom is not None
    np.testing.assert_allclose(
        np.sum(result.gradient_per_angstrom, axis=0),
        0.0,
        atol=1.0e-12,
    )
    numerical = np.zeros_like(coordinates)
    step = 1.0e-6
    for atom in range(len(coordinates)):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                evaluate_collective_variable(definition, plus).value
                - evaluate_collective_variable(definition, minus).value
            ) / (2.0 * step)
    np.testing.assert_allclose(
        result.gradient_per_angstrom,
        numerical,
        atol=2.0e-7,
        rtol=2.0e-6,
    )


def test_umbrella_and_well_tempered_metadynamics_share_one_cv_contract():
    variables = (
        {"name": "separation", "kind": "distance", "atoms": [1, 2]},
    )
    metadynamics = WellTemperedMetadynamics(
        ("separation",),
        (0.2,),
        initial_height_hartree=0.001,
        deposition_stride=1,
        temperature_kelvin=300.0,
        bias_factor=8.0,
    )
    evaluator = CollectiveVariableBiasedEvaluator(
        ZeroEvaluator(),
        variables,
        umbrellas=(
            UmbrellaRestraint(
                "separation",
                center=1.5,
                force_constant_hartree=0.2,
            ),
        ),
        metadynamics=(metadynamics,),
    )
    coordinates_bohr = np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    first = evaluator.energy_gradient(coordinates_bohr)
    distance_angstrom = 2.0 * 0.529177210903
    assert first.energy_hartree == pytest.approx(
        0.5 * 0.2 * (distance_angstrom - 1.5) ** 2
    )
    assert first.gradient_hartree_per_bohr[0, 0] == pytest.approx(
        -0.2 * (distance_angstrom - 1.5) * 0.529177210903
    )
    state = CartesianState(
        coordinates_bohr=coordinates_bohr,
        velocities_bohr_per_atomic_time=np.zeros_like(coordinates_bohr),
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
        energy_hartree=first.energy_hartree,
        gradient_hartree_per_bohr=first.gradient_hartree_per_bohr,
        step=1,
    )
    invalidated = evaluator.on_step_complete(state)
    assert len(metadynamics.hills) == 1
    assert invalidated.energy_hartree is None
    assert invalidated.gradient_hartree_per_bohr is None
    second = evaluator.energy_gradient(coordinates_bohr)
    assert second.energy_hartree == pytest.approx(first.energy_hartree + 0.001)
    saved = evaluator.state_dict()
    restored_bias = WellTemperedMetadynamics(
        ("separation",),
        (0.2,),
        initial_height_hartree=0.001,
        deposition_stride=1,
        temperature_kelvin=300.0,
        bias_factor=8.0,
    )
    restored = CollectiveVariableBiasedEvaluator(
        ZeroEvaluator(),
        variables,
        metadynamics=(restored_bias,),
    )
    restored.load_state_dict(saved)
    assert restored_bias.state_dict()["hills"] == metadynamics.state_dict()["hills"]

    trajectory = run_dynamics(
        CartesianState(
            coordinates_bohr=coordinates_bohr,
            velocities_bohr_per_atomic_time=np.zeros_like(coordinates_bohr),
            masses_electron=np.ones(2),
            mobile_atoms=np.ones(2, dtype=bool),
        ),
        VelocityVerlet(1.0e-4),
        restored,
        steps=1,
    )
    assert len(restored_bias.hills) == 2
    assert trajectory.final_state.gradient_hartree_per_bohr is None
    assert trajectory.sampled_bias_records[0]["collective_variables"][
        "separation"
    ] == pytest.approx(distance_angstrom)


def test_combined_umbrella_and_metadynamics_gradient_is_analytic():
    variables = (
        {"name": "separation", "kind": "distance", "atoms": [1, 2]},
    )
    metadynamics = WellTemperedMetadynamics(
        ("separation",),
        (0.25,),
        initial_height_hartree=0.001,
        deposition_stride=1,
        temperature_kelvin=300.0,
        bias_factor=8.0,
    )
    assert metadynamics.deposit((1.35,), step=1)
    evaluator = CollectiveVariableBiasedEvaluator(
        HarmonicEvaluator(force_constant=0.03),
        variables,
        umbrellas=(
            UmbrellaRestraint(
                "separation",
                center=1.1,
                force_constant_hartree=0.2,
            ),
        ),
        metadynamics=(metadynamics,),
    )
    coordinates = np.asarray(
        ((-0.3, 0.2, -0.1), (2.1, -0.4, 0.3)),
        dtype=float,
    )
    analytic = evaluator.energy_gradient(coordinates)
    numerical = np.zeros_like(coordinates)
    step = 1.0e-6
    for atom in range(len(coordinates)):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                evaluator.energy_gradient(plus).energy_hartree
                - evaluator.energy_gradient(minus).energy_hartree
            ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr,
        numerical,
        atol=2.0e-9,
        rtol=2.0e-8,
    )
    assert metadynamics.hills[0].step == 1


def test_top_level_workflow_runs_and_restarts_real_biased_dynamics(tmp_path):
    initial = tmp_path / "initial.npz"
    output = tmp_path / "trajectory.npz"
    checkpoint = tmp_path / "checkpoint.json"
    np.savez_compressed(
        initial,
        coordinates_bohr=np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        velocities_bohr_per_atomic_time=np.zeros((2, 3)),
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
    )
    config = {
        "steps": 3,
        "sample_every": 1,
        "integrator": {"kind": "velocity-verlet", "time_step_atomic": 1.0e-4},
        "features": [
            {"name": "separation", "kind": "distance", "atoms": [1, 2]}
        ],
        "biases": [
            {
                "kind": "umbrella",
                "variable": "separation",
                "center": 1.2,
                "force_constant_hartree": 0.1,
            },
            {
                "kind": "well-tempered-metadynamics",
                "variables": ["separation"],
                "widths": [0.2],
                "initial_height_hartree": 0.001,
                "deposition_stride": 1,
                "temperature_kelvin": 300.0,
                "bias_factor": 8.0,
            },
        ],
    }
    result = run_configured_dynamics(
        initial,
        output,
        config,
        ZeroEvaluator(),
        checkpoint_path=checkpoint,
    )
    assert result.biased
    assert result.completed_steps == 3
    with np.load(output, allow_pickle=False) as archive:
        assert archive["schema"].item() == "matrix.mifune.trajectory.v1"
        assert archive["frames_bohr"].shape == (3, 2, 3)
        assert archive["collective_variable_names"].tolist() == ["separation"]
        assert archive["collective_variable_values"].shape == (3, 1)
        assert archive["sample_steps"].tolist() == [1, 2, 3]
        assert np.all(np.isfinite(archive["bias_energy_hartree"]))
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert len(saved["bias"]["metadynamics"][0]["hills"]) == 3

    extended = dict(config)
    extended["steps"] = 2
    resumed = run_configured_dynamics(
        initial,
        tmp_path / "continued.npz",
        extended,
        ZeroEvaluator(),
        checkpoint_path=checkpoint,
        resume=True,
    )
    assert resumed.completed_steps == 5
    continued = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert len(continued["bias"]["metadynamics"][0]["hills"]) == 5
    assert [hill["step"] for hill in continued["bias"]["metadynamics"][0]["hills"]] == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_velocity_verlet_is_time_reversible_and_has_small_nve_drift():
    state = CartesianState(
        coordinates_bohr=np.asarray(((1.0, 0.2, -0.1),)),
        velocities_bohr_per_atomic_time=np.asarray(((0.0, 0.4, 0.2),)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    propagator = VelocityVerlet(0.01)
    trajectory = run_dynamics(
        state,
        propagator,
        HarmonicEvaluator(),
        steps=10_000,
        sample_every=10_000,
    )
    energies = np.asarray(
        [record.total_energy_hartree for record in trajectory.diagnostics]
    )
    assert np.ptp(energies) < 2.0e-5
    conservation = analyze_energy_conservation(trajectory.diagnostics)
    assert abs(conservation.endpoint_drift_hartree) < 2.0e-7
    assert conservation.maximum_deviation_hartree < 1.0e-5

    reversed_state = CartesianState(
        trajectory.final_state.coordinates_bohr,
        -trajectory.final_state.velocities_bohr_per_atomic_time,
        trajectory.final_state.masses_electron,
        trajectory.final_state.mobile_atoms,
        energy_hartree=trajectory.final_state.energy_hartree,
        gradient_hartree_per_bohr=(
            trajectory.final_state.gradient_hartree_per_bohr
        ),
    )
    returned = run_dynamics(
        reversed_state,
        propagator,
        HarmonicEvaluator(),
        steps=10_000,
        sample_every=10_000,
    ).final_state
    np.testing.assert_allclose(returned.coordinates_bohr, state.coordinates_bohr, atol=2e-11)
    np.testing.assert_allclose(
        returned.velocities_bohr_per_atomic_time,
        -state.velocities_bohr_per_atomic_time,
        atol=2e-11,
    )


def test_analytic_evaluator_gradient_has_an_executable_release_audit():
    from matrix_mifune import audit_analytic_gradient

    audit = audit_analytic_gradient(
        HarmonicEvaluator(),
        np.asarray(((0.7, -0.4, 0.2), (0.1, 0.3, -0.8))),
    )
    assert audit.coordinate_count == 6
    assert audit.passes(absolute_tolerance=2.0e-10)
    assert audit.maximum_absolute_error_hartree_per_bohr < 2.0e-10


def test_shake_rattle_preserve_declared_distance_without_topology():
    state = CartesianState(
        coordinates_bohr=np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))),
        velocities_bohr_per_atomic_time=np.asarray(((0.1, 0.2, 0.0), (-0.1, -0.2, 0.0))),
        masses_electron=np.asarray((1.0, 2.0)),
        mobile_atoms=np.ones(2, dtype=bool),
    )
    propagator = VelocityVerlet(
        0.02,
        constraints=(DistanceConstraint(0, 1, 1.0),),
    )
    result = run_dynamics(
        state,
        propagator,
        ZeroEvaluator(),
        steps=2_000,
        sample_every=2_000,
    )
    final = result.final_state
    assert np.linalg.norm(final.coordinates_bohr[0] - final.coordinates_bohr[1]) == pytest.approx(
        1.0,
        abs=1.0e-10,
    )
    relative_velocity = (
        final.velocities_bohr_per_atomic_time[0]
        - final.velocities_bohr_per_atomic_time[1]
    )
    assert abs(
        np.dot(final.coordinates_bohr[0] - final.coordinates_bohr[1], relative_velocity)
    ) < 1.0e-12


def test_temperature_uses_constraint_rank_and_explicit_removed_dof():
    constraint = DistanceConstraint(0, 1, 1.0)
    state = CartesianState(
        coordinates_bohr=np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))),
        velocities_bohr_per_atomic_time=np.asarray(((0.0, 0.2, 0.0), (0.0, -0.2, 0.0))),
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
        removed_degrees_of_freedom=3,
    )
    _updated, diagnostics = VelocityVerlet(
        0.01,
        constraints=(constraint, constraint),
    ).step(state, ZeroEvaluator())
    assert diagnostics.degrees_of_freedom == 2
    assert diagnostics.instantaneous_temperature_kelvin == pytest.approx(
        2.0 * diagnostics.kinetic_energy_hartree
        / (2 * KB_HARTREE_PER_KELVIN)
    )


def test_large_system_requirements_fail_closed_before_force_evaluation():
    state = CartesianState(
        coordinates_bohr=np.zeros((1, 3)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    requirements = DynamicsRequirements(
        persistent_long_range=True,
        dynamic_pair_list=True,
    )
    with pytest.raises(RuntimeError, match="persistent long-range operator"):
        run_dynamics(
            state,
            VelocityVerlet(0.01),
            ZeroEvaluator(),
            steps=1,
            requirements=requirements,
        )
    accepted = run_dynamics(
        state,
        VelocityVerlet(0.01),
        PersistentLargeSystemEvaluator(),
        steps=1,
        requirements=requirements,
    )
    assert accepted.final_state.step == 1


def test_zaff_adapter_requests_only_analytic_energy_and_gradient():
    from matrix_architect import ZaffForceField
    from matrix_architect.mifune import ZaffMifuneEvaluator

    field = ZaffForceField(
        atoms=("H",),
        reference_coordinates_angstrom=np.zeros((1, 3)),
        energy_reference_hartree=-1.0,
        gradient_reference_hartree_per_bohr=np.zeros(3),
        hessian_hartree_per_bohr2=np.diag((1.0, 2.0, 3.0)),
    )
    evaluator = ZaffMifuneEvaluator(field)
    state = CartesianState(
        coordinates_bohr=np.asarray(((0.1, 0.0, 0.0),)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    result = run_dynamics(
        state,
        VelocityVerlet(0.01),
        evaluator,
        steps=2,
    )
    assert result.final_state.step == 2
    assert evaluator.evaluation_count == 3
    assert result.final_state.energy_hartree is not None
    assert evaluator.mifune_capabilities.persistent_long_range is False


def test_persistent_verlet_list_reuses_skin_and_matches_direct_pairs():
    from matrix_architect import (
        PersistentVerletNeighborList,
        build_nonbonded_neighbor_list,
    )

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    )
    neighbor_list = PersistentVerletNeighborList(
        cutoff_bohr=1.5,
        skin_bohr=1.0,
    )
    assert neighbor_list.pairs(coordinates) == build_nonbonded_neighbor_list(
        coordinates,
        cutoff_bohr=1.5,
    )
    assert neighbor_list.rebuild_count == 1
    displaced = coordinates.copy()
    displaced[1, 1] = 0.2
    assert neighbor_list.pairs(displaced) == build_nonbonded_neighbor_list(
        displaced,
        cutoff_bohr=1.5,
    )
    assert (neighbor_list.rebuild_count, neighbor_list.reuse_count) == (1, 1)
    displaced[1, 1] = 0.6
    assert neighbor_list.pairs(displaced) == build_nonbonded_neighbor_list(
        displaced,
        cutoff_bohr=1.5,
    )
    assert neighbor_list.rebuild_count == 2


def test_persistent_gaussian_fmm_matches_reference_and_reuses_local_list():
    pytest.importorskip("fmm3dpy")
    from matrix_architect import (
        PersistentGaussianElectrostaticOperator,
        electrostatic_energy_gradient,
    )

    rng = np.random.default_rng(83)
    coordinates = rng.uniform(-20.0, 20.0, size=(260, 3))
    charges = rng.normal(size=260)
    charges -= np.mean(charges)
    atomic_numbers = np.full(260, 8, dtype=int)
    operator = PersistentGaussianElectrostaticOperator(
        charges,
        atomic_numbers,
        fmm_minimum_atoms=256,
        fmm_precision=1.0e-10,
        neighbor_skin_bohr=2.0,
    )
    accelerated = operator.evaluate(coordinates)
    reference = electrostatic_energy_gradient(
        coordinates,
        charges,
        atomic_numbers=atomic_numbers,
        backend="fmm",
        fmm_precision=1.0e-10,
        fmm_minimum_atoms=256,
    )
    assert operator.persistent_fmm is True
    assert accelerated.energy_hartree == pytest.approx(
        reference.energy_hartree,
        abs=2.0e-10,
    )
    np.testing.assert_allclose(
        accelerated.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-10,
        rtol=1.0e-10,
    )
    displaced = coordinates + rng.normal(scale=0.01, size=coordinates.shape)
    operator.evaluate(displaced)
    assert operator.penetration_pairs.rebuild_count == 1
    assert operator.penetration_pairs.reuse_count == 1


def test_zaff_seed_adapter_reuses_persistent_electrostatics_and_pair_list():
    from matrix_architect import build_zaff_seed_force_field
    from matrix_architect.mifune import ZaffMifuneEvaluator

    coordinates_angstrom = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))
    )
    field = build_zaff_seed_force_field(
        ("O", "H", "H"),
        coordinates_angstrom,
        (-0.8, 0.4, 0.4),
    )
    field.metadata["diagonal_seed_model"]["nonbonded"][
        "neighbor_list_minimum_atoms"
    ] = 2
    evaluator = ZaffMifuneEvaluator(field)
    coordinates_bohr = coordinates_angstrom / 0.529177210903
    evaluator.energy_gradient(coordinates_bohr)
    evaluator.energy_gradient(coordinates_bohr + 1.0e-4)
    assert evaluator.mifune_capabilities.dynamic_pair_list is True
    assert evaluator.last_execution["persistent_electrostatic_operator"] is True
    assert evaluator.last_execution["neighbor_list_rebuild_count"] == 1
    assert evaluator.last_execution["neighbor_list_reuse_count"] == 1
    assert evaluator.last_execution["electrostatic_evaluation_count"] == 2




def test_baoab_restart_is_bitwise_reproducible():
    temperature = 1.0 / KB_HARTREE_PER_KELVIN
    initial = CartesianState(
        coordinates_bohr=np.asarray(((0.4, -0.2, 0.1),)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
        rng_stream=4,
    )
    propagator = BAOABLangevin(
        time_step_atomic=0.1,
        temperature_kelvin=temperature,
        friction_per_atomic_time=1.0,
        initial_seed=981,
    )
    complete = run_dynamics(
        initial,
        propagator,
        HarmonicEvaluator(),
        steps=40,
    ).final_state
    first = run_dynamics(
        initial,
        propagator,
        HarmonicEvaluator(),
        steps=17,
    ).final_state
    restored = CartesianState.from_state_dict(first.state_dict())
    restarted = run_dynamics(
        restored,
        propagator,
        HarmonicEvaluator(),
        steps=23,
    ).final_state
    np.testing.assert_array_equal(restarted.coordinates_bohr, complete.coordinates_bohr)
    np.testing.assert_array_equal(
        restarted.velocities_bohr_per_atomic_time,
        complete.velocities_bohr_per_atomic_time,
    )
    assert restarted.rng_state == complete.rng_state


def test_baoab_samples_harmonic_configurational_variance():
    temperature = 1.0 / KB_HARTREE_PER_KELVIN
    state = CartesianState(
        coordinates_bohr=np.zeros((1, 3)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    propagator = BAOABLangevin(
        time_step_atomic=0.15,
        temperature_kelvin=temperature,
        friction_per_atomic_time=1.0,
        initial_seed=17,
    )
    samples = []
    temperatures = []
    for index in range(60_000):
        state, diagnostics = propagator.step(state, HarmonicEvaluator())
        if index >= 10_000 and index % 5 == 0:
            samples.append(state.coordinates_bohr.copy())
            temperatures.append(diagnostics.instantaneous_temperature_kelvin)
    variance = np.var(np.asarray(samples).reshape(-1, 3), axis=0)
    np.testing.assert_allclose(variance, np.ones(3), rtol=0.08, atol=0.03)
    assert np.mean(temperatures) == pytest.approx(temperature, rel=0.06)


def test_csvr_is_canonical_and_restart_reproducible():
    temperature = 1.0 / KB_HARTREE_PER_KELVIN
    initial = CartesianState(
        coordinates_bohr=np.asarray(((0.2, -0.1, 0.3),)),
        velocities_bohr_per_atomic_time=np.asarray(((0.4, 0.2, -0.3),)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
        rng_stream=8,
    )
    propagator = CSVRVelocityVerlet(
        time_step_atomic=0.04,
        temperature_kelvin=temperature,
        relaxation_time_atomic=0.5,
        initial_seed=2026,
    )
    direct = run_dynamics(
        initial,
        propagator,
        HarmonicEvaluator(),
        steps=20_000,
    )
    first = run_dynamics(
        initial,
        propagator,
        HarmonicEvaluator(),
        steps=7_321,
    ).final_state
    restarted = run_dynamics(
        CartesianState.from_state_dict(first.state_dict()),
        propagator,
        HarmonicEvaluator(),
        steps=12_679,
    ).final_state
    np.testing.assert_array_equal(
        restarted.coordinates_bohr,
        direct.final_state.coordinates_bohr,
    )
    np.testing.assert_array_equal(
        restarted.velocities_bohr_per_atomic_time,
        direct.final_state.velocities_bohr_per_atomic_time,
    )
    production = direct.diagnostics[5_000:]
    assert np.mean(
        [record.instantaneous_temperature_kelvin for record in production]
    ) == pytest.approx(temperature, rel=0.08)
    kinetic = np.asarray(
        [record.kinetic_energy_hartree for record in production]
    )
    assert np.var(kinetic) == pytest.approx(1.5, rel=0.12)


def _rigid_topology() -> RigidBodyTopology:
    geometry = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.4, 0.0, 0.0),
            (-0.3, 1.1, 0.2),
        )
    )
    masses = np.asarray((16.0, 1.0, 1.0))
    return RigidBodyTopology.from_body_geometries((geometry,), (masses,))


def test_rigid_state_from_oriented_geometries_is_exact():
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (1.4, 0.0, 0.0), (-0.3, 1.1, 0.2))
    )
    masses = np.asarray((16.0, 1.0, 1.0))
    rotation = quaternion_rotation_matrix(
        quaternion_from_rotation_vector(np.asarray((0.3, -0.2, 0.5)))
    )
    np.testing.assert_allclose(
        quaternion_rotation_matrix(quaternion_from_rotation_matrix(rotation)),
        rotation,
        atol=2.0e-14,
    )
    geometries = (
        reference + np.asarray((1.0, 2.0, 3.0)),
        reference @ rotation.T + np.asarray((-2.0, 1.0, 0.5)),
    )
    state = RigidBodyState.from_body_geometries(
        geometries,
        (masses, masses),
    )
    np.testing.assert_allclose(
        state.atomic_coordinates_bohr(),
        np.concatenate(geometries),
        atol=2.0e-11,
    )


def test_rigid_dynamics_supports_monatomic_and_linear_bodies():
    geometries = (
        np.asarray(((0.0, 0.0, 0.0),)),
        np.asarray(((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
    )
    masses = (np.asarray((20.0,)), np.asarray((12.0, 16.0)))
    state = RigidBodyState.from_body_geometries(geometries, masses)

    assert np.count_nonzero(state.topology.body_active_rotation_axes[0]) == 0
    assert np.count_nonzero(state.topology.body_active_rotation_axes[1]) == 2
    trajectory = run_dynamics(
        state,
        RigidBodyBAOABLangevin(
            0.01,
            50.0,
            0.01,
            0.01,
            initial_seed=17,
        ),
        ZeroEvaluator(),
        steps=5,
        sample_every=5,
    )

    final = trajectory.final_state.atomic_coordinates_bohr()
    assert np.all(np.isfinite(final))
    assert np.linalg.norm(final[1] - final[2]) == pytest.approx(2.0)
    assert trajectory.diagnostics[-1].degrees_of_freedom == 8


def test_rigid_collision_guard_rejects_core_penetration_and_subdivides():
    from dataclasses import dataclass, replace
    from matrix_mifune import DynamicsDiagnostics

    state = RigidBodyState.from_body_geometries(
        (
            np.asarray(((0.0, 0.0, 0.0),)),
            np.asarray(((3.0, 0.0, 0.0),)),
        ),
        (np.asarray((10.0,)), np.asarray((10.0,))),
    )
    state = replace(
        state,
        energy_hartree=0.0,
        atomic_gradient_hartree_per_bohr=np.zeros((2, 3)),
    )

    @dataclass(frozen=True)
    class CrossingPropagator:
        time_step_atomic: float
        reflecting_boundary: object | None = None

        def step(self, current, evaluator):
            del evaluator
            centers = current.centers_bohr.copy()
            if self.time_step_atomic > 0.5:
                centers[1] = centers[0] + np.asarray((0.1, 0.0, 0.0))
            trial = replace(
                current,
                centers_bohr=centers,
                step=current.step + 1,
                time_atomic=current.time_atomic + self.time_step_atomic,
            )
            diagnostics = DynamicsDiagnostics(
                step=trial.step,
                time_atomic=trial.time_atomic,
                potential_energy_hartree=0.0,
                kinetic_energy_hartree=0.0,
                total_energy_hartree=0.0,
                instantaneous_temperature_kelvin=0.0,
                maximum_constraint_error_bohr=0.0,
                degrees_of_freedom=0,
                translational_kinetic_energy_hartree=0.0,
                rotational_kinetic_energy_hartree=0.0,
            )
            return trial, diagnostics

    guard = RigidBodyCollisionGuard(
        CrossingPropagator(1.0),
        minimum_interbody_distance_bohr=1.0,
        maximum_subdivisions=2,
    )
    updated, _ = guard.step(state, ZeroEvaluator())

    assert updated.step == 1
    assert updated.time_atomic == pytest.approx(1.0)
    np.testing.assert_allclose(updated.centers_bohr, state.centers_bohr)
    assert guard.rejected_trial_count == 1
    assert guard.rescued_step_count == 1
    assert guard.deepest_subdivision == 1


def test_saccharin_dmso_uses_mixed_exppe_steepness_for_hydrogen_oxygen():
    from matrix_mifune import SaccharinDmsoMifuneEvaluator
    from matrix_zaff import glob_solvent_model

    solute = np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    dmso = (
        glob_solvent_model("DMSO").reference_coordinates_angstrom
        / 0.529177210903
        + np.asarray((8.0, 0.0, 0.0))
    )
    evaluator = SaccharinDmsoMifuneEvaluator(
        1,
        20.0,
        solute_reference_geometry_bohr=solute,
        solute_atomic_numbers=np.asarray((1, 6)),
        solute_charges_e=np.asarray((0.2, -0.2)),
        solute_epsilon_hartree=np.asarray((3.0e-5, 2.0e-4)),
        solute_rmin_half_angstrom=np.asarray((0.9, 1.8)),
    )
    coordinates = np.vstack((solute, dmso))
    result = evaluator.energy_gradient(coordinates)
    step = 1.0e-5
    plus = coordinates.copy()
    minus = coordinates.copy()
    plus[0, 0] += step
    minus[0, 0] -= step
    difference = (
        evaluator.energy_gradient(plus).energy_hartree
        - evaluator.energy_gradient(minus).energy_hartree
    ) / (2.0 * step)

    assert "gaussian-erf" in evaluator.mifune_capabilities.backend
    assert evaluator.pair_model == "exppe"
    from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives

    expected_alpha = exppe_from_minimum(
        mie_minimum_derivatives(
            evaluator.cross_epsilon_hartree[0, 1],
            evaluator.cross_rmin_bohr[0, 1],
            12.0,
            6.0,
        )
    ).alpha
    assert evaluator.cross_alpha[0, 1] == pytest.approx(expected_alpha)
    assert result.gradient_hartree_per_bohr[0, 0] == pytest.approx(
        difference, abs=2.0e-9
    )


def test_flexible_cartesian_reflecting_ellipsoid_is_specular_and_energy_conserving():
    boundary = CartesianEllipsoidalReflectingBoundary(
        np.zeros(3),
        np.full(3, 3.0),
        np.eye(3),
    )
    state = CartesianState(
        coordinates_bohr=np.asarray(((2.0, 0.0, 0.0),)),
        velocities_bohr_per_atomic_time=np.asarray(((1.0, 0.0, 0.0),)),
        masses_electron=np.asarray((2.0,)),
        mobile_atoms=np.ones(1, dtype=bool),
    )

    final, diagnostics = VelocityVerlet(
        2.0,
        reflecting_boundary=boundary,
    ).step(state, ZeroEvaluator())

    assert boundary.scaled_radii(final.coordinates_bohr)[0] < 1.0
    assert boundary.collision_count == 1
    assert final.velocities_bohr_per_atomic_time[0, 0] == pytest.approx(-1.0)
    assert diagnostics.kinetic_energy_hartree == pytest.approx(1.0)


def test_reflecting_boundary_preserves_rattle_without_a_collision():
    constraint = DistanceConstraint(0, 1, 1.0)
    state = CartesianState(
        coordinates_bohr=np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0))),
        velocities_bohr_per_atomic_time=np.asarray(((0.0, 0.2, 0.0), (0.0, -0.2, 0.0))),
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
    )
    boundary = CartesianEllipsoidalReflectingBoundary(
        np.zeros(3), np.full(3, 3.0), np.eye(3),
    )
    ordinary = VelocityVerlet(0.02, constraints=(constraint,))
    reflected = VelocityVerlet(
        0.02, constraints=(constraint,), reflecting_boundary=boundary,
    )
    plain_state = state
    guarded_state = state
    for _ in range(200):
        plain_state, _ = ordinary.step(plain_state, ZeroEvaluator())
        guarded_state, _ = reflected.step(guarded_state, ZeroEvaluator())
    assert boundary.collision_count == 0
    np.testing.assert_allclose(
        guarded_state.coordinates_bohr, plain_state.coordinates_bohr,
        atol=1.0e-12, rtol=0.0,
    )
    np.testing.assert_allclose(
        guarded_state.velocities_bohr_per_atomic_time,
        plain_state.velocities_bohr_per_atomic_time,
        atol=1.0e-12, rtol=0.0,
    )


def test_constrained_oblique_wall_impact_is_elastic_and_inside():
    coordinates = np.asarray(((2.94, 0.0, 0.0), (2.94, 0.5, 0.0)))
    velocities = np.asarray(((0.5, 0.0, 0.0), (0.5, 0.0, 0.0)))
    state = CartesianState(
        coordinates_bohr=coordinates,
        velocities_bohr_per_atomic_time=velocities,
        masses_electron=np.ones(2),
        mobile_atoms=np.ones(2, dtype=bool),
    )
    boundary = CartesianEllipsoidalReflectingBoundary(
        np.zeros(3), np.full(3, 3.0), np.eye(3),
    )
    final, _ = VelocityVerlet(
        0.1,
        constraints=(DistanceConstraint(0, 1, 0.5),),
        reflecting_boundary=boundary,
    ).step(state, ZeroEvaluator())

    assert boundary.collision_count == 1
    assert np.max(boundary.scaled_radii(final.coordinates_bohr)) < 1.0
    assert np.linalg.norm(final.coordinates_bohr[0] - final.coordinates_bohr[1]) == pytest.approx(
        0.5, abs=1.0e-10,
    )
    assert 0.5 * np.sum(final.velocities_bohr_per_atomic_time**2) == pytest.approx(
        0.25, abs=1.0e-10,
    )


def test_rigid_four_site_wall_impact_preserves_all_constraints():
    coordinates = np.asarray((
        (2.76, 0.0, 0.0),
        (2.76, 0.2, 0.0),
        (2.76, 0.0, 0.2),
        (2.96, 0.0, 0.0),
    ))
    velocities = np.tile((0.5, 0.0, 0.0), (4, 1))
    masses = np.asarray((32.0, 16.0, 12.0, 12.0))
    constraints = tuple(
        DistanceConstraint(left, right, float(np.linalg.norm(coordinates[left] - coordinates[right])))
        for left, right in itertools.combinations(range(4), 2)
    )
    boundary = CartesianEllipsoidalReflectingBoundary(
        np.zeros(3), np.full(3, 3.0), np.eye(3),
    )
    propagator = VelocityVerlet(
        0.1, constraints=constraints, reflecting_boundary=boundary,
    )
    state = CartesianState(
        coordinates_bohr=coordinates,
        velocities_bohr_per_atomic_time=velocities,
        masses_electron=masses,
        mobile_atoms=np.ones(4, dtype=bool),
    )
    initial_kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    maximum_energy_error = 0.0
    for _ in range(100):
        state, _ = propagator.step(state, ZeroEvaluator())
        assert np.max(boundary.scaled_radii(state.coordinates_bohr)) < 1.0
        for constraint in constraints:
            distance = np.linalg.norm(
                state.coordinates_bohr[constraint.left]
                - state.coordinates_bohr[constraint.right]
            )
            assert distance == pytest.approx(constraint.distance_bohr, abs=2.0e-10)
        kinetic = 0.5 * np.sum(
            masses[:, None] * state.velocities_bohr_per_atomic_time**2
        )
        maximum_energy_error = max(maximum_energy_error, abs(kinetic - initial_kinetic))
    assert boundary.collision_count >= 1
    assert maximum_energy_error < 1.0e-6


def test_bordat_dmso_oblique_wall_impact_with_physical_masses():
    from matrix_mifune.cartesian import AMU_TO_ELECTRON_MASS, FEMTOSECOND_TO_ATOMIC_TIME
    from matrix_zaff import glob_solvent_model

    dmso = glob_solvent_model("DMSO")
    masses = dmso.masses_dalton * AMU_TO_ELECTRON_MASS
    body = dmso.reference_coordinates_angstrom / 0.529177210903
    body -= np.average(body, axis=0, weights=masses)
    boundary = CartesianEllipsoidalReflectingBoundary(
        np.zeros(3), np.full(3, 20.0), np.eye(3),
    )
    lower, upper = 0.0, 20.0
    for _ in range(60):
        middle = 0.5 * (lower + upper)
        coordinates = body + np.asarray((middle, 0.0, 0.0))
        if np.max(boundary.scaled_radii(coordinates)) < 0.99999:
            lower = middle
        else:
            upper = middle
    coordinates = body + np.asarray((lower, 0.0, 0.0))
    velocities = np.tile((1.0e-4, 0.0, 0.0), (4, 1))
    constraints = tuple(
        DistanceConstraint(left, right, float(np.linalg.norm(coordinates[left] - coordinates[right])))
        for left, right in itertools.combinations(range(4), 2)
    )
    state = CartesianState(
        coordinates_bohr=coordinates,
        velocities_bohr_per_atomic_time=velocities,
        masses_electron=masses,
        mobile_atoms=np.ones(4, dtype=bool),
    )
    initial_kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    final, _ = VelocityVerlet(
        FEMTOSECOND_TO_ATOMIC_TIME,
        constraints=constraints,
        reflecting_boundary=boundary,
    ).step(state, ZeroEvaluator())
    final_kinetic = 0.5 * np.sum(
        masses[:, None] * final.velocities_bohr_per_atomic_time**2
    )

    assert boundary.collision_count >= 1
    assert np.max(boundary.scaled_radii(final.coordinates_bohr)) < 1.0
    for constraint in constraints:
        distance = np.linalg.norm(
            final.coordinates_bohr[constraint.left]
            - final.coordinates_bohr[constraint.right]
        )
        assert distance == pytest.approx(constraint.distance_bohr, abs=2.0e-10)
    assert final_kinetic == pytest.approx(initial_kinetic, rel=1.0e-6)


def test_quaternion_rigid_verlet_preserves_geometry_and_free_rotor_energy():
    topology = _rigid_topology()
    state = RigidBodyState(
        topology=topology,
        centers_bohr=np.asarray(((0.0, 0.0, 0.0),)),
        quaternions=np.asarray(((1.0, 0.0, 0.0, 0.0),)),
        linear_velocities_bohr_per_atomic_time=np.asarray(((0.03, -0.02, 0.01),)),
        angular_momenta_atomic=np.asarray(((0.2, 0.3, -0.1),)),
        mobile_bodies=np.ones(1, dtype=bool),
    )
    initial_distances = np.linalg.norm(
        state.atomic_coordinates_bohr()[:, None, :]
        - state.atomic_coordinates_bohr()[None, :, :],
        axis=2,
    )
    trajectory = run_dynamics(
        state,
        RigidBodyVelocityVerlet(0.01),
        ZeroEvaluator(),
        steps=5_000,
        sample_every=5_000,
    )
    final = trajectory.final_state
    final_distances = np.linalg.norm(
        final.atomic_coordinates_bohr()[:, None, :]
        - final.atomic_coordinates_bohr()[None, :, :],
        axis=2,
    )
    np.testing.assert_allclose(final_distances, initial_distances, atol=2.0e-12)
    np.testing.assert_allclose(np.linalg.norm(final.quaternions, axis=1), 1.0, atol=1e-14)
    kinetic = np.asarray(
        [record.kinetic_energy_hartree for record in trajectory.diagnostics]
    )
    assert np.ptp(kinetic) < 1.0e-8


def test_rigid_reflecting_ellipsoid_keeps_every_site_inside_and_conserves_energy():
    topology = _rigid_topology()
    axis = 3.0
    center_x = 2.0
    state = RigidBodyState(
        topology=topology,
        centers_bohr=np.asarray(((center_x, 0.0, 0.0),)),
        quaternions=np.asarray(((1.0, 0.0, 0.0, 0.0),)),
        linear_velocities_bohr_per_atomic_time=np.asarray(((1.0, 0.0, 0.0),)),
        angular_momenta_atomic=np.zeros((1, 3)),
        mobile_bodies=np.ones(1, dtype=bool),
    )
    boundary = RigidBodyEllipsoidalReflectingBoundary(
        np.zeros(3),
        np.full(3, axis),
        np.eye(3),
    )
    initial_kinetic = (
        0.5
        * topology.body_masses_electron[0]
        * np.dot(
            state.linear_velocities_bohr_per_atomic_time[0],
            state.linear_velocities_bohr_per_atomic_time[0],
        )
    )
    final, diagnostics = RigidBodyVelocityVerlet(
        2.0,
        reflecting_boundary=boundary,
    ).step(state, ZeroEvaluator())
    maximum_rho = np.max(
        np.linalg.norm(
            final.atomic_coordinates_bohr()
            / boundary.guarded_semiaxes_bohr,
            axis=1,
        )
    )
    assert maximum_rho < 1.0
    assert boundary.collision_count >= 1
    assert final.linear_velocities_bohr_per_atomic_time[0, 0] < 1.0
    assert diagnostics.kinetic_energy_hartree == pytest.approx(
        initial_kinetic,
        rel=2.0e-10,
    )


def test_rigid_baoab_restart_and_replica_parallelism_are_reproducible():
    topology = _rigid_topology()

    def state(stream: int) -> RigidBodyState:
        return RigidBodyState(
            topology=topology,
            centers_bohr=np.asarray(((float(stream), 0.0, 0.0),)),
            quaternions=np.asarray(((1.0, 0.0, 0.0, 0.0),)),
            linear_velocities_bohr_per_atomic_time=np.zeros((1, 3)),
            angular_momenta_atomic=np.zeros((1, 3)),
            mobile_bodies=np.ones(1, dtype=bool),
            rng_stream=stream,
        )

    temperature = 300.0
    propagators = tuple(
        RigidBodyBAOABLangevin(0.02, temperature, 0.5, 0.5, initial_seed=72)
        for _ in range(3)
    )
    parallel = run_replica_dynamics(
        tuple(state(index) for index in range(3)),
        propagators,
        tuple(ZeroEvaluator() for _ in range(3)),
        steps=30,
        workers=3,
    )
    serial = run_replica_dynamics(
        tuple(state(index) for index in range(3)),
        propagators,
        tuple(ZeroEvaluator() for _ in range(3)),
        steps=30,
        workers=1,
    )
    for parallel_result, serial_result in zip(parallel, serial, strict=True):
        parallel_state = parallel_result.final_state
        serial_state = serial_result.final_state
        np.testing.assert_array_equal(parallel_state.centers_bohr, serial_state.centers_bohr)
        np.testing.assert_array_equal(parallel_state.quaternions, serial_state.quaternions)

        restored = RigidBodyState.from_state_dict(parallel_state.state_dict())
        continuation = run_dynamics(
            restored,
            propagators[0],
            ZeroEvaluator(),
            steps=5,
        ).final_state
        direct = run_dynamics(
            parallel_state,
            propagators[0],
            ZeroEvaluator(),
            steps=5,
        ).final_state
        np.testing.assert_array_equal(continuation.centers_bohr, direct.centers_bohr)
        np.testing.assert_array_equal(continuation.quaternions, direct.quaternions)


def test_rigid_baoab_samples_separate_translational_and_rotational_baths():
    temperature = 300.0
    topology = _rigid_topology()
    state = RigidBodyState(
        topology=topology,
        centers_bohr=np.zeros((1, 3)),
        quaternions=np.asarray(((1.0, 0.0, 0.0, 0.0),)),
        linear_velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        angular_momenta_atomic=np.zeros((1, 3)),
        mobile_bodies=np.ones(1, dtype=bool),
    )
    propagator = RigidBodyBAOABLangevin(
        0.05,
        temperature,
        0.2,
        0.2,
        initial_seed=31415,
    )
    translation = []
    rotation = []
    for index in range(30_000):
        state, diagnostics = propagator.step(state, ZeroEvaluator())
        if index >= 5_000 and index % 5 == 0:
            translation.append(
                diagnostics.translational_kinetic_energy_hartree
            )
            rotation.append(diagnostics.rotational_kinetic_energy_hartree)
    expected = 1.5 * KB_HARTREE_PER_KELVIN * temperature
    assert np.mean(translation) == pytest.approx(expected, rel=0.10)
    assert np.mean(rotation) == pytest.approx(expected, rel=0.10)
