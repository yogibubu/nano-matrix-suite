from __future__ import annotations

import numpy as np

from matrix_zaff import (
    ExtendedLagrangianChargePropagator,
    project_constrained_charges,
    solve_self_consistent_charges,
)


def test_extended_charge_propagation_preserves_fragment_charges_and_tracks_target():
    constraints = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )
    totals = np.asarray((0.0, 0.0))
    propagator = ExtendedLagrangianChargePropagator(
        time_step_atomic=2.0,
        frequency_per_atomic_time=0.02,
        friction_per_atomic_time=0.01,
        fictitious_mass_hartree_atomic_time2_per_e2=1000.0,
        temperature_kelvin=0.0,
        constraint_matrix=constraints,
        totals_e=totals,
        initial_seed=19,
    )
    state = propagator.initialize(np.asarray((-0.2, 0.2, -0.3, 0.3)))
    target = np.asarray((-0.4, 0.4, -0.1, 0.1))
    initial_error = np.linalg.norm(state.charges_e - target)
    for _ in range(300):
        state = propagator.step(state, target)
        np.testing.assert_allclose(constraints.T @ state.charges_e, totals, atol=1.0e-14)
        np.testing.assert_allclose(
            constraints.T @ state.velocities_e_per_atomic_time,
            np.zeros(2),
            atol=1.0e-14,
        )
    assert np.linalg.norm(state.charges_e - target) < initial_error


def test_constraint_projection_is_minimal_and_scf_closes_embedding_cycle():
    constraints = np.ones((3, 1))
    projected = project_constrained_charges(
        np.asarray((0.2, -0.1, 0.4)), constraints, np.asarray((0.0,))
    )
    assert np.isclose(np.sum(projected), 0.0)
    np.testing.assert_allclose(projected - np.asarray((0.2, -0.1, 0.4)), -1.0 / 6.0)

    # Fixed point q = 0.2 q + target has an analytic constrained solution.
    target = np.asarray((-0.3, 0.1, 0.2))
    result = solve_self_consistent_charges(
        np.zeros(3),
        lambda charges: target + 0.2 * charges,
        constraints,
        np.asarray((0.0,)),
        tolerance_e=1.0e-10,
        maximum_iterations=100,
        mixing=0.7,
    )
    np.testing.assert_allclose(result.charges_e, target / 0.8, atol=2.0e-10)
    assert result.residual_e <= 1.0e-10
