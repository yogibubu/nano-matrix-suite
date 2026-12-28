"""NVE accuracy through MIFUNE's existing subdivision guard."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_mifune.rigid import (RigidBodyState, RigidBodyVelocityVerlet,
    RigidBodyBAOABLangevin, RigidBodyCollisionGuard, _rigid_diagnostics)


class Stretch:
    def energy_gradient(self, xyz):
        delta = xyz[1]-xyz[0]; distance = np.linalg.norm(delta)
        energy = .25*(distance-1.5)**2
        gradient = .5*(distance-1.5)*delta/distance
        return AnalyticEvaluation(energy, np.array([-gradient, gradient]))


def state_and_evaluator():
    state = RigidBodyState.from_body_geometries(
        (np.array([[-1.,0.,0.]]), np.array([[1.,0.,0.]])),
        (np.array([10.]), np.array([10.])))
    evaluator = Stretch(); evaluation = evaluator.energy_gradient(state.atomic_coordinates_bohr())
    return replace(state, energy_hartree=evaluation.energy_hartree,
        atomic_gradient_hartree_per_bohr=evaluation.gradient_hartree_per_bohr), evaluator


def test_guard_detects_energy_loss_and_controls_cumulative_nve_error():
    state, evaluator = state_and_evaluator()
    base = RigidBodyVelocityVerlet(1.)
    initial = _rigid_diagnostics(state).total_energy_hartree
    _, coarse = base.step(state, evaluator)
    assert coarse.total_energy_hartree < initial-1e-6
    rate = 1e-7
    guard = RigidBodyCollisionGuard(base, maximum_subdivisions=14,
        maximum_energy_error_rate_hartree_per_atomic_time=rate)
    for _ in range(20):
        state, diagnostics = guard.step(state, evaluator)
        assert abs(diagnostics.total_energy_hartree-initial) <= rate*state.time_atomic+1e-11
    assert guard.rescued_step_count > 0
    assert state.step == 20
    assert state.time_atomic == pytest.approx(20.)
    np.testing.assert_allclose(state.linear_velocities_bohr_per_atomic_time.sum(0), 0., atol=1e-14)


def test_default_guard_preserves_the_original_nve_step():
    state, evaluator = state_and_evaluator(); base = RigidBodyVelocityVerlet(.1)
    expected, _ = base.step(state, evaluator)
    actual, _ = RigidBodyCollisionGuard(base).step(state, evaluator)
    np.testing.assert_array_equal(actual.centers_bohr, expected.centers_bohr)
    np.testing.assert_array_equal(actual.linear_velocities_bohr_per_atomic_time, expected.linear_velocities_bohr_per_atomic_time)


def test_nve_error_budget_rejects_stochastic_baths():
    bath = RigidBodyBAOABLangevin(.1, 298., .01, .01, initial_seed=3)
    with pytest.raises(ValueError, match='stochastic bath'):
        RigidBodyCollisionGuard(bath, maximum_energy_error_rate_hartree_per_atomic_time=1e-6)


def test_evaluation_roundoff_allowance_does_not_remove_energy_control():
    state, evaluator = state_and_evaluator()
    # A cached evaluation and its reevaluation may differ at the numerical floor.
    state = replace(state, energy_hartree=state.energy_hartree + 3e-13)
    base = RigidBodyVelocityVerlet(1e-8)
    with pytest.raises(RuntimeError, match='NVE local energy error'):
        RigidBodyCollisionGuard(base, maximum_subdivisions=0,
            maximum_energy_error_rate_hartree_per_atomic_time=1e-12).step(state, evaluator)
    guard = RigidBodyCollisionGuard(base, maximum_subdivisions=0,
        maximum_energy_error_rate_hartree_per_atomic_time=1e-12,
        energy_roundoff_allowance_hartree=1e-12)
    updated, diagnostics = guard.step(state, evaluator)
    assert updated.step == 1
    assert abs(diagnostics.total_energy_hartree - _rigid_diagnostics(state).total_energy_hartree) < 1e-12
    with pytest.raises(RuntimeError, match='NVE local energy error'):
        RigidBodyCollisionGuard(RigidBodyVelocityVerlet(1.), maximum_subdivisions=0,
            maximum_energy_error_rate_hartree_per_atomic_time=1e-12,
            energy_roundoff_allowance_hartree=1e-12).step(state, evaluator)


@pytest.mark.parametrize('allowance', [-1., float('inf'), float('nan')])
def test_roundoff_allowance_must_be_finite_nonnegative(allowance):
    with pytest.raises(ValueError, match='thresholds'):
        RigidBodyCollisionGuard(RigidBodyVelocityVerlet(.1),
            energy_roundoff_allowance_hartree=allowance)
