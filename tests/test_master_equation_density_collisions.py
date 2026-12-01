import numpy as np
import pytest
from matrix_kinetics.master_equation import (
    StateMeasure,
    equilibrium_population,
    resolved_bath_operator,
)
from matrix_kinetics.master_equation.density_collisions import DensityWeightedExponentialOperator


@pytest.mark.parametrize("direction", ["down", "up"])
def test_density_recursion_native_action_matches_literal_small_matrix(direction):
    state = StateMeasure(
        "A", [50, 150, 250, 350], [100] * 4, np.log([1, 3, 9, 20]), "zero", ("SAM",)
    )
    op = DensityWeightedExponentialOperator(
        state, 300, 40, 1000, direction=direction, infeasible_policy="renormalize"
    )
    matrix = op.dense_matrix()
    p = equilibrium_population([state], 300)
    vector = np.array([0.1, -0.3, 0.7, -0.2])
    np.testing.assert_allclose(op @ vector, matrix @ vector, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(op.rmatvec(vector), matrix.T @ vector, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(matrix.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(matrix * p[None, :], (matrix * p[None, :]).T, atol=1e-12)
    np.testing.assert_allclose(op @ p, 0, atol=1e-12)
    np.testing.assert_allclose(op.rmatvec(np.ones(4)), 0, atol=1e-12)
    resolved = resolved_bath_operator(
        state,
        300,
        alpha_cm=40,
        energy_frequency_s1=1000,
        energy_model="density_recursive_" + direction,
    )
    np.testing.assert_allclose(resolved.operator @ vector, op @ vector, atol=1e-11)


def test_density_collision_zero_frequency_and_dense_budget():
    state = StateMeasure("A", np.arange(200) + 0.5, np.ones(200), np.zeros(200), "zero", ("SAM",))
    op = DensityWeightedExponentialOperator(state, 300, 1, 0, infeasible_policy="renormalize")
    np.testing.assert_array_equal(op @ np.ones(200), 0)
    with pytest.raises(ValueError, match="budget"):
        op.dense_matrix()
