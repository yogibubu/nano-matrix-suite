import numpy as np
import pytest
from matrix_kinetics.master_equation import StateMeasure
from matrix_kinetics.master_equation.energy_dependent_collisions import EnergyDependentExponentialOperator
from matrix_kinetics.master_equation.collision_models import RecursiveDownExponentialOperator


def states(n=20):
    return StateMeasure('A',(np.arange(n)+.5)*10,[10]*n,np.log(np.full(n,10.)),'zero',('SAM',))


def test_energy_dependent_recursion_conserves_and_obeys_thermal_balance():
    s=states();alpha=40+.03*s.energy_cm
    kernel=EnergyDependentExponentialOperator(s,300,alpha,2000,block_size=3)
    matrix=kernel.dense_matrix();thermal=np.exp(s.thermal_log_weights(300))
    np.testing.assert_allclose(matrix.sum(axis=0),0,atol=3e-12)
    np.testing.assert_allclose(matrix@np.diag(thermal),(matrix@np.diag(thermal)).T,rtol=2e-14,atol=1e-11)
    vector=np.sin(np.arange(s.size))
    np.testing.assert_allclose(kernel@vector,matrix@vector,rtol=3e-14,atol=3e-12)
    np.testing.assert_allclose(kernel.rmatvec(vector),matrix.T@vector,rtol=3e-14,atol=3e-12)
    roundoff=32*np.finfo(float).eps*max(abs(matrix.diagonal()))*np.linalg.norm(thermal,1)
    assert max(abs(kernel@thermal))<roundoff
    np.testing.assert_array_equal(kernel@kernel._thermal[kernel.inverse],0)
    assert not any(isinstance(v,np.ndarray) and v.ndim==2 for v in vars(kernel).values())
    with pytest.raises(ValueError,match='state budget'):kernel.dense_matrix(maximum_states=5)


def test_constant_energy_dependent_model_dispatches_to_linear_cost_owner():
    s=states();kernel=EnergyDependentExponentialOperator(s,300,40,2000)
    assert kernel._delegate is not None
    np.testing.assert_array_equal(kernel.dense_matrix(),RecursiveDownExponentialOperator(s,300,40,2000).dense_matrix())
