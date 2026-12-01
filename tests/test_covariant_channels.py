import numpy as np
import pytest
from types import SimpleNamespace
from matrix_kinetics.covariant_channels import CovariantChannelSurface
from matrix_kinetics.coupled_channels import coupled_block_transmission,coupled_channel_transmission


def test_positive_link_kinetic_and_transported_basis_match_exact_rotation():
    # Linear rotation has an exactly integrated constant connection.
    x=np.linspace(-4.,4.,101);theta=.17*x
    u=np.array([[[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]] for q in theta])
    v=np.diag([0.,.8])[None]+np.exp(-x*x)[:,None,None]*np.array([[1.5,.6],[.6,.3]])
    rotated=u.swapaxes(1,2)@v@u
    potential=SimpleNamespace(left_matrix_cm=rotated[0],right_matrix_cm=rotated[-1],evaluate=lambda _:rotated)
    native=CovariantChannelSurface(potential,lambda s:np.broadcast_to(.5*np.eye(2),(len(s),2,2)),
        lambda s:np.broadcast_to(np.array([[0.,.17j],[-.17j,0.]]),(len(s),2,2)),.5,.5,'flat_measure_complete')
    op=native.operator_on_grid(x);energy=np.array([.3,.7,1.2,2.1])
    actual=coupled_block_transmission(energies_cm=energy,**op)
    expected=coupled_channel_transmission(x,v,energy,kinetic_coefficient_cm=.5)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],expected['cumulative_reaction_probability'],atol=1e-10)
    assert actual['maximum_flux_error']<1e-9


def test_nonpositive_native_metric_is_not_repaired():
    p=SimpleNamespace(left_matrix_cm=np.zeros((1,1)),right_matrix_cm=np.zeros((1,1)),evaluate=lambda s:np.zeros((len(s),1,1)))
    native=CovariantChannelSurface(p,lambda s:-np.ones((len(s),1,1)),lambda s:np.zeros((len(s),1,1)),.5,.5,'flat_measure_complete')
    with pytest.raises(ValueError,match='metric'):
        native.operator_on_grid(np.linspace(-2,2,31))
