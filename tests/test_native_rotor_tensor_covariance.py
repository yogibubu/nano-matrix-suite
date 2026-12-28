"""Cartesian E1 phases must transform with the same axes as the rotor."""
import numpy as np
import pytest
from matrix_rovib.native_rotor import angular_momentum_operators,dipole_transition_matrix


@pytest.mark.parametrize('representation',['Ir','IIr','IIIr','Il','IIl','IIIl'])
@pytest.mark.parametrize('jl,ju',[(0,1),(1,0),(1,1),(1,2),(2,1)])
def test_dipole_cartesian_vector_commutators(representation,jl,ju):
    low=angular_momentum_operators(jl,representation)
    up=angular_momentum_operators(ju,representation)
    dipoles=[dipole_transition_matrix(jl,ju,a,representation) for a in ('a','b','c')]
    # The native Pickett right/left families have opposite axis handedness.
    sign=-1 if representation.lower().endswith('r') else 1
    for a in range(3):
        np.testing.assert_allclose(low[a]@dipoles[a]-dipoles[a]@up[a],0,atol=2e-14)
    for a,b,c in ((0,1,2),(1,2,0),(2,0,1)):
        np.testing.assert_allclose(low[a]@dipoles[b]-dipoles[b]@up[a],sign*1j*dipoles[c],atol=2e-14)
        np.testing.assert_allclose(low[b]@dipoles[a]-dipoles[a]@up[b],-sign*1j*dipoles[c],atol=2e-14)
