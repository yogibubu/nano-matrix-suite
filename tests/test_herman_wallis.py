import numpy as np
import pytest

from matrix_rovib.herman_wallis import leading_centrifugal_dipole,herman_wallis_operator
from matrix_rovib.native_rotor import angular_momentum_operators,dipole_transition_matrix


def test_contact_dipole_matches_independent_exact_mixing_derivative():
    E=np.array([0.,1000.]);mu=np.zeros((3,2,2))
    mu[0]=np.array([[2.,.7],[.7,2.2]])
    V=np.zeros((3,3,2,2));V[0,0]=np.array([[0.,.3],[.3,0.]])
    left,right,_=leading_centrifugal_dipole(E,mu,V,[0,1])
    jl,ju=1,2
    D=dipole_transition_matrix(jl,ju,'a','Ir')
    O=np.kron(mu[0],D)
    def exact(eps):
        vectors=[]
        for J in (jl,ju):
            Ja=angular_momentum_operators(J,'Ir')[0]
            # Resolve each conserved K separately; +/- K degeneracy must
            # not rotate the reference product-state gauge arbitrarily.
            size=2*J+1;U=np.zeros((2*size,2*size),complex)
            for k in range(size):
                _,u=np.linalg.eigh(np.diag(E)+eps*V[0,0]*(Ja@Ja)[k,k].real)
                u*=np.sign(np.diag(u))[None,:]
                ix=[k,k+size];U[np.ix_(ix,ix)]=u
            vectors.append(U)
        return vectors[0].conj().T@O@vectors[1]
    step=1e-3
    derivative=(exact(step)-exact(-step))/(2*step)
    correction=herman_wallis_operator(left,right,jl,ju,'Ir')
    assert np.allclose(correction,derivative,rtol=2e-5,atol=1e-10)


def test_contact_dipole_rejects_resonant_vertex_and_is_phase_invariant():
    E=np.array([0.,1000.,1500.]);mu=np.zeros((3,3,3));V=np.zeros((3,3,3,3))
    mu[1]=np.array([[1.,.3,.1],[.3,1.,.2],[.1,.2,1.]])
    V[2,2]=np.array([[0.,.1,.2],[.1,0.,.4],[.2,.4,0.]])
    left,right,_=leading_centrifugal_dipole(E,mu,V,[0,1])
    phase=np.array([1.,-1.,-1.])
    lp,rp,_=leading_centrifugal_dipole(E,mu*phase[None,:,None]*phase[None,None,:],
                                     V*phase[None,None,:,None]*phase[None,None,None,:],[0,1])
    assert np.allclose(lp,left*phase[None,None,None,:2,None]*phase[None,None,None,None,:2])
    assert np.allclose(rp,lp.conj().swapaxes(-1,-2))
    with pytest.raises(ValueError,match='near-degenerate'):
        leading_centrifugal_dipole([0.,.1,1500.],mu,V,[0,1])


def test_zero_metric_gives_no_correction():
    left,right,_=leading_centrifugal_dipole([0.,1000.],np.zeros((3,2,2)),np.zeros((3,3,2,2)),[0,1])
    assert not np.any(herman_wallis_operator(left,right,0,1,'Ir'))
