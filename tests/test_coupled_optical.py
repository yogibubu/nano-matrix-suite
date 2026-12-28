"""Independent electronic-gauge, thermal-source and spectral checks."""
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from matrix_trinity.coupled_optical import (
    diabatic_ht_derivatives, thermofield_optical_source_vectors,
)
from matrix_trinity.thermofield_lvc import gaussian_lanczos_profile, _occupations, _counts


def test_diabatic_optical_derivative_recovers_adiabatic_finite_difference():
    energy=np.array([10000.,12000.]);coupling=np.array([[[0.,170.],[170.,0.]]])
    mu=np.array([[1.,.1,0.],[.2,.7,0.]])
    target=np.array([[[.03,.04,0.],[-.02,.08,0.]]])
    derivative,audit=diabatic_ht_derivatives(energy,coupling,mu,target)
    def adiabatic(q):
        _,u=eigh(np.diag(energy)+q*coupling[0])
        u*=np.sign(np.diag(u))[None,:]
        return u.T@(mu+q*derivative[0])
    np.testing.assert_allclose((adiabatic(1e-5)-adiabatic(-1e-5))/(2e-5),target[0],atol=2e-10)
    assert audit['reconstruction_max_error_au']<1e-14


def test_thermal_ht_source_equals_independent_purified_operator_action():
    mu=np.array([[1.,.2,0.],[.1,0.,.4]])
    derivative=np.array([[[.3,.1,0.],[0.,.2,-.1]]])
    weights=np.array([1,1]);budget=3;dp=_counts(weights,budget);states=_occupations(weights,budget,dp)
    source,audit=thermofield_optical_source_vectors(mu,derivative,[500.],[17.],[.25],weights,budget,len(states))
    exact=np.zeros((2,len(states),3))
    lookup={tuple(x):j for j,x in enumerate(states)}
    exact[:,lookup[(0,0)]]=mu-derivative[0]*17/500
    exact[:,lookup[(1,0)]]=derivative[0]*np.sqrt(1.25/2)
    exact[:,lookup[(0,1)]]=derivative[0]*np.sqrt(.25/2)
    np.testing.assert_allclose(source.toarray(),exact.reshape(-1,3))
    assert audit['closure_error_au2']<1e-14


def test_source_truncation_is_reported_instead_of_renormalized():
    source,audit=thermofield_optical_source_vectors(np.ones((1,3)),np.ones((1,1,3)),
        [500.],[0.],[0.],[1,1],0,1)
    np.testing.assert_allclose(source.toarray(),1.)
    np.testing.assert_allclose(audit['omitted_source_strength_by_polarization_au2'],.5)
    assert audit['closure_error_au2']<1e-14


def test_arbitrary_nuclear_sources_match_full_eigensystem():
    h=np.diag([10000.,10500.,11000.,11500.]);h[0,2]=h[2,0]=70.;h[1,3]=h[3,1]=50.
    source=np.array([[1.,0.,0.],[.2,.3,0.],[.1,-.2,0.],[0.,.4,0.]])
    grid=np.arange(9500.,12001.,5.)
    profile,_=gaussian_lanczos_profile(csr_matrix(h),np.ones((2,3)),grid,
        source_vectors=csr_matrix(source),sigma_cm=50.,checkpoint_steps=4,maximum_steps=40)
    e,u=eigh(h);strength=np.sum(abs(u.T@source)**2,axis=1)
    exact=np.exp(-.5*((grid[:,None]-e)/50.)**2)@strength/(np.sqrt(2*np.pi)*50.)
    np.testing.assert_allclose(profile,exact,atol=1e-12)


def test_matrix_free_and_sparse_actions_give_identical_optical_profile():
    from scipy.sparse.linalg import aslinearoperator
    h=csr_matrix(np.array([[10000.,60.],[60.,10200.]]));source=np.array([[1.,.2,0.],[.1,.3,0.]])
    grid=np.arange(9500.,10701.,5.)
    common=dict(source_vectors=source,checkpoint_steps=4,maximum_steps=40,reduce_components=False)
    a,_=gaussian_lanczos_profile(h,np.ones((1,3)),grid,**common)
    b,_=gaussian_lanczos_profile(aslinearoperator(h),np.ones((1,3)),grid,**common)
    np.testing.assert_allclose(a,b,atol=1e-12)


def test_degenerate_retained_state_response_is_not_divided_by_zero():
    with pytest.raises(ValueError,match='degenerate'):
        diabatic_ht_derivatives([1.,1.],[[[0.,1.],[1.,0.]]],np.ones((2,3)),np.ones((1,2,3)))
