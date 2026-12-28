"""Independent finite thermal traces for the coupled DVR integration."""
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from matrix_trinity.coupled_dvr_thermal import (
    CoupledDVRThermalOperator,hybrid_optical_source_vectors,coupled_dvr_thermal_profile,
)


def test_factor_action_matches_explicit_common_basis_hamiltonian():
    rng=np.random.default_rng(42);ne,nb,nl=2,3,4
    b=rng.normal(size=(ne*nb,ne*nb));b=(b+b.T)/2
    f=rng.normal(size=(ne*nl,ne*nl));f=(f+f.T)/2
    op=CoupledDVRThermalOperator(csr_matrix(b),f,ne,maximum_states=100,maximum_bytes=10**7)
    explicit=np.kron(b,np.eye(nl))
    for i in range(ne):
        for j in range(ne):
            e=np.zeros((ne,ne));e[i,j]=1.
            explicit+=np.kron(e,np.kron(np.eye(nb),f[i*nl:(i+1)*nl,j*nl:(j+1)*nl]))
    for _ in range(3):
        vector=rng.normal(size=ne*nb*nl)
        np.testing.assert_allclose(op@vector,explicit@vector,atol=1e-12)


def test_fc_and_lam_ht_interfere_before_the_spectrum_is_formed():
    phi=np.array([.6,.8]);q=np.diag([-1.,1.]);mu=np.zeros((1,3,2,2))
    mu[0,0]=np.eye(2)+.3*q
    source,_=hybrid_optical_source_vectors(phi,mu,np.empty((0,1,3)),[],[],[],[],0,1)
    np.testing.assert_allclose(source.toarray()[:,0],mu[0,0]@phi)
    np.testing.assert_allclose(source.multiply(source).sum(),np.linalg.norm(mu[0,0]@phi)**2)


def test_finite_dvr_thermal_trace_matches_independent_boltzmann_sum():
    hi=np.array([[0.,30.],[30.,300.]])
    h=np.diag([10000.,10300.,11200.,11600.]);h[0,3]=h[3,0]=70.
    mu=np.zeros((2,3,2,2));mu[0,0]=np.array([[1.,.1],[.1,1.]])
    mu[1,1]=np.array([[.4,.15],[.15,.4]])
    op=CoupledDVRThermalOperator(csr_matrix((2,2)),h,2,maximum_states=100,maximum_bytes=10**7)
    grid=np.arange(9000.,12501.,5.)
    profile,report=coupled_dvr_thermal_profile(op,hi,mu,np.empty((0,2,3)),[],[],[],[],0,grid,
        temperature_K=300.,initial_state_count=2,sigma_cm=50.,maximum_steps=40,
        checkpoint_steps=4,relative_l1_tolerance=1e-8)
    ei,ui=eigh(hi);ef,uf=eigh(h);p=np.exp(-(ei-ei[0])/(.6950348004861274*300.));p/=p.sum()
    exact=np.zeros(len(grid))
    for i in range(2):
        for a in range(3):
            packet=np.concatenate([mu[e,a]@ui[:,i] for e in range(2)])
            strength=abs(uf.T@packet)**2*p[i]
            exact+=np.exp(-.5*((grid[:,None]-(ef-ei[i]))/50.)**2)@strength/(np.sqrt(2*np.pi)*50.)
    np.testing.assert_allclose(profile,exact,atol=1e-12)
    assert report['retained_initial_probability']==pytest.approx(1.)
    assert not report['renormalized_retained_population']


def test_hybrid_resource_guard_and_hermiticity_are_not_bypassed():
    with pytest.raises(MemoryError):
        CoupledDVRThermalOperator(csr_matrix(np.eye(2)),np.eye(4),2,maximum_states=2,maximum_bytes=100000)
    with pytest.raises(ValueError,match='Hermitian'):
        CoupledDVRThermalOperator(csr_matrix([[1.,1.],[0.,1.]]),np.eye(4),2,maximum_states=20,maximum_bytes=100000)


def test_exact_sparse_active_actions_preserve_all_coefficients_and_complex_vectors():
    from scipy.sparse import csr_matrix,issparse
    from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
    rng=np.random.default_rng(42);n=24;nb=5
    active=np.diag(np.linspace(9000.,12000.,n));active[0,2]=active[2,0]=1e-25
    mixed=np.diag(np.linspace(-4.,7.,n));bath=csr_matrix(np.diag(np.arange(nb)*500.))
    complement=csr_matrix(np.diag(np.ones(nb-1),1)+np.diag(np.ones(nb-1),-1))
    operator=CoupledDVRThermalOperator(bath,active,1,mixed_terms=[(mixed,complement)],
        maximum_states=10000,maximum_bytes=10**8)
    assert issparse(operator._final_action)
    assert operator._final_action[0,2]==1e-25
    assert issparse(operator._mixed_actions[0][0])
    expected=np.kron(bath.toarray(),np.eye(n))+np.kron(np.eye(nb),active)+np.kron(complement.toarray(),mixed)
    probe=rng.normal(size=nb*n)+1j*rng.normal(size=nb*n)
    np.testing.assert_allclose(operator@probe,expected@probe,rtol=2e-15,atol=2e-11)
    dense=rng.normal(size=(n,n));dense=(dense+dense.T)/2
    dense_operator=CoupledDVRThermalOperator(bath,dense,1,maximum_states=10000,maximum_bytes=10**8)
    assert not issparse(dense_operator._final_action)
    np.testing.assert_allclose(dense_operator@probe,(np.kron(bath.toarray(),np.eye(n))+np.kron(np.eye(nb),dense))@probe,atol=2e-11)


def test_compiled_tensor_actions_match_full_kronecker_sum_with_zero_and_tiny_terms():
    from scipy.sparse import csr_matrix
    from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
    rng=np.random.default_rng(70);ne=2;nb=5;nl=8
    bath=rng.normal(size=(ne*nb,ne*nb));bath=csr_matrix((bath+bath.T)/2)
    active=np.diag(rng.normal(size=ne*nl));active[0,4]=active[4,0]=1e-25
    c=rng.normal(size=(nb,nb));c=csr_matrix((c+c.T)/2)
    dense=rng.normal(size=active.shape);dense=(dense+dense.T)/2
    sparse=np.diag(rng.normal(size=ne*nl))
    zero=csr_matrix((nb,nb));terms=[(sparse,c),(dense,c),(active,zero),(np.zeros_like(active),c),(sparse,c*1e-25)]
    op=CoupledDVRThermalOperator(bath,active,ne,mixed_terms=terms,
        maximum_states=10000,maximum_bytes=10**8)
    assert len(op.mixed)==5 and len(op._mixed_actions)==3
    physical=np.kron(bath.toarray(),np.eye(nl))
    # Independent coefficient ordering (electronic,bath,DVR).
    for e in range(ne):
        for f in range(ne):
            ei=slice(e*nb*nl,(e+1)*nb*nl);fi=slice(f*nb*nl,(f+1)*nb*nl)
            a=active[e*nl:(e+1)*nl,f*nl:(f+1)*nl]
            physical[ei,fi]+=np.kron(np.eye(nb),a)
            for a,b in terms:
                physical[ei,fi]+=np.kron(b.toarray(),a[e*nl:(e+1)*nl,f*nl:(f+1)*nl])
    x=rng.normal(size=ne*nb*nl)+1j*rng.normal(size=ne*nb*nl)
    np.testing.assert_allclose(op@x,physical@x,rtol=3e-15,atol=2e-13)


def test_term_local_empty_rows_do_not_remove_any_coefficient_state():
    from scipy.sparse import csr_matrix
    from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
    rng=np.random.default_rng(42);ne=2;nb=7;nl=8
    bath=rng.normal(size=(ne*nb,ne*nb));bath=csr_matrix((bath+bath.T)/2)
    active=np.diag(np.arange(ne*nl)+1.)
    b=np.zeros((nb,nb));b[1,5]=b[5,1]=1e-25
    factor=np.diag(rng.normal(size=ne*nl))
    op=CoupledDVRThermalOperator(bath,active,ne,mixed_terms=[(factor,csr_matrix(b))],
        maximum_states=10000,maximum_bytes=10**8)
    np.testing.assert_array_equal(op._mixed_rows[0],[1,5])
    expected=np.kron(bath.toarray(),np.eye(nl))
    for e in range(ne):
        for f in range(ne):
            es=slice(e*nb*nl,(e+1)*nb*nl);fs=slice(f*nb*nl,(f+1)*nb*nl)
            expected[es,fs]+=np.kron(np.eye(nb),active[e*nl:(e+1)*nl,f*nl:(f+1)*nl])
            expected[es,fs]+=np.kron(b,factor[e*nl:(e+1)*nl,f*nl:(f+1)*nl])
    x=rng.normal(size=ne*nb*nl)
    assert op.shape==(ne*nb*nl,ne*nb*nl)
    np.testing.assert_allclose(op@x,expected@x,rtol=3e-15,atol=2e-13)
