"""Independent polynomial, infinite-tail and correlated-source translation checks."""
import numpy as np
import pytest
from scipy.linalg import expm
from matrix_trinity.tensor_basis_translation import (
    translated_oscillator_factors,_weyl_rectangle,_poisson_polynomial_tail,
    translate_correlated_tensor_source)


def test_weyl_factors_and_projected_polynomials_against_large_exponential():
    from matrix_trinity.thermal_tensor_response import oscillator_factors
    n=48;d=.6;a=np.diag(np.sqrt(np.arange(1,n)),1)
    D=expm(d*(a.T-a)/np.sqrt(2));actual=_weyl_rectangle(16,6,d)
    np.testing.assert_allclose(actual,D[:16,:6],atol=2e-15,rtol=2e-13)
    old=oscillator_factors(n);new=translated_oscillator_factors(6,d)
    for i in [0,1,2,3,4]:
        np.testing.assert_allclose(D[:,:6].T@old[i]@D[:,:6],new[i],atol=2e-13,rtol=2e-13)
    assert new[2][-1,-1]-(new[0]@new[0])[-1,-1]==pytest.approx(3.)


def test_positive_infinite_tail_bounds_dominate_explicit_weyl_tails():
    for d in [.01,.8,2.4]:
        matrix=_weyl_rectangle(150,7,d)
        for n in range(7):
            for start in [12,25,60]:
                bound=_poisson_polynomial_tail(d*d/2,n,start)
                actual=float(np.sum(matrix[start:,n]**2))
                assert actual<=bound*(1+1e-12)
                assert np.isfinite(bound) and 0<=bound<=1


def test_entangled_correlated_packet_inverse_translation_and_no_normalization():
    qtn=pytest.importorskip('quimb.tensor')
    rng=np.random.default_rng(42);dims=[1,2,2,32,32]
    vector=np.zeros(dims);vector[:,:,:,:3,:3]=rng.normal(size=(1,2,2,3,3));vector/=np.linalg.norm(vector)
    state=qtn.MatrixProductState.from_dense(vector.ravel(),dims=dims,cutoff=0.)
    result,audit=translate_correlated_tensor_source(state,[.35,-.28],absolute_error=1e-12,maximum_bytes=10**8)
    expected=np.einsum('mi,nj,abcij->abcmn',_weyl_rectangle(32,32,-.35),_weyl_rectangle(32,32,.28),vector)
    np.testing.assert_allclose(result.to_dense().reshape(dims),expected,atol=2e-14)
    assert audit['coefficient_error_bound']<=1e-12 and audit['normalization_changed'] is False
    assert np.linalg.norm(result.to_dense())==pytest.approx(1.,abs=2e-14)


def test_inadequate_translated_space_is_rejected_instead_of_rescaled():
    qtn=pytest.importorskip('quimb.tensor')
    state=qtn.MatrixProductState.from_dense(np.array([1.,0.,0.,0.]),dims=[1,1,1,2,2],cutoff=0.)
    with pytest.raises(ValueError,match='enlarge modal space'):
        translate_correlated_tensor_source(state,[2.,0.],absolute_error=1e-12,maximum_bytes=10**8)


def test_full_DVR_kinetic_potential_and_HT_are_transformed_together():
    pytest.importorskip('quimb.tensor')
    from functools import reduce
    from test_state_displaced_oscillators import _fields
    from matrix_trinity.thermal_tensor_response import thermal_product_fields,quadratic_product_mpo
    initial,final,optical=_fields(forces=(400.,-300.));rng=np.random.default_rng(108)
    initial.update(dvr_hamiltonian_cm=np.array([[0.,7.],[7.,450.]]),
        dvr_mixed_potential_cm=np.array([[[0.,20.],[20.,0.]]]),
        dvr_mixed_momentum_imag_cm=np.array([[[0.,5.],[-5.,0.]]]))
    q=rng.normal(size=(4,4));p=rng.normal(size=(4,4))
    final.update(dvr_hamiltonian_cm=np.kron(np.diag([10000.,11000.]),np.eye(2))+np.kron(np.eye(2),initial['dvr_hamiltonian_cm']),
        dvr_mixed_potential_cm=np.array([15*(q+q.T)]),
        dvr_mixed_momentum_imag_cm=np.array([3*(p-p.T)]),
        potential_cm=np.array([[[640.]],[[550.]]]),kinetic_cm=np.array([[[605.]],[[590.]]]))
    optical['dvr_dipoles_au']=np.array([[np.eye(2),.2*np.eye(2),.1*np.eye(2)],
        [.4*np.eye(2),.3*np.eye(2),.2*np.eye(2)]])
    offset=np.array([.2,-.15]);small=4;large=14
    old=thermal_product_fields(initial,final,optical,300.,[large],[large])
    new=thermal_product_fields(initial,final,optical,300.,[small],[small],coordinate_offsets=offset)
    transform=np.kron(np.eye(8),np.kron(_weyl_rectangle(large,small,offset[0]),_weyl_rectangle(large,small,offset[1])))
    def dense(terms):return sum(t.coefficient*reduce(np.kron,t.factors) for t in terms)
    for key in ['preparation','response']:
        np.testing.assert_allclose(transform.T@dense(old[key])@transform,dense(new[key]),atol=2e-9,rtol=2e-13)
    for a in range(3):
        np.testing.assert_allclose(transform.T@dense(old['optical'][a])@transform,dense(new['optical'][a]),atol=2e-13,rtol=2e-13)
    mpo,audit=quadratic_product_mpo(new,operator_error_tolerance=1e-8,maximum_workspace_bytes=10**8)
    assert audit['qualified']
    np.testing.assert_allclose(mpo.to_dense(),dense(new['response']),atol=2e-9,rtol=2e-13)
