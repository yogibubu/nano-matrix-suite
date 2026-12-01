"""Partial finite-P spectra and transition strengths against full diagonalization."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from matrix_pdvci.symmetry import block_eigh
from matrix_pdvci.targeted import target_problem
from matrix_pdvci.selection import DressedSelectionSettings


@pytest.mark.parametrize('complex_input', [False, True])
def test_partial_symmetry_roots_match_complete_spectrum(complex_input):
    rng=np.random.default_rng(20261121)
    size=90
    labels=tuple((-1 if i%3 else 1,) for i in range(size))
    a=rng.normal(size=(size,size))
    if complex_input:
        a=a+1j*rng.normal(size=a.shape)
    h=a+a.conj().T
    chars=np.array(labels)
    h*=np.all(chars[:,None]==chars[None,:],axis=-1)
    e,u,sectors=block_eigh(h,labels)
    partial,v,ps=block_eigh(csr_matrix(h),labels,roots=7)
    np.testing.assert_allclose(partial,e[:7],atol=1e-10)
    np.testing.assert_allclose(abs(u[:,:7].conj().T@v),np.eye(7),atol=1e-10)
    assert ps==sectors[:7]
    np.testing.assert_allclose(h@v-v*partial,0,atol=1e-9)


def test_complete_candidate_target_strength_matches_full_reference():
    rng=np.random.default_rng(9021)
    n=70
    a=rng.normal(size=(n,n));h=a+a.T
    a=rng.normal(size=(n,n));dipole=a+a.T
    e,u=np.linalg.eigh(h)
    result,unsafe=target_problem(csr_matrix(h),(),np.arange(n),np.array([],int),
                                  ((1,),)*n,DressedSelectionSettings(roots=6))
    energies,v,wave,*_=result
    assert len(unsafe)==0 and wave.internal_second is None
    np.testing.assert_allclose(energies,e[:6],atol=1e-10)
    np.testing.assert_allclose(abs(v.conj().T@dipole@v)**2,
                               abs(u[:,:6].T@dipole@u[:,:6])**2,atol=1e-9)


@pytest.mark.parametrize('use_symmetry',[False,True])
def test_saved_pruned_natural_modals_equal_full_tensor_partial_trace(use_symmetry):
    from itertools import product
    from matrix_pdvci.mcscf import natural_modal_chart_from_states
    from matrix_pdvci.symmetry import ProductSymmetry
    dims=(5,4,3)
    all_rows=np.array(list(product(*(range(d) for d in dims))))
    keep=np.flatnonzero(all_rows.sum(axis=1)<=4)
    rows=all_rows[keep]
    rng=np.random.default_rng(2005)
    c=rng.normal(size=(len(rows),3))+1j*rng.normal(size=(len(rows),3))
    symmetry=None
    if use_symmetry:
        symmetry=ProductSymmetry(tuple(tuple(((-1)**i,) for i in range(d)) for d in dims))
        for j in range(c.shape[1]):
            c[rows.sum(axis=1)%2!=j%2,j]=0
    c/=np.linalg.norm(c,axis=0)
    full=np.zeros((len(all_rows),3),complex);full[keep]=c
    weights=np.array([.5,.3,.2])
    kwargs=dict(weights=weights,symmetry=symmetry)
    a=natural_modal_chart_from_states(c,dims,(3,2,2),occupations=rows,**kwargs)
    b=natural_modal_chart_from_states(full,dims,(3,2,2),**kwargs)
    for u,v in zip(a[0],b[0]):
        np.testing.assert_allclose(u@u.conj().T,v@v.conj().T,atol=2e-12)
        np.testing.assert_allclose(u.conj().T@u,np.eye(u.shape[1]),atol=2e-12)
