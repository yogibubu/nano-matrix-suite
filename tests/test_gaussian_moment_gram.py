import numpy as np
import pytest

from matrix_trinity.gaussian_moment_gram import gaussian_gram_on_lowering_closure
from matrix_trinity.vibronic_variational import _gaussian_overlap_grid,FiniteVibrationalStates,gaussian_number_moment


def test_sparse_gram_matches_dense_gaussian_recurrence():
    q=np.array([[.03,.01],[.01,-.02]]);r=np.array([[.91,.02],[.02,.94]]);h=np.array([.01,-.02])
    basis=np.array([[0,0],[4,0],[1,2],[0,3]],dtype=int)
    actual,diagnostics=gaussian_gram_on_lowering_closure(basis,q,r,h)
    maxima=basis.max(axis=0);dimensions=np.tile(maxima+1,2)
    strides=np.array([np.prod(dimensions[k+1:],dtype=int) for k in range(len(dimensions))],dtype=np.int64)
    table=_gaussian_overlap_grid(np.block([[q,r],[r,q]]),np.tile(h,2),dimensions,strides,1.)
    expected=table[(basis@strides[:2])[:,None]+(basis@strides[2:])[None,:]]
    np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=1e-12)
    assert diagnostics['initial_moment_grid_entries']<int(np.prod(dimensions))


def test_large_bounding_box_small_exact_closure():
    basis=np.vstack([np.zeros(4,dtype=int),np.eye(4,dtype=int)*8])
    gram,diagnostics=gaussian_gram_on_lowering_closure(basis,np.zeros((4,4)),np.eye(4),np.zeros(4),maximum_entries=2000)
    np.testing.assert_allclose(gram,np.eye(5),atol=1e-14)
    assert diagnostics['lowering_closure_size']==33
    with pytest.raises(MemoryError):
        gaussian_gram_on_lowering_closure(basis,np.zeros((4,4)),np.eye(4),np.zeros(4),maximum_entries=100)


def test_full_mehler_moment_fallback_preserves_norm():
    basis=np.vstack([np.zeros(4,dtype=int),np.eye(4,dtype=int)*8])
    coefficients=np.array([.7,.2,-.1,.3,.4]);coefficients/=np.linalg.norm(coefficients)
    state=FiniteVibrationalStates(basis,np.array([0.]),coefficients[:,None],np.ones(4),{})
    generator=np.block([[np.zeros((4,4)),np.eye(4)],[np.eye(4),np.zeros((4,4))]])
    result=gaussian_number_moment(generator,np.zeros(8),0.,state,maximum_grid_entries=2000)
    assert result['moment']==pytest.approx(1.,abs=1e-13)
    assert result['initial_moment_grid_entries']==33**2
