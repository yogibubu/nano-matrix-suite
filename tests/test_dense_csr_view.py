import numpy as np
import pytest
from scipy.sparse import csr_matrix,csc_matrix,diags
from matrix_core.sparse_layout import dense_csr_view
from matrix_trinity.vibronic_sparse import _checked_matrix,SparseVibrationalHamiltonian
from matrix_trinity.vibronic_spectral_cache import _qualify
from types import SimpleNamespace

@pytest.mark.parametrize('complex_case',[False,True])
def test_readonly_zero_copy_rectangular_view(complex_case):
    a=np.arange(15.).reshape(3,5)+1
    if complex_case:a=a+1j*a
    m=csr_matrix(a);view=dense_csr_view(m)
    np.testing.assert_array_equal(view,a)
    assert np.shares_memory(view,m.data) and not view.flags.writeable
    assert m.data.flags.writeable
    with pytest.raises(ValueError):view[0,0]=12


def test_pattern_checked_without_trusting_csr_flags():
    m=csr_matrix(np.ones((3,3)))
    m.indices[1]=0;m.has_sorted_indices=True
    assert dense_csr_view(m) is None
    m=csr_matrix(np.ones((3,3)));m.indices[:3]=[2,1,0];m.has_sorted_indices=True
    assert dense_csr_view(m) is None
    assert dense_csr_view(csc_matrix(np.ones((3,3)))) is None
    assert dense_csr_view(diags(np.ones(3),format='csr')) is None

@pytest.mark.parametrize('complex_case',[False,True])
def test_streaming_hermiticity_and_nonfinite_checks(complex_case):
    rng=np.random.default_rng(92);a=rng.normal(size=(128,128))
    if complex_case:a=a+1j*rng.normal(size=a.shape)
    a=a+a.conj().T;m=csr_matrix(a)
    np.testing.assert_array_equal(_checked_matrix(m).data,m.data)
    bad=a.copy();bad[0,-1]+=.1
    with pytest.raises(ValueError,match='Hermitian'):_checked_matrix(csr_matrix(bad))
    bad=a.copy();bad[0,0]=np.nan
    with pytest.raises(ValueError,match='nonfinite'):_checked_matrix(csr_matrix(bad))


def test_dense_qualification_shares_values_and_retains_checks():
    rng=np.random.default_rng(93);u=np.linalg.qr(rng.normal(size=(96,96)))[0];e=np.arange(96.)
    m=csr_matrix((u*e)@u.T)
    result=_qualify(SimpleNamespace(matrix_cm=m),e,u,workers=1)
    assert result['residual_dense_values_shared']
    assert result['maximum_residual_cm']<1e-10
    bad=e.copy();bad[3]+=.1
    with pytest.raises(ArithmeticError):_qualify(SimpleNamespace(matrix_cm=m),bad,u,workers=1)


def test_immutable_hamiltonian_caches_only_readonly_view():
    m=csr_matrix(np.ones((3,3))+np.eye(3))
    h=SparseVibrationalHamiltonian(np.arange(3,dtype=int)[:,None],np.array([1.]),m,{})
    view=h.dense_matrix_view
    assert view is h.dense_matrix_view and np.shares_memory(view,h.matrix_cm.data)
    assert not view.flags.writeable
