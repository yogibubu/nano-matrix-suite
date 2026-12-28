"""Cumulative wavefunction support and actual path-kernel differences."""
import numpy as np
import pytest
from matrix_trinity.coherent_state_support import compact_root_columns,path_kernel_bounds


def test_norm_budget_is_cumulative_and_preserves_complex_phases():
    c=np.r_[np.sqrt(.92),np.full(100,np.sqrt(.08/100))*1j][:,None]
    sparse,report=compact_root_columns(c,.1)
    actual=sparse.toarray()
    assert sparse.nnz>=89
    assert report['maximum_removed_relative_norm']<=.1
    np.testing.assert_allclose(np.linalg.norm(actual,axis=0),np.linalg.norm(c,axis=0),atol=2e-15)
    np.testing.assert_allclose(np.linalg.norm(actual-c),report['maximum_normalized_root_error'],rtol=1e-13)
    phase=np.exp(.7j)
    shifted,_=compact_root_columns(c*phase,.1)
    np.testing.assert_allclose(shifted.toarray(),actual*phase,atol=2e-15)


def test_zero_budget_keeps_every_nonzero_coefficient():
    c=np.array([[1.,1e-200j],[0.,1.]])
    actual,_=compact_root_columns(c,0.)
    np.testing.assert_array_equal(actual.toarray(),c)
    with pytest.raises(ValueError,match='Zero-norm'):compact_root_columns(np.zeros((3,1)),.01)
    with pytest.raises(ValueError,match='tolerance'):compact_root_columns(c,np.nan)


def test_path_bound_includes_terminal_changes_and_waiting_times():
    a=np.zeros((1,3,3));a[0,0,1]=1;a[0,0,2]=.5;a[0,1,2]=.5
    v=np.array([[1.,.5,1.]])
    b=a.copy();b[0,0,2]=.75;b[0,1,2]=.25
    result=path_kernel_bounds(a,b,v)
    assert result['sequence_tv_upper_bound']==[.25]
    assert result['sequence_and_waiting_tv_upper_bound']==[.25]
    c=a.copy();c[:,:,2]*=2
    result=path_kernel_bounds(a,c,v)
    assert result['sequence_tv_upper_bound']==[0.]
    np.testing.assert_allclose(result['sequence_and_waiting_tv_upper_bound'],[.25],atol=1e-15)
    c=a.copy();c[:,:,2]=0
    assert path_kernel_bounds(a,c,v)['sequence_tv_upper_bound']==[1.]



def test_dense_and_sparse_inputs_give_the_same_complex_support():
    from scipy.sparse import csc_matrix
    rng=np.random.default_rng(18)
    c=rng.normal(size=(50,4))+1j*rng.normal(size=(50,4))
    c[10:]*=1e-4
    dense,first=compact_root_columns(c,.001)
    sparse,second=compact_root_columns(csc_matrix(c),.001)
    np.testing.assert_array_equal(dense.toarray(),sparse.toarray())
    assert first==second


def test_reference_column_budget_preserves_indices_and_never_changes_energies():
    from verify_cascade_probabilities import reference_columns
    theta=.001
    c=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]],complex)
    reference=dict(states=np.arange(3)[:,None],block_count=1,indices_0=np.array([1,2]),c_0=c,
        energies_cm=np.array([0.,10.,20.]))
    exact=reference_columns(reference).toarray()
    np.testing.assert_array_equal(exact[1:,1:],c)
    compact=reference_columns(reference,.01).toarray()
    np.testing.assert_allclose(compact,np.eye(3),atol=2e-15)
    np.testing.assert_array_equal(reference['energies_cm'],[0.,10.,20.])


def test_changed_coefficient_budget_cannot_resume_old_rate_columns(tmp_path):
    from coefficient_support_configuration import configure_support
    configure_support(tmp_path,.001)
    configure_support(tmp_path,.001,create=False)
    with pytest.raises(ValueError,match='support budget'):
        configure_support(tmp_path,.01)



def test_integer_input_is_normalized_in_floating_point():
    c=np.array([[1],[1]])
    result,_=compact_root_columns(c,.8)
    np.testing.assert_allclose(np.linalg.norm(result.toarray()),np.sqrt(2),atol=2e-15)
