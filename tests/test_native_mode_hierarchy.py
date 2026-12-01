import numpy as np
import pytest
from matrix_trinity.native_modal_couplings import sample_connected_mode_hierarchy

def sample(fn,**kw):
    return sample_connected_mode_hierarchy(fn,mode_count=4,potential_identifier="test",**kw)

def test_connected_pair_triple_and_no_false_certificate():
    def fn(q):return 17+q.sum(axis=1)+2*q[:,0]*q[:,1]+3*q[:,0]*q[:,1]*q[:,2]
    result=sample(fn)
    assert result["pair_modes"].shape==(6,2)
    assert result["triple_modes"].shape==(4,3)
    for modes,values in zip(result["pair_modes"],result["pair_connected_cm"]):
        expected=2*np.prod(result["pair_displacements"],axis=1) if tuple(modes)==(0,1) else 0
        np.testing.assert_allclose(values,expected,atol=1e-12)
    for modes,values in zip(result["triple_modes"],result["triple_connected_cm"]):
        expected=3*np.prod(result["triple_displacements"],axis=1) if tuple(modes)==(0,1,2) else 0
        np.testing.assert_allclose(values,expected,atol=1e-12)
    assert not result["diagnostics"]["support_pruning_used"]
    assert not result["diagnostics"]["observable_convergence_certified"]

def test_four_body_invisible_to_pair_and_triple_cuts():
    result=sample(lambda q:np.prod(q,axis=1))
    assert np.all(result["pair_connected_cm"]==0)
    assert np.all(result["triple_connected_cm"]==0)
    assert not result["diagnostics"]["observable_convergence_certified"]

def test_budget_checked_before_evaluation():
    calls=[]
    with pytest.raises(MemoryError):sample(lambda q:calls.append(q),maximum_points=1)
    assert not calls

@pytest.mark.parametrize("value",[np.nan,complex(1,2)])
def test_invalid_energies(value):
    with pytest.raises(ValueError):sample(lambda q:np.full(len(q),value))
