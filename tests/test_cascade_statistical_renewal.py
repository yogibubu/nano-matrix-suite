"""Residence-preserving statistical closure on analytically soluble cells."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from cascade_statistical_renewal import renewal_weights


def test_uniform_arrivals_preserve_branching_and_mean_holding_time():
    # Two donors share branching probabilities but have unequal lifetimes.
    rates=np.array([1.,9.]);branch=np.array([.25,.75])
    weights=renewal_weights(np.array([0,0]),rates)
    effective=(branch[:,None]*rates)@weights
    np.testing.assert_allclose(effective/effective.sum(),branch)
    np.testing.assert_allclose(1/effective.sum(),np.mean(1/rates))
    assert not np.isclose(1/rates.mean(),np.mean(1/rates))


def test_nonuniform_arrivals_and_selection_are_normalized_separately():
    labels=np.array([0,0,0,1,2]);rates=np.array([1.,3.,9.,0.,4.])
    selected=np.array([True,False,True,True,True]);arrivals=np.array([.2,.3,.5,1.,2.])
    w=renewal_weights(labels,rates,selected,arrivals)
    expected=np.array([.2,0.,.5/9,0.,0.]);expected[:3]/=expected[:3].sum();expected[4]=1
    np.testing.assert_allclose(w,expected)
    # Very slow decays remain finite after scaling.
    np.testing.assert_allclose(renewal_weights(np.array([0,0]),[1e-320,1e-319]),[10/11,1/11])


def test_dark_cells_and_missing_donors_are_not_filled_statistically():
    np.testing.assert_array_equal(renewal_weights(np.array([0,1]),[0.,0.]),[0.,0.])
    with pytest.raises(ValueError,match='separate'):
        renewal_weights(np.array([0,0]),[0.,1.])
    with pytest.raises(ValueError,match='donor'):
        renewal_weights(np.array([0,0]),[1.,2.],[False,False])
    with pytest.raises(ValueError,match='finite'):
        renewal_weights(np.array([0]),[np.nan])
