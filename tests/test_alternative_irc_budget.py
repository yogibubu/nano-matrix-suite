"""Finite endpoint handling for the public-PES application driver."""
from pathlib import Path
import sys
import numpy as np
import pytest

BENCH=Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'
sys.path.insert(0,str(BENCH))
from h_ch4_internal_path import adaptive_irc


def potential(x):
    a,b,c=np.asarray(x).ravel()
    return (a*a-1)**2+b*b+c*c


def test_endpoint_stop_never_extends_dense_output_to_requested_length():
    result,_=adaptive_irc(potential,np.zeros((1,3)),np.ones(1),np.array([1.,0.,0.]),
        1,length=2.,gradient_stop=.01,maximum_rhs_calls=5000)
    assert result.status==1
    assert result.t[-1]<1.1
    assert abs(result.y[0,-1]-1)<.005


def test_budget_exhaustion_is_explicit():
    with pytest.raises(RuntimeError,match='RHS budget exceeded'):
        adaptive_irc(potential,np.zeros((1,3)),np.ones(1),np.array([1.,0.,0.]),
            1,length=2.,maximum_rhs_calls=1)
