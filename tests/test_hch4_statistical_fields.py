from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from hch4_statistical_fields import intrinsic_restriction
from qualify_pas_hch4 import REPORT


def test_intrinsic_inverse_metric_is_not_a_contravariant_slice():
    packet=dict(G=np.array([[2.,.6],[.6,1.]]),G1=np.zeros((2,)*3),G2=np.zeros((2,)*4),
        hessian=np.eye(2),cubic=np.zeros((2,)*3),quartic=np.zeros((2,)*4))
    result=intrinsic_restriction(packet,[0])
    assert result.metric_sonic[0,0]==pytest.approx(2.-.6**2)
    assert result.pseudopotential_cm==0.


def test_full_native_field_is_unchanged_by_intrinsic_restriction():
    packet=dict(np.load(REPORT/'complete_hch4_fields/node_+0.000000000.npz'))
    result=intrinsic_restriction(packet,range(11))
    np.testing.assert_allclose(result.metric_sonic,packet['G'],atol=1e-11)
    np.testing.assert_allclose(result.metric_first_sonic,packet['G1'],atol=1e-11)
    np.testing.assert_allclose(result.metric_second_sonic,packet['G2'],atol=1e-10)
    assert result.pseudopotential_cm==pytest.approx(float(packet['scalar']),abs=1e-9)
