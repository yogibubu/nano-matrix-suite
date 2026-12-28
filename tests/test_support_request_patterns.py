"""Batching a mode pattern agrees with independent oscillator matrix elements."""
from itertools import permutations,product
from pathlib import Path
import socket
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Numerical operator tests run only on Oracle')
@pytest.mark.parametrize('gap',[0.,.04])
@pytest.mark.parametrize('metric',[False,True])
def test_pattern_screen_matches_independent_quartic_matrix_elements(gap,metric):
    from expand_support_request_patterns import screen_shift,request_shifts
    from matrix_trinity.curvilinear_vpt2 import _SelectedOperatorEvaluator
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    w=np.array([1000.,3000.+gap]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4);g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    for ix in set(permutations((0,0,0,1))):f4[ix]=.8
    if metric:g2[0,0,0,1]=g2[0,0,1,0]=.03
    states=np.array([n for n in product(range(4),repeat=2) if sum(n)<=3],np.int64)
    mask={tuple(n):frozenset((tuple(n),)) for n in states}
    mask[(0,1)]=frozenset(((0,1),(3,0)));mask[(3,0)]=frozenset(((0,1),(3,0)))
    field=PairReducedField(w,f3,f4,g1,g2,mask)
    provider=NativeResonantProperty(field,np.ones((1,2)),np.zeros((1,2,2)),np.zeros((1,2,2,2)))
    independent=_SelectedOperatorEvaluator(f3,f4,g1,g2)
    patterns=request_shifts(dict(pairs=[[[1,1],[4,0]],[[4,0],[1,1]],[[0,1],[1,0]]]),2)
    assert len(patterns)==2
    selected_outside=0
    for pattern in patterns:
        for shift in (pattern,-pattern):
            actual,values=screen_shift(states,shift,provider.data,provider._field_cache(),.3)
            expected=[]
            denominator=abs(float(w@shift))
            for k,n in enumerate(states):
                m=n+shift
                if np.any(m<0) or field.internal(tuple(n),tuple(shift)):
                    expected.append(False);continue
                forward=independent.element(tuple(n),tuple(m),order=4)
                reverse=independent.element(tuple(m),tuple(n),order=4)
                np.testing.assert_allclose(values[k],[forward,reverse],atol=2e-12,rtol=2e-12)
                largest=max(abs(forward),abs(reverse))
                keep=largest>1e-12 and (denominator<=provider.data.tolerance or largest>.3*denominator)
                expected.append(keep)
                selected_outside+=bool(keep and tuple(m) not in mask)
            np.testing.assert_array_equal(actual,expected)
    assert selected_outside>0


def test_requested_shift_validation_and_orientation():
    from expand_support_request_patterns import request_shifts
    shifts=request_shifts(dict(pairs=[[[1,1],[4,0]],[[4,0],[1,1]]]),2)
    np.testing.assert_array_equal(shifts,[[3,-1]])
    with pytest.raises(ValueError,match='even second-order'):request_shifts(dict(pairs=[[[1,0],[0,2]]]),2)
