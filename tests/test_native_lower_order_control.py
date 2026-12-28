"""Partial native control must match full lower orders without poisoning cache."""
import numpy as np
import pytest
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField
from tests.test_trinity_reduced_transition_polynomials import _case


@pytest.mark.parametrize('metric',[False,True])
def test_lower_order_control_is_complete_and_separate_from_full_moment_cache(metric):
    rng,tensors,_,raw=_case(2,metric)
    arrays=tuple(rng.normal(size=(3,)+(2,)*r) for r in (1,2,3))
    native=NativeResonantProperty(PairReducedField(*tensors,{}),*arrays)
    initial=np.repeat([[0,1]],len(raw.states),axis=0);final=np.asarray(raw.states)
    control=native.lower_order_moments(initial,final)
    assert control.shape==(len(final),2,3) and not native._moment_cache
    full=native.moments(initial,final)
    np.testing.assert_array_equal(control,full[:,:2])
    assert np.any(full[:,2]) and native._moment_cache
    np.testing.assert_array_equal(native.lower_order_moments(initial,final),control)
    with pytest.raises(ValueError):native.lower_order_moments(initial[:,:1],final)
