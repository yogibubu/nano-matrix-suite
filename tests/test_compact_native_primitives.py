"""Exact compact integer powers and separated scalar Hamiltonian coefficients."""
import numpy as np
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def test_compact_and_wide_primitives_have_identical_orders_and_smaller_storage():
    from tests.test_trinity_reduced_transition_polynomials import _case
    rng,tensors,_,raw=_case(2,True)
    arrays=tuple(rng.normal(size=(6,)+(2,)*rank) for rank in (1,2,3))
    field=PairReducedField(*tensors,{})
    small=NativeResonantProperty(field,*arrays,compact_primitives=True,moment_cache_bytes=0)
    wide=NativeResonantProperty(field,*arrays,compact_primitives=False,moment_cache_bytes=0)
    for name in ('modes','annih','creation'):
        np.testing.assert_array_equal(getattr(small.data,name),getattr(wide.data,name))
    assert sum(getattr(small.data,k).nbytes for k in ('modes','annih','creation'))<sum(getattr(wide.data,k).nbytes for k in ('modes','annih','creation'))
    hterms=int(small.data.terms[small.data.offsets[2]])
    assert hterms==small.data.property_term_start==len(small.data.hamiltonian_coefficients)
    assert len(small.data.coefficients)+hterms==len(small.data.modes)
    initial=np.repeat([[0,0],[1,0],[0,1]],4,axis=0);final=np.tile(np.asarray(raw.states[:4]),(3,1))
    np.testing.assert_array_equal(small.moments(initial,final),wide.moments(initial,final))
