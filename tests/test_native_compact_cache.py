"""Compact scalar-cache keys must never truncate an occupation or shift."""
import numpy as np
import pytest
from matrix_trinity.native_resonant_property import NativeResonantProperty, _remember
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def provider(compact, *, dense=False):
    rng=np.random.default_rng(906);n=3
    tensors=[rng.normal(size=(n,)*r)*.01 if dense else np.zeros((n,)*r) for r in (3,4,3,4)]
    arrays=[rng.normal(size=(2,)+(n,)*r) for r in (1,2,3)]
    return NativeResonantProperty(PairReducedField(np.array([811.,1229.,1973.]),*tensors,{}),*arrays,
                                 compact_field_cache=compact,moment_cache_bytes=0,field_cache_bytes=1024**2)


def test_compact_cache_fits_more_complete_keys_in_same_budget():
    compact=provider(True);wide=provider(False)
    a,b=compact._field_cache(),wide._field_cache()
    assert a.occupations.dtype==a.shifts.dtype==np.int8
    assert b.occupations.dtype==b.shifts.dtype==np.int64
    assert len(a.kinds)>len(b.kinds)
    for cache in (a,b):
        assert sum(x.nbytes for x in (cache.kinds,cache.occupations,cache.shifts,cache.values))<=1024**2


@pytest.mark.parametrize('key,value', [('occupation',-129),('occupation',-128),('occupation',127),('occupation',128),
                                      ('shift',-129),('shift',-128),('shift',127),('shift',128),('occupation',1000000)])
def test_out_of_range_keys_invalidate_slot_without_changing_value(key,value):
    cache=provider(True)._field_cache()
    n=np.zeros(3,np.int64);shift=np.zeros(3,np.int64)
    _remember(0,5,n,shift,2+3j,cache)
    (n if key=='occupation' else shift)[1]=value
    assert _remember(0,7,n,shift,4-9j,cache)==4-9j
    if -128<=value<=127:
        assert cache.kinds[0]==7
        np.testing.assert_array_equal(cache.occupations[0],n);np.testing.assert_array_equal(cache.shifts[0],shift)
    else:
        assert cache.kinds[0]==-1
    # A later small request can reuse the slot; no truncated large key survives.
    low=np.zeros(3,np.int64)
    _remember(0,5,low,low,2+3j,cache)
    assert cache.kinds[0]==5
    np.testing.assert_array_equal(cache.occupations[0],low);np.testing.assert_array_equal(cache.shifts[0],low)


def test_compact_and_wide_caches_preserve_all_orders_above_byte_range():
    compact=provider(True,dense=True);wide=provider(False,dense=True)
    initial=np.array([[1,0,0],[0,1,1],[128,0,0],[256,0,1]],np.int64)
    final=np.array([[0,1,1],[1,0,1],[127,1,1],[255,1,2]],np.int64)
    expected=wide.moments(initial,final)
    np.testing.assert_array_equal(compact.moments(initial,final),expected)
    compact.share_structural_cache()
    np.testing.assert_array_equal(compact.moments(initial,final),expected)
