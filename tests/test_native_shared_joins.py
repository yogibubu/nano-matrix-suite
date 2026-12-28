"""Shared structural indices must preserve all occupation-dependent moments."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from matrix_trinity.native_resonant_property import NativeResonantProperty, _product_groups
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def make_provider(monkeypatch=None):
    rng=np.random.default_rng(514)
    n=3
    tensors=[rng.normal(size=(n,)*rank)*.1 for rank in (3,4,3,4)]
    arrays=[rng.normal(size=(2,)+(n,)*rank)+1j*rng.normal(size=(2,)+(n,)*rank) for rank in (1,2,3)]
    if monkeypatch is not None:
        class Ones:
            def integers(self,low,high,*,size,dtype):return np.ones(size,dtype=dtype)
        monkeypatch.setattr(np.random,'default_rng',lambda seed:Ones())
    return NativeResonantProperty(PairReducedField(np.array([811.,1229.,1973.]),*tensors,{}),*arrays,
                                 moment_cache_bytes=0,structural_cache_bytes=1024**2)


@pytest.mark.parametrize('collisions',[False,True])
def test_shared_joins_validate_full_keys_and_survive_local_eviction(monkeypatch,collisions):
    provider=make_provider(monkeypatch if collisions else None)
    first=np.array([1,-1,0],np.int64);second=np.array([0,1,-1],np.int64)
    memo=provider._field_cache()
    expected_first=_product_groups(0,0,first,provider.data,memo).copy()
    expected_second=_product_groups(0,0,second,provider.data,memo).copy()
    # Retain only the first query in the published snapshot.
    memo.joins.clear();memo.join_used[0]=0
    _product_groups(0,0,first,provider.data,memo)
    report=provider.share_structural_cache()
    assert report['entries'] and report['accounted_bytes']<=report['maximum_bytes']
    published=provider._shared_structural_joins
    frozen={int(k):(a.copy(),b.copy()) for k,(a,b) in published.items()}
    def check(_):
        local=provider._field_cache();local.joins.clear();local.join_used[0]=0
        np.testing.assert_array_equal(_product_groups(0,0,first,provider.data,local),expected_first)
        assert not len(local.joins)  # The immutable shared hit needs no local entry.
        np.testing.assert_array_equal(_product_groups(0,0,second,provider.data,local),expected_second)
        local.joins.clear();local.join_used[0]=0
        np.testing.assert_array_equal(_product_groups(0,0,first,provider.data,local),expected_first)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check,range(16)))
    assert len(published)==len(frozen)
    for key,(a,b) in published.items():
        np.testing.assert_array_equal(a,frozen[int(key)][0]);np.testing.assert_array_equal(b,frozen[int(key)][1])


def test_shared_cache_keeps_complex_hot_orders_and_snapshot_generations():
    provider=make_provider()
    initial=np.array([[1,0,0],[0,1,1],[0,0,2],[1,1,0]],np.int64)
    final=np.array([[0,1,1],[1,0,1],[0,1,0],[0,0,3]],np.int64)
    expected=provider.moments(initial,final)
    report=provider.share_structural_cache();assert report['entries']>0
    first=provider._shared_structural_joins
    def check(_):return provider.moments(initial,final)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for actual in pool.map(check,range(12)):np.testing.assert_array_equal(actual,expected)
    provider.share_structural_cache()
    assert provider._shared_structural_joins is not first
    np.testing.assert_array_equal(provider.moments(initial,final),expected)
    provider.structural_cache_bytes=0
    assert provider.share_structural_cache()==dict(entries=0,accounted_bytes=0,maximum_bytes=0)
    np.testing.assert_array_equal(provider.moments(initial,final),expected)
