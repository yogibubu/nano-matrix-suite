"""Continuous acquisition keeps exact pair results and bounded work queues."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event, local

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


def test_completion_stream_advances_past_a_slow_first_window():
    from extend_cached_cascade import native_pair_batches
    released=Event()
    class Provider:
        def moments(self, initial, final):
            if initial[0,0]==0:
                assert released.wait(5), 'A window barrier prevented later work'
            if initial[0,0]>=256:
                released.set()
            return (initial[:,None,:]+1j*final[:,None,:])
    states=np.arange(1024).reshape(-1,1)
    pairs=np.column_stack((np.arange(512),np.arange(512)+512))
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups=list(native_pair_batches(Provider(),states,pairs,pool,2,completion_order=True))
    actual_pairs=np.concatenate([p for p,v in groups])
    actual=np.concatenate([v for p,v in groups])
    order=np.argsort(actual_pairs[:,0])
    np.testing.assert_array_equal(actual_pairs[order],pairs)
    np.testing.assert_array_equal(actual[order,0,0],pairs[:,0]+1j*pairs[:,1])


@pytest.mark.parametrize('workers',[1,3])
def test_default_stream_retains_input_order(workers):
    from extend_cached_cascade import native_pair_batches
    class Provider:
        def moments(self,initial,final):
            return (initial-final)[:,None,:]
    states=np.arange(1190).reshape(-1,1)
    pairs=np.column_stack((np.arange(595),np.arange(595)+595))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups=list(native_pair_batches(Provider(),states,pairs,pool,workers))
    np.testing.assert_array_equal(np.concatenate([p for p,v in groups]),pairs)
    np.testing.assert_array_equal(np.concatenate([v for p,v in groups]),-595)


def test_time_checkpoint_drains_and_returns_all_submitted_results():
    from extend_cached_cascade import native_pair_batches
    stop=Event();completed=[]
    class Provider:
        def moments(self,initial,final):
            completed.extend(initial[:,0].tolist())
            stop.set()
            return (initial-final)[:,None,:]
    states=np.arange(4096).reshape(-1,1)
    pairs=np.column_stack((np.arange(2048),np.arange(2048)+2048))
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups=list(native_pair_batches(Provider(),states,pairs,pool,2,
                                       completion_order=True,stop=stop.is_set))
    returned=np.concatenate([p for p,v in groups])
    assert len(returned)<len(pairs)
    assert sorted(returned[:,0].tolist())==sorted(completed)
    np.testing.assert_array_equal(np.concatenate([v for p,v in groups]),-2048)


def test_completion_pass_does_not_replace_ordinary_large_column_progress():
    from cascade_acquisition_budget import select_source
    frontier=np.array([.7,.001,.00001])
    counts=np.array([10000,20,0])
    assert select_source(frontier,{},counts,100)==(0,10000)
    assert select_source(frontier,{},counts,100,prefer_complete=True)==(1,20)
    assert select_source(frontier,{1:None,2:None},counts,100,prefer_complete=True)==(0,10000)
    assert select_source(frontier,{1:None,2:None},counts,100)==(0,10000)
    assert select_source(frontier,{},counts,0,prefer_complete=True)==(2,0)


def test_out_of_order_journal_preserves_complex_coherent_projection():
    from cascade_moment_index import SparseMomentIndex
    rng=np.random.default_rng(31);n=7
    pairs=np.column_stack(np.triu_indices(n))
    orders=rng.normal(size=(len(pairs),3,6))+1j*rng.normal(size=(len(pairs),3,6))
    orders[pairs[:,0]==pairs[:,1]]=orders[pairs[:,0]==pairs[:,1]].real
    ordered=SparseMomentIndex(n);streamed=SparseMomentIndex(n)
    ordered.add(pairs,orders)
    for take in np.array_split(rng.permutation(len(pairs)),9):
        streamed.add(pairs[take],orders[take])
    coefficients=rng.normal(size=n)+1j*rng.normal(size=n)
    actual=streamed.contract(np.arange(n),coefficients)
    np.testing.assert_array_equal(actual,ordered.contract(np.arange(n),coefficients))
    dense=np.zeros((n,n,6),complex)
    for (i,j),value in zip(pairs,orders.sum(axis=1)):
        dense[i,j]=value.conjugate();dense[j,i]=value
    np.testing.assert_allclose(actual,np.einsum('ijk,j->ik',dense,coefficients),atol=1e-13)


def test_live_stages_retain_worker_local_contractions_and_clean_up_failures():
    from run_sparse_cascade import acquisition_pool
    memory=local();session={}
    def cache():
        if not hasattr(memory,'value'):memory.value=object()
        return memory.value
    with acquisition_pool(session,1) as pool:first=pool.submit(cache).result()
    with acquisition_pool(session,1) as pool:assert pool.submit(cache).result() is first
    # Explicit worker-count changes create a new pool, with no shared workspace.
    with acquisition_pool(session,2) as pool:assert pool.submit(cache).result() is not first
    with pytest.raises(RuntimeError,match='failure'):
        with acquisition_pool(session,2):raise RuntimeError('failure')
    assert 'worker_pool' not in session


@pytest.mark.parametrize('cache_bytes',[0,128,1024**2])
def test_sandwich_cache_is_exact_with_colliding_shift_hashes(monkeypatch,cache_bytes):
    import matrix_trinity.native_resonant_property as module
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    class Ones:
        def integers(self,low,high,*,size,dtype):
            return np.ones(size,dtype=dtype)
    rng=np.random.default_rng(711)
    monkeypatch.setattr(module.np.random,'default_rng',lambda seed:Ones())
    n=4
    field=PairReducedField(np.arange(n)*139.+1000.,rng.normal(size=(n,)*3),
        np.zeros((n,)*4),np.zeros((n,)*3),np.zeros((n,)*4),{})
    provider=module.NativeResonantProperty(field,*(rng.normal(size=(2,)+(n,)*rank)
        for rank in (1,2,3)),structural_cache_bytes=cache_bytes)
    memo=provider._field_cache();data=provider.data
    width=data.offsets[3]-data.offsets[2]
    for shift in [np.array([3,0,0,0]),np.array([0,3,0,0]),np.array([3,0,0,0])]:
        expected=[]
        for left in range(data.offsets[1]):
            for linear in range(data.offsets[2],data.offsets[3]):
                if module._find(0,shift-data.shifts[left]-data.shifts[linear],data)>=0:
                    expected.append(left*width+linear-data.offsets[2])
        np.testing.assert_array_equal(module._sandwich_groups(shift,data,memo),expected)
        before=memo.join_statistics[0]
        np.testing.assert_array_equal(module._sandwich_groups(shift,data,memo),expected)
        if cache_bytes==1024**2:
            assert memo.join_statistics[0]==before+1
        assert memo.join_used[0]<=cache_bytes
