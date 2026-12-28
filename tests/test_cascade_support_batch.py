"""Support failures must retain valid parallel results and distinct requests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.parametrize('parallel',[False,True])
@pytest.mark.parametrize('completion_order',[False,True])
def test_support_collection_preserves_all_successful_queued_pairs(parallel,completion_order):
    from extend_cached_cascade import native_pair_batches,ResonantSupportBatch
    class Provider:
        def moments(self,initial,final):
            for n in initial:
                if n[0]%11==0:
                    raise ValueError('resonant support required',n.copy(),np.array([1000]),.5,0.,.1)
            return (initial-final)[:,None,:]
    states=np.arange(1024).reshape(-1,1);needed=np.column_stack((np.arange(512),np.arange(512)+512));accepted=[]
    with (ThreadPoolExecutor(max_workers=2) if parallel else nullcontext(None)) as pool:
        stream=native_pair_batches(Provider(),states,needed,pool,2 if parallel else 1,
            batch_size=32,completion_order=completion_order,collect_support_requests=True)
        with pytest.raises(ResonantSupportBatch) as error:
            for pairs,orders in stream:
                np.testing.assert_array_equal(orders,-512)
                assert np.all(pairs[:,0]%11!=0)
                accepted.extend(pairs[:,0].tolist())
    requests=error.value.support_requests
    assert len(requests)>=2 and len(accepted)==len(set(accepted))
    failed=[r['occupations'][0][0] for r in requests]
    expected=np.arange(512 if parallel else 32)
    assert sorted(accepted+failed)==expected.tolist()
    assert error.value.args[0]=='resonant support required'


def test_collection_never_swallows_an_unrelated_failure():
    from extend_cached_cascade import native_pair_batches
    class Provider:
        def moments(self,*args):raise ValueError('field is inconsistent')
    with pytest.raises(ValueError,match='field is inconsistent'):
        list(native_pair_batches(Provider(),np.array([[0],[1]]),[(0,1)],collect_support_requests=True))


@pytest.mark.parametrize('parallel',[False,True])
@pytest.mark.parametrize('completion_order',[False,True])
def test_full_budget_scan_collects_requests_beyond_initial_queue(parallel,completion_order):
    from extend_cached_cascade import native_pair_batches,ResonantSupportBatch
    class Provider:
        def moments(self,initial,final):
            for n in initial:
                if n[0]%521==0:
                    raise ValueError('resonant support required',n.copy(),np.array([10000]),.5,0.,.1)
            return (initial-final)[:,None,:]
    states=np.arange(8192).reshape(-1,1)
    needed=np.column_stack((np.arange(4096),np.arange(4096)+4096));accepted=[]
    with (ThreadPoolExecutor(max_workers=2) if parallel else nullcontext(None)) as pool:
        with pytest.raises(ResonantSupportBatch) as error:
            for pairs,orders in native_pair_batches(Provider(),states,needed,pool,2 if parallel else 1,
                    batch_size=16,completion_order=completion_order,collect_support_requests=True,scan_support_budget=True):
                np.testing.assert_array_equal(orders,-4096);accepted.extend(pairs[:,0].tolist())
    failed=[r['occupations'][0][0] for r in error.value.support_requests]
    assert failed==list(range(0,4096,521))
    assert len(accepted)==len(set(accepted))
    assert sorted(accepted+failed)==list(range(4096))


def test_full_support_scan_honors_stop_and_preserves_accepted_pairs():
    from extend_cached_cascade import native_pair_batches,ResonantSupportBatch
    class Provider:
        def moments(self,initial,final):
            for n in initial:
                if n[0]%17==0:
                    raise ValueError('resonant support required',n.copy(),np.array([1000]),.5,0.,.1)
            return (initial-final)[:,None,:]
    accepted=[];states=np.arange(128).reshape(-1,1)
    needed=np.column_stack((np.arange(64),np.arange(64)+64))
    with pytest.raises(ResonantSupportBatch) as error:
        for pairs,_ in native_pair_batches(Provider(),states,needed,batch_size=8,
                collect_support_requests=True,scan_support_budget=True,stop=lambda:len(accepted)>=15):
            accepted.extend(pairs[:,0].tolist())
    assert sorted(accepted+[r['occupations'][0][0] for r in error.value.support_requests])==list(range(16))


def test_full_support_scan_requires_explicit_collection():
    from extend_cached_cascade import native_pair_batches
    with pytest.raises(ValueError,match='requires request collection'):
        list(native_pair_batches(None,np.zeros((1,1),int),[(0,0)],scan_support_budget=True))
