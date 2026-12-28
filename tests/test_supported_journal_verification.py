"""Distributed and exhaustive saved-order checks retain explicit scope."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.parametrize('samples',[0,1,7,23,50])
def test_local_journal_selection_matches_global_inventory(samples):
    from verify_supported_journal import JournalSelection
    lengths=[0,3,0,6,1,13,0]
    total=sum(lengths)
    expected=(np.arange(total) if samples==0 else
        np.unique(np.linspace(0,total-1,min(total,samples),dtype=np.int64)))
    selection=JournalSelection(total,samples)
    assert selection.count==len(expected)
    offset=0;reconstructed=[]
    for length in lengths:
        local=selection.local(offset,length)
        np.testing.assert_array_equal(local,expected[(expected>=offset)&(expected<offset+length)]-offset)
        reconstructed.extend((local+offset).tolist());offset+=length
    np.testing.assert_array_equal(reconstructed,expected)


def test_exhaustive_selection_does_not_allocate_the_global_inventory():
    from verify_supported_journal import JournalSelection
    selection=JournalSelection(10**12,0)
    assert selection.indices is None and selection.count==10**12
    np.testing.assert_array_equal(selection.local(10**12-4,4),[0,1,2,3])


def test_ordered_chunks_overlap_with_bounded_prefetch_and_skip_cached_work():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    import time
    from verify_supported_journal import ordered_audit_jobs
    lock=Lock();active=0;peak=0;called=[];produced=[]
    def jobs():
        for i in range(18):
            produced.append(i)
            yield dict(index=i,cached={'checked':1} if i==0 else None)
    def evaluate(job):
        nonlocal active,peak
        with lock:
            active+=1;peak=max(peak,active);called.append(job['index'])
        time.sleep(.02)
        with lock:active-=1
        return {'checked':job['index']}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=ordered_audit_jobs(pool,jobs(),evaluate,8)
        first=next(results)
        assert len(produced)==8
        completed=[first,*results]
    assert [job['index'] for job,_ in completed]==list(range(18))
    assert sorted(called)==list(range(1,18))
    assert peak==4


def test_completed_parallel_receipts_survive_early_aggregation_stop(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from verify_supported_journal import ordered_audit_jobs
    def evaluate(job):
        time.sleep(.01)
        (tmp_path/str(job['index'])).write_text('checked')
        return {'checked':1}
    jobs=iter(dict(index=i,cached=None) for i in range(20))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=ordered_audit_jobs(pool,jobs,evaluate,6)
        first,_=next(results)
        assert first['index']==0
        results.close()
    # Completed workers retain receipts even though the consumer only accepted
    # the first result. Pending work was bounded, rather than all 20 chunks.
    receipts=list(tmp_path.iterdir())
    assert 1<=len(receipts)<=6
    assert all(path.read_text()=='checked' for path in receipts)


@pytest.mark.parametrize('samples,expected_verified',[(1,True),(0,False)])
def test_verification_preserves_archive_and_resumes_checked_chunks(tmp_path,monkeypatch,samples,expected_verified):
    import verify_supported_journal as module
    case=tmp_path/'case';model=tmp_path/'model';archive=tmp_path/'archive';out=tmp_path/'verification'
    case.mkdir();model.mkdir();(archive/'bare_parts').mkdir(parents=True)
    np.savez(case/'field.npz',placeholder=1)
    np.savez(case/'dipole.npz',D1=np.zeros((3,2)),D2=np.zeros((3,2,2)),D3_repeated_model=np.zeros((3,2,2,2)))
    states=np.array([[0,0],[1,0],[0,1]],np.int64)
    np.savez(model/'reference.npz',identity='reference',states=states)
    journal=archive/'bare_parts/part_000000.npz'
    np.savez(journal,identity='reference',pairs=np.array([[0,1],[0,2]]),orders=np.zeros((2,3,6)))
    before=journal.read_bytes();calls=[]
    class Provider:
        @staticmethod
        def from_gvpt2(*args,**kw):return Provider()
        def moments(self,left,right):
            calls.append(right.tolist())
            if right[0,1]:
                raise ValueError('resonant support required',np.array([1,0]),np.array([-1,2]),.2,0.,.01)
            return np.zeros((len(left),3,6))
    monkeypatch.setattr(module,'NativeResonantProperty',Provider)
    monkeypatch.setattr(module,'load_field',lambda p:None)
    monkeypatch.setattr(module,'_modalize_sonic_field',lambda f:None)
    monkeypatch.setattr(module,'result_from_reference',lambda r:None)
    monkeypatch.setattr(module.socket,'gethostname',lambda:'oracle.sns.it')
    monkeypatch.setattr(sys,'argv',['verify','--case',str(case),'--model',str(model),'--archive',str(archive),
        '--output',str(out),'--compute-host','oracle.sns.it','--workers','2','--samples',str(samples)])
    reads=[]
    original_getitem=np.lib.npyio.NpzFile.__getitem__
    def read_array(loaded,key):
        if key=='orders' and str(loaded.zip.filename)==str(journal):reads.append(key)
        return original_getitem(loaded,key)
    monkeypatch.setattr(np.lib.npyio.NpzFile,'__getitem__',read_array)
    for repetition in range(2):
        reads.clear()
        if expected_verified:module.main()
        else:
            with pytest.raises(SystemExit) as error:module.main()
            assert error.value.code==2
        assert journal.read_bytes()==before
        result=json.loads((out/'verification.json').read_text())
        assert result['verified']==expected_verified and result['complete']
        assert result['exhaustive']==(samples==0)
        assert len(reads)==(1 if repetition==0 else 0)
    # A second invocation reuses checked chunks without new contractions.
    assert len(calls)==(1 if samples else 2)
    if not expected_verified:
        requests=json.loads((out/'required_support.json').read_text())
        assert requests['pairs']==[[[1,0],[0,2]]]
