"""Native batch checks retain every mismatch and every missing-parent request."""
import json
import numpy as np
import pytest
from benchmarks.mode_blocks.check_property_batch import check_property_batch


def test_batch_values_and_mismatches_are_exhaustive():
    states=np.arange(10).reshape(5,2);pairs=np.array([[0,1],[1,2],[2,3],[3,4]])
    expected=np.zeros((4,3,2),complex);calls=[]
    class Provider:
        def moments(self,a,b):
            calls.append(len(a));result=np.zeros((len(a),3,2),complex)
            result[a[:,0]==2,2,0]=.01
            result[a[:,0]==6,1,1]=1j*.02
            return result
    r=check_property_batch(Provider(),states,pairs,expected,{})
    assert calls==[4] and r['checked']==4
    assert [row['pair'] for row in r['failures']]==[[1,2],[3,4]]
    assert r['maximum_error_au']==.02


def test_batch_recovers_all_support_requests_and_other_bad_rows():
    states=np.arange(12).reshape(6,2);pairs=np.array([[0,1],[1,2],[2,3],[3,4],[4,5]])
    class Provider:
        def moments(self,a,b):
            for state in a:
                if state[0] in (2,6):raise ValueError('resonant support required',state,np.array([1,1]),.2,0.,.01)
            result=np.zeros((len(a),3,2),complex);result[a[:,0]==8,2,1]=.01;return result
    r=check_property_batch(Provider(),states,pairs,np.zeros((5,3,2)),{tuple(s):i for i,s in enumerate(states)})
    assert r['checked']==5 and len(r['failures'])==3
    assert [x['pair'] for x in r['failures']]==[[1,2],[3,4],[4,5]]


def test_unknown_errors_and_wrong_shape_remain_fatal():
    class Provider:
        def moments(self,a,b):raise ValueError('unresolved denominator')
    with pytest.raises(ValueError,match='unresolved denominator'):
        check_property_batch(Provider(),np.array([[0],[1]]),np.array([[0,1]]),np.zeros((1,3,1)),{})


def test_audit_import_rejects_changed_science_and_accepts_only_exact_inputs(tmp_path):
    from reuse_audit_chunks import import_checked_chunks
    from requalify_cascade import sha
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    science=tmp_path/'field.npz';science.write_bytes(b'field')
    script=tmp_path/'verify_supported_journal.py';script.write_bytes(b'old code')
    controls=dict(samples=0,support_wave_limit=.3,absolute_tolerance_au=2e-10,relative_tolerance=2e-10)
    context=dict(controls,files={str(science):sha(science),str(script):sha(script)})
    (old/'inputs.json').write_text(json.dumps(context));part=old/'checked_000000_000000.json'
    part.write_text(json.dumps(dict(checked=512,maximum_error_au=0.,failures=[])))
    updated=dict(controls,files={str(science):sha(science)})
    assert import_checked_chunks(old,new,updated)==1
    assert (new/part.name).read_bytes()==part.read_bytes()
    bad=dict(updated,files={str(science):'different'})
    with pytest.raises(ValueError,match='Science inputs'):import_checked_chunks(old,new,bad)
    science.write_bytes(b'changed')
    with pytest.raises(ValueError,match='input changed'):import_checked_chunks(old,new,updated)


def test_collecting_audit_reaches_late_requests_instead_of_restarting(tmp_path,monkeypatch):
    import verify_supported_journal as module
    import sys
    case=tmp_path/'case';model=tmp_path/'model';archive=tmp_path/'archive';out=tmp_path/'out'
    for p in (case,model,archive/'bare_parts'):p.mkdir(parents=True)
    np.savez(case/'field.npz',placeholder=1)
    np.savez(case/'dipole.npz',D1=np.zeros((1,2)),D2=np.zeros((1,2,2)),D3_repeated_model=np.zeros((1,2,2,2)))
    states=np.column_stack((np.arange(1025),np.zeros(1025,dtype=int)))
    np.savez(model/'reference.npz',states=states,identity='same')
    pairs=np.column_stack((np.zeros(1024,dtype=int),np.arange(1,1025)))
    np.savez(archive/'bare_parts/part_00000000.npz',identity='same',pairs=pairs,orders=np.zeros((1024,3,2)))
    class Provider:
        @staticmethod
        def from_gvpt2(*args,**kw):return Provider()
        def moments(self,left,right):
            for state in right:
                if state[0] in (2,900):raise ValueError('resonant support required',state,np.array([1,0]),.2,0.,.01)
            return np.zeros((len(left),3,2))
    monkeypatch.setattr(module,'NativeResonantProperty',Provider)
    monkeypatch.setattr(module,'load_field',lambda p:None);monkeypatch.setattr(module,'_modalize_sonic_field',lambda f:None)
    monkeypatch.setattr(module,'result_from_reference',lambda r:None);monkeypatch.setattr(module.socket,'gethostname',lambda:'oracle.sns.it')
    monkeypatch.setattr(sys,'argv',['verify','--case',str(case),'--model',str(model),'--archive',str(archive),
        '--output',str(out),'--compute-host','oracle.sns.it','--workers','2','--collect-support-requests'])
    with pytest.raises(SystemExit) as error:module.main()
    assert error.value.code==2
    report=json.loads((out/'verification.json').read_text());assert report['complete'] and not report['verified']
    assert report['checked_pairs']==1024
    request=json.loads((out/'required_support.json').read_text());assert len(request['pairs'])==2
