"""Auditing never substitutes an unknown or inconsistent moment with zero."""
import hashlib
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Archive verification runs on Oracle')
@pytest.mark.parametrize('corrupt',[False,True])
def test_lossless_audit_checks_fresh_and_exact_zero_rows(tmp_path,monkeypatch,corrupt):
    import verify_monolithic_moments as audit
    case=tmp_path/'case';case.mkdir();model=tmp_path/'model';model.mkdir()
    np.savez(case/'field.npz',dummy=0)
    np.savez(case/'dipole.npz',D1=np.ones((3,1)),D2=np.zeros((3,1,1)),D3_repeated_model=np.zeros((3,1,1,1)))
    states=np.arange(10,dtype=np.int64)[:,None]
    np.savez(model/'reference.npz',states=states)
    def harmonic_moments(left,right):
        out=np.zeros((len(left),3,6),complex)
        for row,(a,b) in enumerate(zip(left[:,0],right[:,0])):
            if abs(a-b)==1:out[row,0,[0,3]]=np.sqrt(max(a,b)/2)
        return out
    class Provider:
        h_symmetry_basis=();allowed_property_cosets=frozenset((1,))
        @staticmethod
        def from_gvpt2(*args,**kw):return Provider()
        moments=staticmethod(harmonic_moments)
    monkeypatch.setattr(audit,'NativeResonantProperty',Provider)
    monkeypatch.setattr(audit,'load_field',lambda *args:SimpleNamespace())
    monkeypatch.setattr(audit,'result_from_reference',lambda *args:None)
    monkeypatch.setattr(audit,'_modalize_sonic_field',lambda *args:None)
    pairs=np.column_stack(np.triu_indices(10));orders=harmonic_moments(states[pairs[:,0]],states[pairs[:,1]])
    if corrupt:orders[np.flatnonzero(np.all(pairs==[0,9],axis=1))[0],0,0]=1.
    source=tmp_path/'saved.npz';np.savez_compressed(source,pairs=pairs,orders=orders,identity='original-cache')
    digest=hashlib.sha256(source.read_bytes()).hexdigest();output=tmp_path/'audit'
    monkeypatch.setattr(sys,'argv',['audit','--compute-host','oracle.sns.it','--case',str(case),
        '--model',str(model),'--moments',str(source),'--output',str(output),'--rows-per-chunk','17'])
    if corrupt:
        with pytest.raises(ValueError,match='Saved nonzero exceeds exact degree'):audit.main()
    else:
        audit.main();report=json.loads((output/'verification.json').read_text())
        assert report['verified'] and report['exhaustive'] and report['checked_pairs']==55
        assert report['fresh_pairs']>0 and report['implicit_zero_pairs']>0
        assert report['fresh_pairs']+report['implicit_zero_pairs']==55
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Archive conversion runs on Oracle')
def test_conversion_preserves_every_order_and_requires_qualification(tmp_path,monkeypatch):
    import convert_monolithic_moments as conversion
    arrays=tmp_path/'arrays';arrays.mkdir();model=tmp_path/'model';model.mkdir()
    pairs=np.array([[0,0],[0,1],[1,1]])
    orders=np.arange(54).reshape(3,3,6).astype(complex)*(1+1j)
    np.save(arrays/'pairs.npy',pairs);np.save(arrays/'orders.npy',orders)
    source=tmp_path/'original.npz';np.savez_compressed(source,identity='native',pairs=pairs,orders=orders)
    np.savez(model/'reference.npz',identity='reference',states=[[0],[1]])
    original=source.read_bytes();output=tmp_path/'journal'
    monkeypatch.setattr(sys,'argv',['convert','--source',str(source),'--arrays',str(arrays),
        '--model',str(model),'--output',str(output),'--rows-per-part','2','--compute-host','oracle.sns.it'])
    conversion.main();conversion.main()
    actual_pairs=[];actual_orders=[]
    for p in sorted((output/'bare_parts').glob('part_*.npz')):
        with np.load(p) as z:
            assert str(z['identity'])=='reference'
            actual_pairs.append(z['pairs']);actual_orders.append(z['orders'])
    np.testing.assert_array_equal(np.concatenate(actual_pairs),pairs)
    np.testing.assert_array_equal(np.concatenate(actual_orders),orders)
    assert json.loads((output/'conversion.json').read_text())['verified'] is False
    assert source.read_bytes()==original
