"""A hidden pole in a saved row must stop reuse before propagation."""
import json
from pathlib import Path
import socket
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Guarded cascade runs on Oracle')
def test_saved_order_request_keeps_updated_journal_and_blocks_propagation(tmp_path,monkeypatch):
    import continue_supported_cascade as continuation
    import verify_supported_journal as audit
    case=tmp_path/'case';old=tmp_path/'old';new=tmp_path/'new';moments=tmp_path/'moments';out=tmp_path/'out'
    for p in (case,old,new,moments/'bare_parts'):p.mkdir(parents=True)
    for k in ('field','dipole'):(case/(k+'.npz')).write_bytes(b'not-needed-before-audit')
    np.savez(old/'reference.npz',states=[[0],[1]])
    np.savez(new/'reference.npz',states=[[0],[1],[2]],identity='new',frequencies_cm=[1000.],
        virtual_fermi_shifts=np.empty((0,1),int),virtual_fermi_zero_cm=1e-8)
    np.savez(new/'preparation.npz',initial_population=[0.,1.,0.])
    (moments/'refresh_validation.json').write_text('{"verified":true,"reference_identity":"new"}')
    source=moments/'bare_parts/part_000000000.npz'
    np.savez(source,identity='new',pairs=[[0,1]],orders=np.ones((1,3,6)))
    original=source.read_bytes()
    request=dict(occupations=[[1],[3]],pairs=[[[1],[3]]])
    def fail():
        assert '--samples' not in sys.argv
        directory=Path(sys.argv[sys.argv.index('--output')+1]);directory.mkdir(parents=True)
        (directory/'required_support.json').write_text(json.dumps(request))
        raise SystemExit(2)
    monkeypatch.setattr(audit,'main',fail)
    monkeypatch.setattr(sys,'argv',['continue','--compute-host','oracle.sns.it','--case',str(case),
        '--old-model',str(old),'--model',str(new),'--archive',str(tmp_path/'unused'),
        '--moments',str(moments),'--output',str(out)])
    with pytest.raises(SystemExit) as error:continuation.main()
    assert error.value.code==2
    assert json.loads((out/'required_support.json').read_text())==request
    assert json.loads((out/'status.json').read_text())['phase']=='additional-support-required'
    assert (out/'bare_parts'/source.name).read_bytes()==original==source.read_bytes()
    assert not list(out.glob('source_*.npz'))
