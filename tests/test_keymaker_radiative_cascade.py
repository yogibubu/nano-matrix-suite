"""Automatic finite cascade, coherent reference rates, restart and host gates."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
from matrix_trinity.cascade_workflow import plan_cascade_request,run_cascade_workflow


def make_case(tmp_path):
    case=tmp_path/'case';model=tmp_path/'model';case.mkdir();model.mkdir()
    w=np.full(2,1000.)
    f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
    np.savez(case/'field.npz',frequencies_cm=w,cubic_cm=f3,semidiagonal_quartic_cm=f4,
             metric_first_cm=f3,metric_second_cm=f4)
    d1=np.array([[.4,.7],[.2,-.5],[.3,.1]])
    d2=np.ones((3,2,2))*.04;d3=np.ones((3,2,2,2))*.01
    np.savez(case/'dipole.npz',D1=d1,D2=d2,D3=d3)
    states=np.array([[0,0],[1,0],[0,1],[2,0],[1,1],[0,2]])
    e=states@w;u=np.array([[1.,1j],[1j,1.]])/np.sqrt(2)
    np.savez(model/'reference.npz',identity='test-fixed',states=states,energies_cm=e,
        frequencies_cm=w,block_count=1,indices_0=np.array([1,2]),h_0=np.eye(2)*1000,c_0=u)
    p=np.array([0.,0.,0.,.4,.6,0.])
    np.savez(model/'preparation.npz',identity='test-fixed',initial_population=p,frequency_edges_cm=np.arange(0,2501,10.))
    req=plan_cascade_request(case,model,tmp_path/'output',coordinate_id='certified-test-frame',workers=1,stage_pairs=3,native_batch_size=1)
    req.update(field_cache_bytes=1024**2,structural_cache_bytes=1024**2)
    return req,states,e,u,(d1,d2,d3)


def test_automatic_protocol_matches_independent_polynomials_and_resumes(tmp_path,monkeypatch):
    monkeypatch.setattr('matrix_trinity.cascade_workflow.platform.node',lambda:'oracle.sns.it')
    req,states,e,u,derivatives=make_case(tmp_path)
    req['maximum_new_pairs']=1
    first=run_cascade_workflow(req)
    assert first['phase']=='budget_checkpoint' and not first['complete']
    out=Path(req['outdir']);part=next((out/'bare_parts').glob('part_*.npz'))
    digest=hashlib.sha256(part.read_bytes()).hexdigest()
    req.pop('maximum_new_pairs')
    req.update(sampling_validation=True,sampling_options={'draws_per_replica':128,'replicas':4})
    result=run_cascade_workflow(req)
    assert result['complete'] and result['verified_sources']>0
    assert json.loads((out/'sampling_validation.json').read_text())['production_substitution'] is False
    assert hashlib.sha256(part.read_bytes()).hexdigest()==digest
    assert all(s['unresolved_first_hit_probability']<.01 and s['unresolved_energy_fraction']<.01 for s in result['summary'])
    from matrix_trinity.reduced_resonant_transitions import PairReducedField,PairReducedProperty
    from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
    tensors=(np.full(2,1000.),np.zeros((2,)*3),np.zeros((2,)*4),np.zeros((2,)*3),np.zeros((2,)*4))
    d1,d2,d3=derivatives
    property=PairReducedProperty(PairReducedField(*tensors,{}),np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    bare=np.empty((len(states),len(states),6),complex)
    for i in range(len(states)):
        for j in range(len(states)):
            bare[i,j]=np.asarray(property.moment(tuple(states[j]),tuple(states[i]))).sum(axis=0)
    C=np.eye(len(states),dtype=complex);C[np.ix_([1,2],[1,2])]=u
    for path in out.glob('source_*.npz'):
        with np.load(path) as z:
            source=int(z['source']);lower=z['lower'];actual=z['rates']
        amplitude=np.array([np.einsum('i,ijc,j->c',C[:,ell].conjugate(),bare,C[:,source]) for ell in lower])
        expected=EINSTEIN_PER_CM3_AU2*(e[source]-e[lower])[None,:]**3*np.sum(abs(amplitude.reshape(-1,2,3))**2,axis=2).T
        np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-13)
    # A fresh owner invocation preserves all completed journal bytes.
    before={p.name:p.read_bytes() for p in (out/'bare_parts').glob('part_*.npz')}
    assert run_cascade_workflow(req)['complete']
    assert before=={p.name:p.read_bytes() for p in (out/'bare_parts').glob('part_*.npz')}


def test_host_changed_inputs_and_unqualified_statistics_are_rejected(tmp_path,monkeypatch):
    req,*_=make_case(tmp_path)
    monkeypatch.setattr('matrix_trinity.cascade_workflow.platform.node',lambda:'laptop')
    req['allowed_compute_hosts'].append('laptop')
    with pytest.raises(RuntimeError,match='Oracle or MAC-STUDIO'):run_cascade_workflow(req)
    assert not Path(req['outdir']).exists()
    monkeypatch.setattr('matrix_trinity.cascade_workflow.platform.node',lambda:'oracle.sns.it')
    req['statistical_policy']='replace_unknown'
    with pytest.raises(ValueError,match='not qualified'):run_cascade_workflow(req)
    req['statistical_policy']='validate_only'
    req['sampling_options']={'replicas':2}
    with pytest.raises(ValueError,match='three independent'):run_cascade_workflow(req)
    req['sampling_options']={'control_distance':3}
    with pytest.raises(ValueError,match='zeroth and first'):run_cascade_workflow(req)
    req['sampling_options']={'control_distance':4,'control_fraction':.5}
    with pytest.raises(ValueError,match='Choose ladder'):run_cascade_workflow(req)
    req.pop('sampling_options')
    with Path(req['files']['field']).open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='Changed acquired'):run_cascade_workflow(req)


def test_protocol_is_registered_in_keymaker_and_owner_importable():
    from matrix_core import load_keymaker_protocol_library
    entry=load_keymaker_protocol_library().resolve_action('prediction_assignment','trinity.radiative_cascade')
    assert (entry.owner_api,entry.action)==('matrix_trinity.cascade_workflow','run_cascade_workflow')
    from matrix_gui.keymaker_cli import build_parser
    assert build_parser().parse_args(['--radiative-cascade','input.json']).radiative_cascade==Path('input.json')


def test_energy_criterion_prevents_premature_probability_only_completion(tmp_path,monkeypatch):
    monkeypatch.setattr('matrix_trinity.cascade_workflow.platform.node',lambda:'oracle.sns.it')
    req,*_=make_case(tmp_path)
    path=Path(req['files']['preparation'])
    np.savez(path,identity='test-fixed',initial_population=np.array([.999,0.,0.,0.,.001,0.]),frequency_edges_cm=np.arange(0,2501,10.))
    req['input_sha256']['preparation']=hashlib.sha256(path.read_bytes()).hexdigest()
    req['maximum_new_pairs']=0
    result=run_cascade_workflow(req)
    assert not result['complete']
    assert all(s['unresolved_first_hit_probability']<.01 for s in result['summary'])
    assert all(s['unresolved_energy_fraction']>.99 for s in result['summary'])


def test_unbound_legacy_and_concurrent_owner_leave_saved_work_untouched(tmp_path,monkeypatch):
    import fcntl
    monkeypatch.setattr('matrix_trinity.cascade_workflow.platform.node',lambda:'oracle.sns.it')
    req,*_=make_case(tmp_path);out=Path(req['outdir']);(out/'bare_parts').mkdir(parents=True)
    path=out/'bare_parts/part_00000000.npz';path.write_bytes(b'legacy work')
    with pytest.raises(ValueError,match='Unbound legacy'):run_cascade_workflow(req)
    assert path.read_bytes()==b'legacy work'
    with (out/'protocol.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):run_cascade_workflow(req)
    assert path.read_bytes()==b'legacy work'


def test_keymaker_dispatches_to_registered_cascade_owner(monkeypatch,capsys):
    from matrix_gui.keymaker_cli import run
    calls=[]
    def owner(request):
        calls.append(request)
        return {'complete':False,'phase':'budget_checkpoint'}
    monkeypatch.setattr('matrix_trinity.cascade_workflow.run_cascade_workflow',owner)
    assert run(['--radiative-cascade','request.json'])==2
    assert calls==[Path('request.json')]
    assert 'budget_checkpoint' in capsys.readouterr().out
