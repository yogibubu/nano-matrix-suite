"""Probability-design and frozen-native-input checks for the 100-frame sample."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load(name):
    directory = Path(__file__).parents[1]/'examples/indole_explicit_solvent'
    if not directory.exists():
        directory = Path(__file__).parents[1]/'code'
    spec = importlib.util.spec_from_file_location(name, directory/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probability_sample_preserves_population_weights_and_replicas():
    module = load('prepare_gdv_sample100')
    labels = np.repeat(np.arange(6), [1600, 1000, 600, 400, 300, 100])
    replicas = np.arange(4000)%4+1
    rows, strata = module.select_stratified(labels, replicas)
    assert len(rows) == len({row['frame_index'] for row in rows}) == 100
    assert rows == module.select_stratified(labels, replicas)[0]
    assert len(strata) == 24
    assert all(row['sampled_frames'] >= 2 for row in strata)
    assert sum(row['weight'] for row in rows) == pytest.approx(1)
    for cluster in range(6):
        selected_weight = sum(row['weight'] for row in rows if row['cluster'] == f'C{cluster+1:03d}')
        assert selected_weight == pytest.approx(float(np.mean(labels == cluster)))


def test_reduction_uses_design_weights_and_refuses_partial_results():
    module = load('collect_gdv_sample100')
    plan = dict(configurations=[dict(id=str(i), input_sha256='saved', weight=w, stratum=s)
        for i, (w, s) in enumerate([(.4, 'A'), (.4, 'A'), (.1, 'B'), (.1, 'B')])],
        strata=[dict(id='A', population_frames=80, population_weight=.8, sampled_frames=2),
                dict(id='B', population_frames=20, population_weight=.2, sampled_frames=2)])
    results = [dict(id=str(i), status='PASS', input_sha256='saved',
        states={state:dict(shift_ev=v) for state in ['La', 'Lb']}) for i,v in enumerate([1., 3., 10., 10.])]
    assert module.reduce_sample(plan, results)['summary']['La']['mean_shift_ev'] == pytest.approx(3.6)
    assert module.reduce_sample(plan, results)['summary']['La']['finite_population_selection_SE_ev'] == pytest.approx(np.sqrt(.8**2*(1-2/80)*2/2))
    with pytest.raises(ValueError, match='predeclared'):
        module.reduce_sample(plan, results[:-1])
    with pytest.raises(ValueError, match='predeclared'):
        module.reduce_sample(plan, results+[results[0]])


def test_native_input_preserves_h20_and_uses_whole_neutral_water():
    module = load('prepare_gdv_sample100')
    template = ('%NProcShared=4\n%Mem=128GB\n%Chk=original.chk\n'
        '#p PBEPBE/Gen 5D 7F IOp(3/76=0800002000) '
        'TDA=(Singlets,NStates=8,Root=1,Conver=8) '
        'SCF=(Conver=10,MaxCycle=100) Int=UltraFine NoSymm Charge\n\n'
        'Source reference\n\n0 1\n'+'N 0 0 0\n'*16+'\n'
        +'0 0 1 -0.84844\n0 1 1 0.42422\n1 0 1 0.42422\n\nBASIS\n\n')
    text = module.make_input(template, np.zeros((19, 3)), [-.84844, .42422, .42422],
        checkpoint='state.chk', seed='../../seeds/C001.chk')
    assert 'IOp(3/76=0800002000)' in text
    assert 'TDA=(Read,Singlets,NStates=8,Root=1,Conver=8)' in text
    assert '%NProcShared=8' in text and '%Chk=state.chk' in text
    assert 'Guess=Read' in text and 'BASIS' in text
    with pytest.raises(ValueError, match='neutral'):
        module.make_input(template, np.zeros((19, 3)), [-.84844, .42422, .0],
            checkpoint='state.chk', seed='seed.chk')


def test_execution_redistribution_preserves_frame_set_and_rejects_missing_work():
    module = load('run_gdv_sample100')
    plan = dict(hosts={'Oracle':'oracle.sns.it'}, configurations=[
        dict(id='F0001',host='Oracle'), dict(id='F0002',host='Oracle')])
    dispatch = dict(hosts={'Oracle':'oracle.sns.it','NEO':'neo.sns.it'},
        workers={'Oracle':2,'NEO':4},assignments={'F0001':'Oracle','F0002':'NEO'})
    hosts, assigned, workers = module.execution_allocation(plan, dispatch, 'NEO')
    assert hosts['NEO'] == 'neo.sns.it' and workers == 4
    assert set(assigned) == {'F0001','F0002'}
    invalid = dict(dispatch,assignments={'F0002':'NEO'})
    with pytest.raises(ValueError,match='frozen sample'):
        module.execution_allocation(plan, invalid, 'NEO')
    invalid = dict(dispatch,assignments={'F0001':'Oracle','F0002':'unknown'})
    with pytest.raises(ValueError,match='frozen sample'):
        module.execution_allocation(plan, invalid, 'NEO')


def test_mixed_la_lb_assignment_remains_unqualified():
    module = load('run_gdv_sample100')
    scores = np.array([.7001606026730434, .6992672566084007, .03110584602690744])
    with pytest.raises(module.AssignmentReviewRequired) as error:
        module.qualify_state_root('F1452', 'La', scores, 0)
    assert error.value.details['status'] == 'ASSIGNMENT_REVIEW_REQUIRED'
    assert error.value.details['required_overlap'] == .70
    assert error.value.details['required_margin'] == .05
    assert error.value.details['overlaps'] == scores.tolist()


def test_assignment_keeps_both_original_gates():
    module = load('run_gdv_sample100')
    assert module.qualify_state_root('frame', 'La', np.array([.95, .1]), 0) == pytest.approx((.95, .85))
    with pytest.raises(module.AssignmentReviewRequired):
        module.qualify_state_root('frame', 'La', np.array([.69, .1]), 0)


def test_checkpoint_resumption_keeps_the_entire_scientific_input(tmp_path):
    import hashlib,json
    module=load('run_gdv_sample100')
    source=tmp_path/'original.gjf'
    original='%OldChk=../../seeds/VAC.chk\n%Chk=state.chk\n#p TDA=(Read,NStates=8,Conver=8)\n\n0 1\nN 0 0 0\n'
    source.write_text(original)
    (tmp_path/'preserved_partial.chk').write_bytes(b'preserved same-point native checkpoint')
    resume=original.replace('%OldChk=../../seeds/VAC.chk','%OldChk=preserved_partial.chk')
    (tmp_path/'resume.gjf').write_text(resume)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    digest=sha(source)
    manifest=dict(frozen_input_sha256=digest,checkpoint_sha256=sha(tmp_path/'preserved_partial.chk'),
        resumed_input_sha256=sha(tmp_path/'resume.gjf'))
    (tmp_path/'resumption.json').write_text(json.dumps(manifest))
    path,saved=module.qualified_checkpoint_resumption(source,tmp_path,digest)
    assert path==tmp_path/'resume.gjf'and saved==manifest
    # Even a new self-consistent checksum cannot authorize changed tolerances.
    (tmp_path/'resume.gjf').write_text(resume.replace('Conver=8','Conver=6'))
    manifest['resumed_input_sha256']=sha(tmp_path/'resume.gjf')
    (tmp_path/'resumption.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='only the OldChk'):
        module.qualified_checkpoint_resumption(source,tmp_path,digest)


def test_checkpoint_resumption_does_not_accept_a_changed_checkpoint(tmp_path):
    import json
    module=load('run_gdv_sample100')
    source=tmp_path/'original.gjf';source.write_text('%OldChk=seed.chk\n')
    (tmp_path/'preserved_partial.chk').write_bytes(b'changed')
    (tmp_path/'resumption.json').write_text(json.dumps(dict(frozen_input_sha256='frozen',checkpoint_sha256='previous')))
    with pytest.raises(ValueError,match='checkpoint or frozen input'):
        module.qualified_checkpoint_resumption(source,tmp_path,'frozen')


def test_native_rwf_restart_keeps_source_identity_and_resource_limits(tmp_path):
    import hashlib,json
    module=load('run_gdv_sample100')
    source=tmp_path/'original.gjf'
    source.write_text('%OldChk=seed.chk\n%NProcShared=8\n%Mem=128GB\n#p PBEPBE TDA=(Read,NStates=8,Conver=8)\n')
    for name in ['preserved_partial.chk','preserved_partial.rwf','preserved_partial.log']:
        (tmp_path/name).write_bytes(('qualified source '+name).encode())
    (tmp_path/'resume.gjf').write_text(module.native_rwf_restart_input(source.read_text()))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    digest=sha(source)
    saved=dict(kind='native_rwf_restart',frozen_input_sha256=digest,source_launch_input_sha256=digest,
        checkpoint_sha256=sha(tmp_path/'preserved_partial.chk'),rwf_sha256=sha(tmp_path/'preserved_partial.rwf'),
        source_log_sha256=sha(tmp_path/'preserved_partial.log'),resumed_input_sha256=sha(tmp_path/'resume.gjf'))
    (tmp_path/'resumption.json').write_text(json.dumps(saved))
    path,_=module.qualified_checkpoint_resumption(source,tmp_path,digest)
    assert '#p Restart'in path.read_text()and'%Mem=128GB'in path.read_text()
    (tmp_path/'preserved_partial.rwf').write_bytes(b'another calculation')
    with pytest.raises(ValueError,match='frozen source job'):
        module.qualified_checkpoint_resumption(source,tmp_path,digest)
