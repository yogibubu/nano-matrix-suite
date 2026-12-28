"""Saved stages survive support requests during migration and acquisition."""
import json
from pathlib import Path
import socket
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Qualification workflow runs on Oracle')
@pytest.mark.parametrize('workflow_name,request_expansion',[
    ('qualify_extended_cascade',None),
    ('qualify_batched_support','direct'),('qualify_batched_support','patterns'),
    ('qualify_batched_window_cascade','direct'),('qualify_batched_window_cascade','patterns')])
@pytest.mark.parametrize('failure_stage',['refresh_supported_reference','continue_supported_cascade'])
def test_required_parent_preserves_original_journal_and_completed_resume(tmp_path,monkeypatch,failure_stage,workflow_name,request_expansion):
    import importlib
    workflow=importlib.import_module(workflow_name)
    original_spec=importlib.util.spec_from_file_location
    case=tmp_path/'case';case.mkdir()
    for key in ('field','dipole'):(case/(key+'.npz')).write_bytes(key.encode())
    model=tmp_path/'old';model.mkdir();(model/'reference.npz').write_bytes(b'original')
    archive=tmp_path/'archive';archive.mkdir();(archive/'untouched').write_bytes(b'preserved')
    candidate=tmp_path/'candidate/model';candidate.mkdir(parents=True)
    (candidate.parent/'support_validation.json').write_text('{"verified":true}')
    output=tmp_path/'output';calls=[];failed=[False]
    def fake_main(name):
        arguments=sys.argv[1:];opts=dict(zip(arguments[::2],arguments[1::2]))
        if name=='property_reference_mask':
            calls.append((name,opts.copy()));return
        target=Path(opts['--output']);target.mkdir(parents=True,exist_ok=True)
        calls.append((name,opts.copy()))
        if name==failure_stage and not failed[0]:
            failed[0]=True
            (target/'required_support.json').write_text('{"occupations":[[0],[1]],"pairs":[[[0],[1]]]}')
            raise SystemExit(2)
        if name=='expand_support_request_patterns':
            (target/'required_support.json').write_text(Path(opts['--requests']).read_text())
        elif name=='extend_resonant_support':
            (target/'model').mkdir(exist_ok=True)
            (target/'support_validation.json').write_text('{"verified":true}')
        elif name=='refresh_supported_reference':
            (target/'refresh_validation.json').write_text('{"verified":true}')
        else:(target/'status.json').write_text('{"cascade_probabilities_qualified":true}')
    class Loader:
        def __init__(self,name):self.name=name
        def create_module(self,spec):return None
        def exec_module(self,module):module.main=lambda:fake_main(self.name)
    def specification(name,path):
        helper=Path(path).stem
        if helper in ('extend_resonant_support','refresh_supported_reference','continue_supported_cascade','expand_support_request_patterns','property_reference_mask'):
            return importlib.util.spec_from_loader(name,Loader(helper))
        return original_spec(name,path)
    monkeypatch.setattr(workflow.importlib.util,'spec_from_file_location',specification)
    arguments=['qualification','--compute-host','oracle.sns.it','--case',str(case),'--model',str(model),
        '--cascade',str(archive),'--candidate-model',str(candidate),'--output',str(output)]
    if request_expansion is not None:arguments += ['--request-expansion',request_expansion]
    if workflow_name=='qualify_batched_window_cascade':
        arguments += ['--ceiling-cm','8100','--windows-cm','8000']
        monkeypatch.setattr(workflow,'prepare_all_source_model',lambda candidate,*unused: candidate)
        monkeypatch.setattr(workflow,'compare_windows',lambda *unused: None)
    monkeypatch.setattr(sys,'argv',arguments)
    workflow.main()
    assert json.loads((output/'status.json').read_text())['phase']=='finite-reference-cascade-verified'
    extension=[opts for name,opts in calls if name=='extend_resonant_support']
    assert len(extension)==1 and '--requests' in extension[0]
    if request_expansion=='direct':
        assert not any(name=='expand_support_request_patterns' for name,opts in calls)
        assert Path(extension[0]['--requests']).parent.name in ('moments','cascade')
    elif request_expansion=='patterns':
        assert sum(name=='expand_support_request_patterns' for name,opts in calls)==1
        assert Path(extension[0]['--requests']).parent.name=='request_patterns'
    if failure_stage=='refresh_supported_reference':
        assert all(opts['--old-model']==str(model) for name,opts in calls if name=='refresh_supported_reference')
    assert (archive/'untouched').read_bytes()==b'preserved'
    assert (model/'reference.npz').read_bytes()==b'original'
    count=len(calls)
    workflow.main()
    assert len(calls)==count
