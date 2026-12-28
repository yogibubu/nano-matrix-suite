"""A support request preserves the newest valid model and partial cascade."""
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.parametrize('guard_phase',['moments','cascade'])
def test_resume_retains_latest_archive_across_support_request(tmp_path,monkeypatch,guard_phase):
    import resume_guarded_support as module
    programs=tmp_path/'programs';programs.mkdir()
    source='''from pathlib import Path
import json,sys

def main():
    args=dict(zip(sys.argv[1::2],sys.argv[2::2]));out=Path(args['--output']);out.mkdir(parents=True,exist_ok=True)
    kind=Path(__file__).stem
    log=Path(__file__).parent/'calls.jsonl'
    old=[] if not log.exists() else [json.loads(row) for row in log.read_text().splitlines()]
    first=not any(row['kind']==kind for row in old)
    with log.open('a') as stream:stream.write(json.dumps(dict(kind=kind,args=args))+'\\n')
    phase=(Path(__file__).parent/'guard_phase').read_text()
    if kind=='extend_resonant_support':
        (out/'model').mkdir();(out/'support_validation.json').write_text(json.dumps(dict(verified=True)))
    elif kind=='refresh_supported_reference':
        if phase=='moments' and first:
            (out/'required_support.json').write_text(json.dumps(dict(pairs=[[[1,0],[0,2]]])))
            raise ValueError('guard')
        if not first:
            if phase=='cascade':assert (Path(args['--archive'])/'partial_data').read_text()=='preserve me'
            else:assert Path(args['--archive']).name=='original_cascade'
        (out/'refresh_validation.json').write_text(json.dumps(dict(verified=True)))
    else:
        if phase=='cascade' and first:
            (out/'partial_data').write_text('preserve me')
            (out/'required_support.json').write_text(json.dumps(dict(pairs=[[[1,0],[0,2]]])))
            raise ValueError('guard')
        (out/'status.json').write_text(json.dumps(dict(cascade_probabilities_qualified=True)))
'''
    for name in ('extend_resonant_support','refresh_supported_reference','continue_supported_cascade'):
        (programs/f'{name}.py').write_text(source)
    (programs/'guard_phase').write_text(guard_phase)
    requests=tmp_path/'requests.json';requests.write_text(json.dumps(dict(pairs=[[[1,0],[0,2]]])))
    output=tmp_path/'result'
    monkeypatch.setattr(module,'__file__',str(programs/'controller.py'))
    monkeypatch.setattr(module.socket,'gethostname',lambda:'oracle.sns.it')
    monkeypatch.setattr(sys,'argv',['controller','--case',str(tmp_path/'case'),'--model',str(tmp_path/'original_model'),
        '--cascade',str(tmp_path/'original_cascade'),'--requests',str(requests),'--output',str(output),
        '--compute-host','oracle.sns.it','--maximum-rounds','3'])
    module.main()
    calls=(programs/'calls.jsonl').read_bytes()
    module.main()
    assert (programs/'calls.jsonl').read_bytes()==calls
    status=json.loads((output/'status.json').read_text())
    assert status['phase']=='finite-reference-cascade-verified' and status['support_stability_qualified'] is False
    rows=[json.loads(row) for row in calls.decode().splitlines()]
    assert sum(row['kind']=='extend_resonant_support' for row in rows)==2
    if guard_phase=='cascade':
        assert (output/'round_000/cascade/partial_data').read_text()=='preserve me'
