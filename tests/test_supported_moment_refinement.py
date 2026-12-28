"""A migrated archive must be re-ranked before its selected controls qualify."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


def test_refinement_admits_partner_exposed_by_updated_orders(tmp_path,monkeypatch):
    import qualify_supported_moments as module
    programs=tmp_path/'programs';programs.mkdir()
    # Use real stage dispatch, checkpoint writes and the resource-bounded loop.
    # These stages exercise orchestration only; no electronic backend is used.
    source='''from pathlib import Path
import json,sys

def main():
    args=dict(zip(sys.argv[1::2],sys.argv[2::2]))
    out=Path(args['--output']);out.mkdir(parents=True,exist_ok=True)
    kind=Path(__file__).stem
    log=Path(__file__).parent/'calls.jsonl'
    with log.open('a') as stream:stream.write(json.dumps(dict(kind=kind,args=args))+'\\n')
    if kind=='refresh_supported_reference':
        (out/'refresh_validation.json').write_text(json.dumps(dict(verified=True)))
    elif kind=='extend_resonant_support':
        (out/'model').mkdir();(out/'support_validation.json').write_text(json.dumps(dict(verified=True)))
    else:
        updated=Path(args['--archive']).name=='moments'
        first='round_000' in str(out)
        passed=not (updated and first)
        row=dict(passed=passed,catalog_indices=[0,None],occupations=[[0,1],[2,0]])
        (out/'audit.json').write_text(json.dumps(dict(complete=True,records=[row])))
'''
    for name in ('refresh_supported_reference','extend_resonant_support','audit'):
        (programs/f'{name}.py').write_text(source)
    seed=tmp_path/'seed.json';seed.write_text(json.dumps(dict(complete=True,records=[dict(passed=True)])))
    monkeypatch.setattr(module,'__file__',str(programs/'controller.py'))
    monkeypatch.setattr(module.socket,'gethostname',lambda:'oracle.sns.it')
    output=tmp_path/'result'
    arguments=[]
    for name in ('case','base-model','archive','seed-model'):
        arguments.extend(['--'+name,str(tmp_path/name)])
    monkeypatch.setattr(sys,'argv',['controller',*arguments,'--seed-audit',str(seed),'--output',str(output),
        '--compute-host','oracle.sns.it','--audit-program',str(programs/'audit.py'),'--maximum-rounds','3'])
    module.main()
    calls=[json.loads(row) for row in (programs/'calls.jsonl').read_text().splitlines()]
    assert [row['kind'] for row in calls]==['refresh_supported_reference','audit',
        'extend_resonant_support','audit','refresh_supported_reference','audit']
    request=json.loads((output/'round_000/required_support.json').read_text())
    assert request['pairs']==[[[0,1],[2,0]]]
    result=json.loads((output/'status.json').read_text())
    assert result['round']==1 and result['phase']=='selected-controls-and-moment-update-qualified'
    assert result['cascade_probabilities_qualified'] is False
