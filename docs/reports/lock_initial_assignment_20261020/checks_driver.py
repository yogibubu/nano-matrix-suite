from pathlib import Path
import sys,json,subprocess,os
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
from matrix_rovib import propose_spectral_assignments as match

def line(name,f,a,b):return dict(id=name,frequency_MHz=f,uncertainty_MHz=10.,family='rot',lower=dict(state_id=a),upper=dict(state_id=b))
checks={}
cat=[line('ab',100.,'a','b'),line('bc',150.,'b','c'),line('ac',250.,'a','c')]
p=[dict(id='p'+str(k),frequency_MHz=f,uncertainty_MHz=.01) for k,f in enumerate([100.,150.,260.])]
r=match(p,cat);assert r['accepted_count']==0 and r['network']['independent_cycles']==1;checks['inconsistent_cycle_rejected']=True
p[-1]['frequency_MHz']=250.
r=match(p,cat);assert r['accepted_count']==3;checks['consistent_cycle_accepted']=True
r=match([dict(id='p',frequency_MHz=100.,uncertainty_MHz=.01)], [line('a',100.,'a','b'),line('b',100.,'c','d')],minimum_family_lines=1)
assert r['rows'][0]['status']=='ambiguous' and len(r['rows'][0]['candidates'])==3;checks['exact_tie_retained']=True
base=match(p,cat)
r=match(p+[dict(id='hidden',frequency_MHz=100.,uncertainty_MHz=.01,role='validation')],cat)
assert r['rows'][:3]==base['rows'] and r['rows'][-1]['status']=='withheld_from_assignment';checks['withheld_rows_do_not_change_matching']=True
r=match([dict(id='p1',frequency_MHz=100.,uncertainty_MHz=.01),dict(id='p2',frequency_MHz=100.1,uncertainty_MHz=.01)],[line('a',100.,'a','b')],maximum_component_rows=1)
assert all(row['status']=='search_budget_exceeded' for row in r['rows']);checks['component_budget_no_forced_assignment']=True
r=match([dict(id='blend',frequency_MHz=100.,uncertainty_MHz=.01,blended=True)],cat)
assert r['rows'][0]['status']=='blend_requires_component_model';checks['blends_not_silently_resolved']=True
r=match(list(reversed(p)),list(reversed(cat)))
assert {x['peak']['id']:x['catalogue_id'] for x in r['rows']}=={x['peak']['id']:x['catalogue_id'] for x in base['rows']};checks['row_and_catalogue_order_invariance']=True
os.environ['PYTHONPATH']=os.pathsep.join(str(p.resolve()) for p in Path('packages').glob('*/src'))
subprocess.run([sys.executable,'examples/lock/initial_assignment/run.py','--out','build/lock_initial_assignment_20261020/example'],env=os.environ,check=True,stdout=subprocess.DEVNULL)
summary=json.loads(Path('build/lock_initial_assignment_20261020/example/summary.json').read_text())
assert summary['refinement_status']=='completed' and summary['accepted_correct_count']==summary['assignment_status_counts']['accepted']==30
assert summary['assignment_status_counts']['ambiguous']==8 and summary['stages'][-1]['rms_MHz']<.0001
checks['native_complete_workflow']=True
# Exercise the public CLI against exactly the saved inputs.
subprocess.run([sys.executable,'-c','from pathlib import Path; from matrix_cli.cli import main; raise SystemExit(main(repo_root=Path.cwd()))','lock','assign','build/lock_initial_assignment_20261020/example/configuration.json','--surface','build/lock_initial_assignment_20261020/example/surface.npz','--out','build/lock_initial_assignment_20261020/cli_result.json'],env=os.environ,check=True)
cli=json.loads(Path('build/lock_initial_assignment_20261020/cli_result.json').read_text())
assert cli['assignments']['accepted_count']==30 and cli['refinement']['completed'];checks['public_CLI']=True
Path('build/lock_initial_assignment_20261020/checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2));print(json.dumps(summary,indent=2))
