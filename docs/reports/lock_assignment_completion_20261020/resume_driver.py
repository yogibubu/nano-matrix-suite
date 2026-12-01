from pathlib import Path
import sys,json
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
from matrix_rovib import read_lam_rotation_surface,run_assignment_workflow
import matrix_rovib.lam_global_fit as fits
import matrix_rovib.assignment_exploration as exploration
out=Path('build/lock_assignment_completion_20261020');out.mkdir(exist_ok=True)
checkpoint=out/'workflow.npz';checkpoint.unlink(missing_ok=True)
surface=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
config=json.loads(Path('build/lock_initial_assignment_20261020/example/configuration.json').read_text())
calls=[];original=fits.fit_global_lam_spectra

def counted(*a,**kw):
 calls.append(len(a[1]['variables']));return original(*a,**kw)
fits.fit_global_lam_spectra=counted
first=run_assignment_workflow(surface,config,checkpoint_path=checkpoint,stage_limit=1)
assert first['status']=='checkpointed' and calls==[1]
exploration.exploration_catalog=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('coarse catalogue recomputed'))
second=run_assignment_workflow(surface,config,resume_checkpoint=checkpoint)
assert second['status']=='completed' and calls==[1,2]
assert second['refinement']['resumed_from_stage']==1 and second['refinement']['executed_stages']==1
third=run_assignment_workflow(surface,config,resume_checkpoint=checkpoint)
assert third['status']=='completed' and calls==[1,2]
config['peaks'][0]['frequency_MHz']+=.1
try:run_assignment_workflow(surface,config,resume_checkpoint=checkpoint)
except ValueError:pass
else:raise AssertionError('changed data accepted')
report=dict(accepted_stage_not_repeated=True,coarse_catalogue_not_repeated=True,terminal_replay_has_no_fit=True,changed_data_rejected=True,fit_variable_counts=calls,final_values=second['refinement']['last_accepted_values'])
(out/'checkpoint_check.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
