from pathlib import Path
import sys,json
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
from dataclasses import replace
import numpy as np
from matrix_rovib import read_lam_rotation_surface,build_assignment_exploration,exploration_catalog,run_assignment_workflow,ElectronSpin,SpinHyperfineModel
out=Path('build/lock_assignment_completion_20261020');out.mkdir(exist_ok=True)
surface=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
model=SpinHyperfineModel(electron=ElectronSpin(two_S=1,isotropic_spin_rotation_MHz=20.))
truth=replace(surface,R_MHz=surface.R_MHz+np.diag([.1,0,0]))
true_model=replace(model,electron=replace(model.electron,isotropic_spin_rotation_MHz=20.2))
ref,cat=exploration_catalog(build_assignment_exploration(truth,rotational_order=4),j_values=[0,1,2],lam_states=1,spin_model=true_model,two_f_values=[1,3,5],prediction_uncertainty_MHz=1.)
print('native spin reference lines',len(cat),flush=True)
peaks=[dict(id=f's{i}',frequency_MHz=r['frequency_MHz'],uncertainty_MHz=.01) for i,r in enumerate(cat) if r['relative_intensity']>.03]
config=dict(schema='matrix.lock.assignment_workflow.v1',exploration=dict(j_values=[0,1,2],two_f_values=[1,3,5],lam_states=1,rotational_order=2,prediction_uncertainty_MHz=1.),peaks=peaks,
 fit_request=dict(schema='matrix.lock.lam_spectral_fit.v1',spin_model=model.to_dict(),variables=[dict(name='A',path='R.offset.0.0',initial=0.,scale=.2),dict(name='gamma',path='electron.isotropic_spin_rotation_MHz',initial=20.,scale=1.)],options=dict(convergence=dict(mode='statistical'))),
 stages=[dict(name='rotation',active_paths=['R.offset.0.0'],lam_states=1,max_nfev=15),dict(name='spin',active_paths=['R.offset.0.0','electron.isotropic_spin_rotation_MHz'],lam_states=2,max_nfev=15)],search=dict(minimum_family_lines=2))
checkpoint=out/'spin.npz';checkpoint.unlink(missing_ok=True)
r=run_assignment_workflow(surface,config,checkpoint_path=checkpoint,stage_limit=1)
print('first',r['status'],r['assignments']['accepted_count'],flush=True)
r=run_assignment_workflow(surface,config,resume_checkpoint=checkpoint)
print('final',r['status'],r['refinement']['last_accepted_values'],flush=True)
for s in r['refinement']['stages']:print(s['name'],s['status'],s.get('message'),s.get('fit',{}).get('rms_residual_MHz'),flush=True)
(out/'spin_config.json').write_text(json.dumps(config,indent=2)+'\n');(out/'spin_result.json').write_text(json.dumps(r,indent=2)+'\n')
assert r['refinement']['completed']
assert abs(r['refinement']['last_accepted_values']['R.offset.0.0']-.1)<1e-4
assert abs(r['refinement']['last_accepted_values']['electron.isotropic_spin_rotation_MHz']-20.2)<1e-4
