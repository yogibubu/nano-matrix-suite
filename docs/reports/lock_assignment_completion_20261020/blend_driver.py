from pathlib import Path
import sys,json
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
import numpy as np
from dataclasses import replace
from matrix_rovib import read_lam_rotation_surface,build_assignment_exploration,exploration_catalog,group_assignment_blends,run_assignment_workflow,ElectronSpin,SpinHyperfineModel
from matrix_rovib.assignment_search import assignments_to_observations
from matrix_rovib.assignment_spin import _SpinContext,_parse
out=Path('build/lock_assignment_completion_20261020')
surface=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
model=SpinHyperfineModel(electron=ElectronSpin(two_S=1,isotropic_spin_rotation_MHz=20.,anisotropic_spin_rotation_tensor_MHz=(.3,-.1,-.2,.02,0.,0.)))
truth=replace(surface,R_MHz=surface.R_MHz+np.diag([.01,0.,0.]))
true_model=replace(model,electron=replace(model.electron,isotropic_spin_rotation_MHz=20.02))
_,cat=exploration_catalog(build_assignment_exploration(truth,rotational_order=4),j_values=[0,1,2],two_f_values=[1,3,5],spin_model=true_model,lam_states=1,prediction_uncertainty_MHz=.1,temperature_K=5.)
blends=group_assignment_blends(cat,resolution_MHz=.5)
peaks=[dict(id=f'b{i}',frequency_MHz=r['frequency_MHz'],uncertainty_MHz=.001,blended='components' in r) for i,r in enumerate(blends) if r['relative_intensity']>.03]
request=dict(schema='matrix.lock.lam_spectral_fit.v1',spin_model=model.to_dict(),variables=[dict(name='A',path='R.offset.0.0',initial=0.,scale=.1),dict(name='gamma',path='electron.isotropic_spin_rotation_MHz',initial=20.,scale=.1)])
config=dict(schema='matrix.lock.assignment_workflow.v1',exploration=dict(j_values=[0,1,2],two_f_values=[1,3,5],lam_states=1,rotational_order=4,prediction_uncertainty_MHz=.1,temperature_K=5.),peaks=peaks,fit_request=request,blends=dict(resolution_MHz=.5),search=dict(minimum_family_lines=1),stages=[dict(name='spin-blends',active_paths=['R.offset.0.0','electron.isotropic_spin_rotation_MHz'],lam_states=1,max_nfev=15)])
n=len(peaks);config['fit_request']['covariance_MHz2']=(.001**2*(.8*np.eye(n)+.2*np.ones((n,n)))).tolist()
config['fit_request']['covariance_labels']=[p['id'] for p in peaks]
r=run_assignment_workflow(surface,config,checkpoint_path=out/'spin_blends.npz')
print('spin native blends',len(peaks),r['assignments']['accepted_count'],r['status'],flush=True)
print(r['refinement']['last_accepted_values'],flush=True)
assert r['refinement']['completed']
assert any('components' in row for row in r['refinement']['observations'])
assert abs(r['refinement']['last_accepted_values']['electron.isotropic_spin_rotation_MHz']-20.02)<1e-4
# Analytic native centroid derivatives include changing E1 weights and thermal factors.
initial=run_assignment_workflow(surface,{**config,'stages':[]})
obs=assignments_to_observations(initial['assignments'])
vars=_parse(surface,model,request);x=np.array([v['initial'] for v in vars])
context=_SpinContext(surface,model,vars,x,fs=[1,3,5],lam_states=1,options=dict(temperature_K=5.))
analytic=context.evaluate(x,obs)['jacobian'];numeric=[]
for k in range(len(x)):
 step=np.zeros(len(x));step[k]=1e-4
 numeric.append((context.evaluate(x+step,obs)['values']-context.evaluate(x-step,obs)['values'])/(2e-4))
error=float(np.max(abs(analytic-np.column_stack(numeric))))
print('centroid derivative maximum error',error,flush=True)
assert error<2e-5
# The spin-free adapter also accepts grouped native centroids.
_,lc=exploration_catalog(build_assignment_exploration(surface,rotational_order=4),j_values=[0,1,2],lam_states=1,prediction_uncertainty_MHz=.1)
lg=group_assignment_blends(lc,resolution_MHz=.5)
lp=[dict(id=f'l{i}',frequency_MHz=a['frequency_MHz'],uncertainty_MHz=.01,blended='components' in a) for i,a in enumerate(lg) if a['relative_intensity']>.03]
lconfig=dict(schema='matrix.lock.assignment_workflow.v1',exploration=dict(j_values=[0,1,2],lam_states=1,rotational_order=4,prediction_uncertainty_MHz=.1),peaks=lp,blends=dict(resolution_MHz=.5),search=dict(minimum_family_lines=1),fit_request=dict(schema='matrix.lock.lam_spectral_fit.v1',variables=[dict(name='A',path='R.offset.0.0',initial=.01,scale=.1)]),stages=[dict(name='lam-blends',active_paths=['R.offset.0.0'],max_nfev=15,lam_states=1)])
lr=run_assignment_workflow(surface,lconfig);assert lr['refinement']['completed']
report=dict(spin_blend_workflow_completed=True,accepted_measurements=r['assignments']['accepted_count'],accepted_blend_count=sum('components' in row for row in r['refinement']['observations']),centroid_derivative_maximum_error=error,spinfree_blend_workflow_completed=True,final_values=r['refinement']['last_accepted_values'],rms_MHz=r['refinement']['stages'][-1]['fit']['rms_residual_MHz'],correlated_measurement_covariance=True)
(out/'blend_check.json').write_text(json.dumps(report,indent=2)+'\n');(out/'blend_config.json').write_text(json.dumps(config,indent=2)+'\n');(out/'blend_result.json').write_text(json.dumps(r,indent=2)+'\n');print(report)
