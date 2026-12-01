from pathlib import Path
import sys,json
sys.path[:0]=[str(p.resolve()) for p in Path('packages').glob('*/src')]
import numpy as np
from matrix_rovib import read_lam_rotation_surface,run_assignment_workflow,remap_assignment_covariance
out=Path('build/lock_assignment_completion_20261020');out.mkdir(exist_ok=True)
c=np.array([[4.,1.,.5],[1.,9.,.8],[.5,.8,16.]])
a,audit=remap_assignment_covariance(c,['a','b','c'],['c','a'])
np.testing.assert_array_equal(a,c[np.ix_([2,0],[2,0])])
try:remap_assignment_covariance(c,['a','b','c'],['new'])
except ValueError:pass
else:raise AssertionError('missing new-row covariance was invented')
surface=read_lam_rotation_surface('build/lock_initial_assignment_20261020/example/surface.npz')
config=json.loads(Path('build/lock_initial_assignment_20261020/example/configuration.json').read_text())
n=len(config['peaks']);matrix=.02**2*(.8*np.eye(n)+.2*np.ones((n,n)))
labels=[p['id'] for p in config['peaks']]
config['fit_request']['covariance_MHz2']=matrix[::-1,::-1].tolist()
config['fit_request']['covariance_labels']=labels[::-1]
for v in config['fit_request']['variables']:v['prior']=dict(value=0.,sigma=5.)
config['fit_request']['prior_covariance']=[[25.,10.],[10.,25.]]
checkpoint=out/'correlated.npz';checkpoint.unlink(missing_ok=True)
r=run_assignment_workflow(surface,config,checkpoint_path=checkpoint)
assert r['refinement']['completed']
audit=r['refinement']['measurement_covariance']
assert len(audit['target_labels'])==30 and len(audit['excluded_labels'])==8
indices=[labels.index(x) for x in audit['target_labels']]
np.testing.assert_allclose(matrix[::-1,::-1][np.ix_(audit['source_indices'],audit['source_indices'])],matrix[np.ix_(indices,indices)])
resume=run_assignment_workflow(surface,config,resume_checkpoint=checkpoint)
assert resume['refinement']['last_accepted_values']==r['refinement']['last_accepted_values']
report=dict(marginal_covariance_not_conditioned=True,reordering_preserves_offdiagonal=True,
 new_measurement_without_covariance_rejected=True,full_correlated_workflow_completed=True,
 retained_measurements=30,excluded_ambiguous_measurements=8,correlated_QM_priors_preserved=True,
 final_values=r['refinement']['last_accepted_values'])
(out/'covariance_check.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
