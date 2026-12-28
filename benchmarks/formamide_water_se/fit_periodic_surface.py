"""Qualify compact periodic E/G/H surfaces on the frozen Ia source."""
from pathlib import Path
import json,itertools,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for path in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(path))
for path in (ROOT/'runtime_native_curvature').glob('*'):
 if path.is_dir():sys.path.insert(0,str(path))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_hermite import fit_periodic_hermite_surface,derivative_orders
CM=219474.6313632
if os.uname().nodename not in ['Mac.homenet.telecomitalia.it','oracle.sns.it']:raise RuntimeError('Scientific numerical work is remote only')
out=ROOT/'analytic_4D';z=np.load(out/'native_source.npz');q=z['theta'];orders=derivative_orders(4);pairs=[(i,j) for i in range(4) for j in range(i,4)]
E=(z['energy_hartree']-z['energy_hartree'][0])*CM;G=z['gradient_hartree_per_theta']*CM;H=z['hessian_hartree_per_theta2']*CM;Y=np.array([E,*G.T,*[H[:,i,j] for i,j in pairs]])
train=~z['validation']&~z['reference'];held=z['validation'];scale=np.max(abs(q[train]),axis=0);weights=1/np.sqrt(1+(E[train]/1500)**2);candidates=[];models=[]
quartic=[p for p in itertools.product(range(5),repeat=4) if sum(p)==4]
self6=[tuple(6*int(i==j) for i in range(4)) for j in range(4)];self8=[tuple(8*int(i==j) for i in range(4)) for j in range(4)]
sextic=[p for p in itertools.product(range(7),repeat=4) if sum(p)==6]
for family,powers in [('quartic',quartic),('quartic_self6',quartic+self6),('quartic_self6_self8',quartic+self6+self8),('sextic',quartic+sextic),('sextic_self8',quartic+sextic+self8)]:
 for rcond in ([1e-10] if family.startswith('quartic') else [1e-6,1e-8,1e-10]):
  model,audit=fit_periodic_hermite_surface(q[train],Y[:,train],H[0],powers=powers,feature_scales=scale,sample_budget=12,weights=weights,rcond=rcond)
  pred=np.array([model.evaluate(q,o) for o in orders]);err=pred-Y
  row=dict(family=family,**audit,heldout_energy_errors_cm=err[0,held].tolist(),heldout_energy_max_cm=float(np.max(abs(err[0,held]))),heldout_gradient_RMS_cm_per_rad=float(np.sqrt(np.mean(err[1:5,held]**2))),heldout_Hessian_RMS_cm_per_rad2=float(np.sqrt(np.mean(err[5:,held]**2))))
  row['qualified_energy']=row['heldout_energy_max_cm']<=2.
  models.append(model);candidates.append(row);print(json.dumps({k:v for k,v in row.items() if k!='singular_values'}),flush=True)
valid=[i for i,r in enumerate(candidates) if r['qualified_energy']]
selected=min(valid,key=lambda i:(candidates[i]['raw_feature_count'],candidates[i]['heldout_energy_max_cm'])) if valid else min(range(len(candidates)),key=lambda i:candidates[i]['heldout_energy_max_cm'])
report=dict(protocol_id='dvr-sparse-analytic-fit.v1',samples=12,reference_reused=True,training=10,held_out=2,heldout_energy_gate_cm=2.,new_QM=0,angular_atoms_one_based=z['theta_atom_indices'].tolist(),source='analytic_4D/native_source.npz',candidate_selection='Lowest raw complexity satisfying the independent source holdout energy gate; no MW/SE tuning',candidates=candidates,selected_index=selected,selected=candidates[selected],qualified_for_DVR=False,qualification_scope='Electronic energy holdout first; bath response, derivative accuracy, domain and DVR convergence require subsequent qualification')
(out/'periodic_fit_comparison.json').write_text(json.dumps(report,indent=2)+'\n');(out/'periodic_potential.json').write_text(json.dumps(models[selected].to_dict(),indent=2)+'\n')

# Replay the same finite candidate set through the registered KeyMaker owner.
from matrix_dvr.analytic_surface import run_analytic_surface_request
config=[]
for row,model in zip(candidates,models):
 config.append(dict(name=row['family'],powers=model.powers.tolist(),rcond=row['rcond']))
used=~z['reference'];source_ids=np.flatnonzero(used);validation_ids=np.flatnonzero(held[used]).tolist()
request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='periodic_hermite',coordinate_unit='radian',energy_unit='cm^-1',coordinates_radian=q[used].tolist(),observations_E_G_H=Y[:,used].tolist(),reference_hessian_cm_per_rad2=H[0].tolist(),feature_scales_radian=scale.tolist(),geometry_weights=(1/np.sqrt(1+(E[used]/1500)**2)).tolist(),sample_budget=12,validation_indices=validation_ids,max_validation_error_cm=2.,derivative_length_radian=.15,candidates=config,output_directory='keymaker_periodic_surface')
requestpath=out/'keymaker_periodic_request.json';requestpath.write_text(json.dumps(request,indent=2)+'\n')
resultpath=run_analytic_surface_request(requestpath);replay=json.loads(resultpath.read_text());assert replay['selected']['name']==report['selected']['family']
print('KEYMAKER_RESULT',resultpath,flush=True)
