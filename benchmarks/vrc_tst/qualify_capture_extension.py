"""Independent value/force assessment in the recorded acquisition metrics."""
import argparse,json,socket,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from matrix_architect.capture_batch import FrozenCaptureInteraction,BOHR_ANGSTROM
p=argparse.ArgumentParser()
for name in ('model','targets','jets','original-jets','shape','adversarial','full-support','test-report','output'):p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--retained-minima',type=Path,required=True);p.add_argument('--host',required=True);a=p.parse_args();
if socket.getfqdn().lower()!=a.host.lower():
 raise RuntimeError('verified remote compute host required')

record=json.loads(a.model.read_text());field=FrozenCaptureInteraction(record);data=np.load(a.targets);src=np.load(a.jets);original=np.load(a.original_jets);x=data['xyz_angstrom'];frames=src['physical_frames'];n=len(x);oldn=len(original['observations']);held=data['validation_indices'];train=np.setdiff1d(np.arange(n),held)
# Reconstruct the frozen original measurement axes from their saved descriptor
# Jacobians. Assert agreement of target forces before using the maps. At planar
# geometries reflection-null derivatives have zero targets in both records.
maps=np.stack([u@np.linalg.pinv(v,rcond=1e-10)for u,v in zip(original['derivatives'],src['derivatives'][:oldn])]);descriptor_parity=float(abs(np.einsum('nij,njp->nip',maps,src['derivatives'][:oldn])-original['derivatives']).max());force_parity=float(abs(np.einsum('nij,nj->ni',maps,src['observations'][:oldn,1:])-original['observations'][:,1:]).max())
if descriptor_parity>1e-8 or force_parity>1e-8:raise ValueError('recorded force measurement axes are not recoverable')
def prediction(h):
 values=field(x);g=np.zeros((n,5))
 for i in range(n):
  for j,v0 in enumerate(frames[i]):
   v=v0.reshape(x.shape[1:])*BOHR_ANGSTROM
   try:g[i,j]=(field(x[[i]]+h*v)[0]-field(x[[i]]-h*v)[0])/(2*h)
   except ValueError:
    try:g[i,j]=(-3*values[i]+4*field(x[[i]]+h*v)[0]-field(x[[i]]+2*h*v)[0])/(2*h)
    except ValueError:g[i,j]=(3*values[i]-4*field(x[[i]]-h*v)[0]+field(x[[i]]-2*h*v)[0])/(2*h)
 return np.c_[values,g]
coarse=prediction(1e-5);fine=prediction(5e-6);refinement=float(abs(coarse-fine).max());relative_error=fine-src['observations'];cart_error=np.einsum('nki,nk->ni',frames,relative_error[:,1:]);prediction_recorded=fine.copy();prediction_recorded[:oldn,1:]=np.einsum('nij,nj->ni',maps,fine[:oldn,1:]);target=src['observations'].copy();target[:oldn]=original['observations'];error=prediction_recorded-target
stats=dict(training_energy_max=float(abs(error[train,0]).max()),training_derivative_max=float(abs(error[train,1:]).max()),excluded_energy_max=float(abs(error[held,0]).max()),excluded_derivative_max=float(abs(error[held,1:]).max()),excluded_rigid_cartesian_component_max=float(abs(cart_error[held]).max()))
rot=Rotation.from_rotvec([.3,-.4,.2]).as_matrix();invariance=float(abs(field(x@rot.T+[2.,-1.,.7])-fine[:,0]).max());shape=json.loads(a.shape.read_text());positive=all(np.all(np.array(v['field']['coefficients'])>=0)and v['envelope_power']>=2 for v in record['repulsive_completions'])
positive=positive and all(v['field']['coefficient']>=0 and v['field']['outer_radius']<=record['contact_scan_patches'][0]['outer_radius_angstrom']for v in record.get('protected_contact_walls',[]))
positive=positive and all(v['field']['coefficient']>=0 and (v['radial_support']['power']>=2 if v['radial_support'].get('kind')=='envelope'else 0<v['radial_support']['inner_radius_angstrom']<v['radial_support']['outer_radius_angstrom'])for v in record.get('protected_gap_completions',[]))
adversarial=json.loads(a.adversarial.read_text());full_support=json.loads(a.full_support.read_text())
from xml.etree import ElementTree
root=ElementTree.parse(a.test_report).getroot();suites=list(root.iter('testsuite'));tests_pass=bool(suites)and sum(int(t.get('tests','0'))for t in suites)>0 and all(int(t.get('failures','0'))==0 and int(t.get('errors','0'))==0 for t in suites)
retained_minima=json.loads(a.retained_minima.read_text())
conditions=dict(retained_neighborhood_minima=bool(retained_minima['pass_all'])and retained_minima['potential_id']==field.potential_id and retained_minima['implementation_id']==field.implementation_id,reference_parent_identity=all(patch.get('baseline')!='shell-parent'or patch['reference_parent_id']==field.contact_shell_parent.potential_id for patch in record.get('contact_scan_patches',[])),regression_tests=tests_pass,adversarial_minima=bool(adversarial['pass_all'])and adversarial['potential_id']==field.potential_id and adversarial['implementation_id']==field.implementation_id,full_surface_support=bool(full_support['surface_support_pass'])and full_support['potential_id']==field.potential_id and full_support['implementation_id']==field.implementation_id,observations=all(stats[k]<=1e-4 for k in ('training_energy_max','training_derivative_max','excluded_energy_max','excluded_derivative_max')),independent_cartesian_component_check=stats['excluded_rigid_cartesian_component_max']<=1e-4,force_refinement=refinement<=1e-6,rigid_energy_invariance=invariance<=1e-10,positive_subleading_completion=bool(positive),global_shape_samples=bool(shape['shape_pass']),shape_identity=shape['potential_id']==field.potential_id and shape['implementation_id']==field.implementation_id)
report=dict(schema='matrix.architect.global_inner_capture_qualification.v1',physical_field_qualified=all(conditions.values()),conditions=conditions,potential_id=field.potential_id,implementation_id=field.implementation_id,statistics=stats,recorded_descriptor_parity_max=descriptor_parity,recorded_target_force_parity_max=force_parity,force_refinement_max=refinement,rigid_energy_invariance_max=invariance,excluded_indices=held.tolist(),excluded_rows=[dict(index=int(i),energy_error_cm=float(error[i,0]*219474.6313705),recorded_derivative_error_max=float(abs(error[i,1:]).max()),rigid_cartesian_error_max=float(abs(cart_error[i]).max()))for i in held],scope='declared electronic E/G records; conservative C2 contact reconstruction; positive subleading completion; independent angular and continuous-radius support checks',new_electronic_jobs=0)
report['shape_reference_policy']=record.get('shape_reference',{}).get('schema','constant declared screening prior')
report['stability_scope']='Numerical extrapolation prior and finite-domain minima searches; not an ab initio proof that every stationary point is physical.'
report['evidence_sha256']={name:hashlib.sha256(path.read_bytes()).hexdigest()for name,path in vars(a).items()if isinstance(path,Path)and name!='output'}
a.output.mkdir(exist_ok=True,parents=True);(a.output/'qualification.json').write_text(json.dumps(report,indent=2));np.savez_compressed(a.output/'evaluation.npz',prediction=prediction_recorded,target=target,error=error,relative_error=relative_error,rigid_cartesian_error=cart_error);print(json.dumps(report,indent=2))
