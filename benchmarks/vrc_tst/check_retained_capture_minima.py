"""Independently search the rigid neighborhoods of retained attractive records.

The automatic contact and fragment membership supply the pose; there is no
manual attachment point. These searches complement Haar global searches, which
can miss narrow basins around precisely retained electronic observations.
"""
import argparse,json,socket
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from matrix_architect.capture_batch import FrozenCaptureInteraction,capture_descriptors
from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
p=argparse.ArgumentParser()
for name in ('model','targets','output'):p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--host',required=True);a=p.parse_args()
if socket.getfqdn().lower()!=a.host.lower():raise RuntimeError('verified remote compute host required')
r=json.loads(a.model.read_text());field=FrozenCaptureInteraction(r);data=np.load(a.targets);held=data['validation_indices'];train=np.setdiff1d(np.arange(len(data['xyz_angstrom'])),held);members=np.array(r['site_fragments'][:r['atom_count']]);moving=np.flatnonzero(members==members[r['angular_frame_atoms'][3]]);prior=ForceCompatibleLowerEnvelope.from_dict(r['shape_reference']);rows=[];bad=[]
for index in train[data['energy_hartree'][train]<0]:
 reference=data['xyz_angstrom'][index];pairs=r['attachment_pairs'];contact=int(np.argmin([np.linalg.norm(reference[i]-reference[j])for i,j in pairs]));i,j=pairs[contact]
 if i in moving:i,j=j,i
 delta=reference[j]-reference[i];radius=np.linalg.norm(delta);normal=delta/radius;seed=np.eye(3)[np.argmin(abs(normal))];u=np.cross(normal,seed);u/=np.linalg.norm(u);v=np.cross(normal,u)
 def geometry(q):
  n=normal+q[0]*u+q[1]*v;n/=np.linalg.norm(n);out=reference.copy();out[moving]=(reference[moving]-reference[j])@Rotation.from_rotvec(q[2:5]).as_matrix().T+reference[i]+(radius+q[5])*n
  return out[None]
 def objective(q):
  xx=geometry(q);radii=np.array([np.linalg.norm(xx[0,i]-xx[0,j])for i,j in pairs])
  if min(radii)<2.-1e-10:return 1.+sum(np.maximum(2.-radii,0.)**2)
  return float(field(xx)[0])
 bounds=[(-.25,.25)]*5+[(max(2.-radius,-.3),.3)]
 def physical_domain(q):
  xx=geometry(q)[0];return np.array([np.linalg.norm(xx[i]-xx[j])-2. for i,j in pairs])
 result=minimize(objective,np.zeros(6),method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=physical_domain)],options=dict(maxiter=160,ftol=1e-13,eps=2e-7))
 xx=geometry(result.x);value=float(field(xx)[0]);lower=float(prior.values(capture_descriptors(xx,r)[0])[0]);row=dict(index=int(index),contact=contact,initial=float(field(reference[None])[0]),minimum=value,shape_reference=lower,success=bool(result.success),iterations=int(result.nit),violation=value<lower);rows.append(row);print(json.dumps(row),flush=True)
 if row['violation']:bad.append(xx[0])
report=dict(schema='matrix.architect.retained_neighborhood_capture_check.v1',potential_id=field.potential_id,implementation_id=field.implementation_id,pass_all=all(v['success']and not v['violation']for v in rows),searches=len(rows),violations=sum(v['violation']for v in rows),minimum=min(v['minimum']for v in rows),rows=rows,excluded_targets_used=False,new_electronic_jobs=0)
a.output.mkdir(exist_ok=True,parents=True);(a.output/'retained_minima.json').write_text(json.dumps(report,indent=2))
if bad:np.savez_compressed(a.output/'retained_shape_violations.npz',xyz_angstrom=np.array(bad))
print('RETAINED SEARCHES',report['pass_all'],report['minimum'],flush=True)
