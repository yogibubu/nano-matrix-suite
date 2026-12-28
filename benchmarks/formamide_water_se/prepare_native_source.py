"""Transport a frozen E/G/H/property sample set to native and physical angular jets.

No electronic callback. All numerical operations run on a remote machine.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']).resolve()
RUNTIME=Path(os.environ['MATRIX_RUNTIME'])
for folder in (RUNTIME/'packages').glob('*/src'):sys.path.insert(0,str(folder))
for folder in (ROOT/'runtime_native_curvature').glob('*'):
 if folder.is_dir():sys.path.insert(0,str(folder))
from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_smith.models import GICPrimitive
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative
from matrix_chem.primitive_coordinates import Primitive,grad_primitive,dihedral
BOHR=.529177210903;CM=219474.6313632

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def main():
 if os.uname().nodename not in ['Mac.homenet.telecomitalia.it','oracle.sns.it']:raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';out.mkdir(exist_ok=True);cfg=np.load(ROOT/'chart.npz');ref=cfg['reference_A'];m=cfg['masses_amu'];S=cfg['sonic_displacement_per_q'];n=len(m);nv=S.shape[1];na=4
 definition=read_gic_definition_from_xyzin(ROOT/'smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,m,tolerance=1e-12,max_iterations=120)
 pairs=[(2,1,3,5),(2,1,3,6),(3,2,1,4),(1,2,8,9)]
 theta0=np.array([dihedral(*[i-1 for i in atoms],ref) for atoms in pairs]);orig=read_gaussian_fchk(ROOT/'reference.fchk');rot=cfg['rotation_source_to_canonical'];T=np.kron(np.eye(n),rot.T)
 origin=dict(geometry_A=ref,energy_hartree=np.asarray(orig.total_energy_hartree),gradient_hartree_per_bohr=T@orig.cartesian_gradient_hartree_per_bohr.reshape(-1),hessian_hartree_per_bohr2=T@lower_to_symmetric(orig.cartesian_hessian_lower)@T.T,dipole_au=np.asarray(orig.dipole_moment_au)@rot,dipole_jacobian_au_per_bohr=rot.T@np.asarray(orig.dipole_derivatives_au_per_bohr).reshape(3*n,3).T@T.T)
 plan=json.loads((ROOT/'acquisition_plan.json').read_text());items=[('origin',np.zeros(na),'reference',origin)]+[(p['id'],np.array(p['q']),p['role'],np.load(ROOT/'points'/p['id']/'source_payload.npz')) for p in plan['points']]
 fields={};reports=[]
 for idx,(name,q,role,data) in enumerate(items):
  x=np.array(data['geometry_A']);g=np.array(data['gradient_hartree_per_bohr'])/BOHR;h=np.array(data['hessian_hartree_per_bohr2'])/BOHR**2
  B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows);aug=np.vstack([B,chart.rigid_constraint_rows]);D=np.linalg.solve(aug,np.vstack([S,np.zeros((6,nv))]));bp=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=x)
  if bp.numerical_fallback_primitives:raise ValueError('Native analytic curvature required: '+str(bp.numerical_fallback_primitives))
  rhs=-np.einsum('iab,aj,bk->ijk',bp.to_dense(),D,D,optimize=True);DD=np.linalg.solve(aug,np.vstack([rhs.reshape(nv,nv*nv),np.zeros((6,nv*nv))])).reshape(3*n,nv,nv)
  G=D.T@g;H=D.T@h@D+np.einsum('a,aij->ij',g,DD);theta=[];J=[];Q=[]
  for k,atoms in enumerate(pairs):
   prim=Primitive('dihedral',tuple(i-1 for i in atoms));gradient=grad_primitive(prim,x).reshape(-1)
   gp=GICPrimitive(f'angle{k}',f'angle{k}','dihedral','D',atoms);sparse=analytic_primitive_second_derivative(gp,x)
   second=np.zeros((3*n,3*n))
   for a,b,v in sparse.entries:second[a,b]=v
   raw=dihedral(*[i-1 for i in atoms],x)-theta0[k];theta.append(np.arctan2(np.sin(raw),np.cos(raw)))
   J.append(gradient@D[:,:na]);Q.append(D[:,:na].T@second@D[:,:na]+np.einsum('a,aij->ij',gradient,DD[:,:na,:na]))
  J=np.array(J);Q=np.array(Q);Gt=np.linalg.solve(J.T,G[:na]);Ht=np.linalg.solve(J.T,(H[:na,:na]-np.einsum('k,kij->ij',Gt,Q)))@np.linalg.inv(J)
  values=dict(q=q,validation=role=='held_out',reference=role=='reference',energy_hartree=np.array(data['energy_hartree']),geometry_A=x,gradient_hartree_per_q=G,hessian_hartree_per_q2=(H+H.T)/2,tangent_A_per_q=D,second_A_per_q2=DD,theta=np.array(theta),theta_first=J,theta_second=Q,gradient_hartree_per_theta=Gt,hessian_hartree_per_theta2=(Ht+Ht.T)/2,dipole_au=np.array(data['dipole_au']),dipole_gradient_au_per_q=np.array(data['dipole_jacobian_au_per_bohr'])@D/BOHR)
  for key,value in values.items():fields.setdefault(key,[]).append(value)
  reports.append(dict(id=name,role=role,E_cm=float((values['energy_hartree']-origin['energy_hartree'])*CM),theta_degrees=np.degrees(theta).tolist(),theta_J_condition=float(np.linalg.cond(J)),minimum_frozen_bath_hessian=float(np.linalg.eigvalsh(H[na:,na:]).min()),chart_geometry_error_A=float(np.max(abs(x-chart.geometry_at_displacement_angstrom(S@np.r_[q,np.zeros(nv-na)]))))))
  save(out/'preparation_status.json',dict(stage='native_angular_transport',completed=idx+1,total=len(items),latest=name,updated_utc=datetime.now(timezone.utc).isoformat()));print(name,reports[-1],flush=True)
 arrays={key:np.array(value) for key,value in fields.items()};arrays.update(reference_A=ref,masses_amu=m,sonic_displacement_per_q=S,theta_reference_rad=theta0,theta_atom_indices=np.array(pairs))
 np.savez_compressed(out/'native_source.npz',**arrays)
 audit=dict(protocol_id='dvr-sparse-analytic-fit.v1',new_QM_points=0,source_points=12,reference_reused=True,training_points=10,held_out_points=2,coordinate_owner='ORACLE/SMITH ESALC-I; physical dihedrals used for periodic potential fit with full first/second coordinate chain rule',points=reports,source_sha256={p['id']:hashlib.sha256((ROOT/'points'/p['id']/'source_payload.npz').read_bytes()).hexdigest() for p in plan['points']})
 save(out/'native_source_audit.json',audit);save(out/'preparation_status.json',dict(stage='complete',source_points=len(items),new_QM=0))
if __name__=='__main__':main()
