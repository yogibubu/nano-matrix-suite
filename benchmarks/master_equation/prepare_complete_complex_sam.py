"""Prepare a twelve-dimensional conditional SAM field from acquired tensors."""
import os
from pathlib import Path
import sys,json,subprocess,hashlib,pickle
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
root=Path(os.environ['MATRIX_ME_RUN_ROOT']);job=root/'molecular'
for pool in (job/'coordinate_owner/packages',root/'packages'):
 for src in sorted(pool.glob('*/src')):sys.path.insert(0,str(src))
sys.path.insert(0,str(job/'runtime'))
import numpy as np
from scipy.linalg import null_space
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from matrix_gf.local_lam import conditional_metric_jet
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
from dataclasses import replace
source=job/'output/RC_conditioned_local_LAM_SAM';f=dict(np.load(source/'field.npz'));x=f['xyz'];mass=f['masses'];weights=np.repeat(mass,3);D=f['displacements_angstrom'];rigid=eckart_rigid_constraint_rows(x,mass);mr=rigid.T/weights[:,None]
plan=json.loads((job/'output/master_equation/soft_motion_plan.json').read_text());center=np.average(x[6:],axis=0,weights=mass[6:]);motions=[]
for p in plan['profiles']:
 v=np.zeros_like(x)
 if p['name']=='fragment_separation':v[6:]=p['direction']
 elif p['name'].startswith('fragment_COM'):v[6:]=np.cross(p['axis'],center-p['pivot_A'])
 else:v[6:]=np.cross(p['axis'],x[6:]-p['pivot_A'])
 motions.append(v.ravel())
V=np.array(motions).T;V-=mr@np.linalg.solve(rigid@mr,rigid@V)
C=V.T@(weights[:,None]*D);T=null_space(C);assert T.shape==(16,12)
print('SAM exclusion singular values',np.linalg.svd(C,compute_uv=False),'remaining',T.shape,flush=True)
G=f['G'];g1=f['G1'];g2=f['G2'];gram=D.T@(weights[:,None]*D);Q=D@np.linalg.inv(np.linalg.cholesky(gram).T)
np.testing.assert_allclose(Q.T@(weights[:,None]*Q),np.eye(16),atol=1e-10)
def jacobian(z):
 q=T@z;metric=G+np.einsum('abi,i->ab',g1,q)+.5*np.einsum('abij,i,j->ab',g2,q,q)
 cov=.529177210903**2*np.linalg.inv(metric)
 return Q@np.linalg.cholesky(cov).T@T
metrics=[conditional_metric_jet(jacobian,mass,12,step=s) for s in (.015,.0075)]
metric=tuple((4*b-a)/3 for a,b in zip(*metrics));actual=np.linalg.inv(T.T@np.linalg.inv(G)@T);np.testing.assert_allclose(actual,metric[0],atol=1e-11)
F2=T.T@f['hessian']@T;F3=np.einsum('abc,ai,bj,ck->ijk',f['cubic'],T,T,T,optimize=True);F4=np.einsum('abcd,ai,bj,ck,dl->ijkl',f['quartic'],T,T,T,T,optimize=True)
field=SonicVPT2Input(F2,F3,F4,*metric,'semidiagonal_model');freq,modes,cubic,quartic,gone,gtwo=_modalize_sonic_field(field)
print('FREQUENCIES',freq,flush=True)
modal=SAMVPT2Field(freq,cubic,quartic,gone,gtwo,float(metric[3]),'semidiagonal_model','RC:ESALC-I:6-local-LAM:12-SAM')
model=sam_hdc_polynomial_energy(modal);ground=anharmonic_zero_point_energy(field);model=replace(model,zero_point_cm=ground['zero_point_cm']);cutoff,upper=_certified_polynomial_cutoff(model.fundamentals_cm,model.x_matrix_cm,None,40)
print('FUNDAMENTALS',model.fundamentals_cm,'cutoff',cutoff,'upper',upper,'ground',ground,flush=True)
out=job/'output/master_equation/complex_12SAM';out.mkdir(exist_ok=True)
np.savez_compressed(out/'field.npz',hessian=F2,cubic=F3,quartic=F4,G=metric[0],G1=metric[1],G2=metric[2],scalar=metric[3],source_from_target=T,cartesian_displacements_angstrom=D@T,frequencies_cm=freq,xyz=x,masses=mass)
(out/'HDC_model.pickle').write_bytes(pickle.dumps(model));(out/'modal_field.pickle').write_bytes(pickle.dumps(modal))
r=dict(dimension=12,excluded_geometric_motion_count=4,already_excluded_LAM_count=2,source_dimension=16,source_field_sha256=hashlib.sha256((source/'field.npz').read_bytes()).hexdigest(),harmonic_frequencies_cm=freq.tolist(),fundamentals_cm=model.fundamentals_cm.tolist(),maximum_abs_x_cm=float(np.max(abs(model.x_matrix_cm))),ground=ground,certified_quanta=cutoff,certified_upper_cm=upper,metric_first_step_max_difference=float(np.max(abs(metrics[0][1]-metrics[1][1]))),metric_second_step_max_difference=float(np.max(abs(metrics[0][2]-metrics[1][2]))),mass_orthogonality_error=float(np.max(abs(C@T))),new_source_evaluations=0,new_electronic_jobs=0)
(out/'preparation.json').write_text(json.dumps(r,indent=2)+'\n')
