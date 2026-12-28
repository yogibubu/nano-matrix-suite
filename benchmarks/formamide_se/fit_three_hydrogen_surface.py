"""Fit the finite, approved three-H source; all numerical work is remote.

Generic N-dimensional analytic E/G/H basis; frozen ORACLE/SMITH ESALC-I chart.
No electronic callback, interpolation jobs, or isotope-dependent potentials.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,itertools,json,math,os,sys,traceback
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve()
for source in (ROOT/'runtime_snapshot/packages').glob('*/src'):sys.path.insert(0,str(source))
if os.environ.get('FAM_RUNTIME_OVERLAY'):sys.path.insert(0,os.environ['FAM_RUNTIME_OVERLAY'])
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve();BASE=ROOT/'DVR_three_H';OUT=BASE/os.environ.get('FAM_FIT_OUT','analytic_fit')
WEIGHT_SCALE=float(os.environ.get('FAM_FIT_WEIGHT_SCALE_CM','3000'))
WEIGHT_POWER=int(os.environ.get('FAM_FIT_WEIGHT_POWER','2'))
BOHR=.529177210903;CM=219474.6313632

def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');t.replace(p)
def status(stage,**kw):
 r=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),host=os.uname().nodename,**kw);save(OUT/'status.json',r);print(json.dumps(r),flush=True)
def all_powers(dim,degree,parity=0,minimum=0):
 return [p for p in itertools.product(range(degree+1),repeat=dim) if minimum<=sum(p)<=degree and sum(p)%2==parity]
def orders_up_to_two(dim):
 z=(0,)*dim;eye=np.eye(dim,dtype=int)
 return [z]+[tuple(map(int,e)) for e in eye]+[tuple(map(int,eye[i]+eye[j])) for i in range(dim) for j in range(i,dim)]
def design(q,powers,scale,order):
 u=q/scale;columns=[]
 for power in powers:
  factor=1.;remaining=[]
  for p,d,s in zip(power,order,scale):
   if d>p:factor=0.;remaining.append(0)
   else:factor*=math.factorial(p)/math.factorial(p-d)/s**d;remaining.append(p-d)
  columns.append(factor*np.prod(u**remaining,axis=1))
 return np.column_stack(columns)
def basis(q,powers,scale,alpha,*,family="exponential"):
 if family=="rational":
  if q.shape[1]!=1:raise ValueError("Rational wall features currently require one coordinate")
  u=q[:,0]/scale[0];b=float(alpha[0]);den=1-b*u*u
  if np.any(den<=0):raise ValueError("Rational pole inside the acquired domain")
  r=1/den;log1=2*b*u/scale[0]/den
  log2=2*b/scale[0]**2/den+4*b*b*u*u/scale[0]**2/den**2
  P=[design(q,powers,scale,(j,)) for j in range(3)]
  return np.array([r[:,None]*P[0],r[:,None]*(P[1]+log1[:,None]*P[0]),r[:,None]*(P[2]+2*log1[:,None]*P[1]+(log2+log1**2)[:,None]*P[0])])
 dim=q.shape[1];pairs=[(i,j) for i in range(dim) for j in range(i,dim)];A=np.zeros((dim,dim))
 for a,(i,j) in zip(alpha,pairs):A[i,j]=A[j,i]=a if i==j else a/2
 u=q/scale;ex=np.exp(np.einsum('ni,ij,nj->n',u,A,u));qi=2*(u@A)/scale;qij=2*A/scale[:,None]/scale[None,:]
 orders=orders_up_to_two(dim);P=[design(q,powers,scale,o) for o in orders];mats=[ex[:,None]*P[0]]
 mats.extend(ex[:,None]*(P[1+i]+P[0]*qi[:,i,None]) for i in range(dim))
 for k,(i,j) in enumerate(pairs):mats.append(ex[:,None]*(P[1+dim+k]+P[1+i]*qi[:,j,None]+P[1+j]*qi[:,i,None]+P[0]*(qij[i,j]+qi[:,i]*qi[:,j])[:,None]))
 return np.array(mats)
def reference_values(q,H):
 dim=q.shape[1]
 return np.array([.5*np.einsum('ni,ij,nj->n',q,H,q),*[(q@H)[:,i] for i in range(dim)],*[np.full(len(q),H[i,j]) for i in range(dim) for j in range(i,dim)]])
def evaluate(model,q):
 q=np.asarray(q,float);q.shape[1]
 if np.any(abs(q)>np.array(model['sample_extent_q'])+1e-10):raise ValueError('No extrapolation outside the finite sampled extent')
 result=reference_values(q,np.array(model['reference_hessian_cm']))+np.einsum('knc,c->kn',basis(q,model['powers'],np.array(model['scale']),model['exponential_parameters'],family=model.get('feature_family','exponential')),model['coefficients_cm'])
 if model.get('hermite_residual'):
  from matrix_dvr.hermite_kernel import HermiteKernelResidual
  residual=HermiteKernelResidual.from_dict(model['hermite_residual'])
  result+=np.array([residual.evaluate(q,o) for o in orders_up_to_two(dim)])
 return result
def collect():
 cfg=np.load(ROOT/'DVR_NH2/chart.npz');ref=cfg['reference_A'];m=cfg['masses_amu'];S=cfg['sonic_displacement_per_q'];active=np.array([0,2,3]);definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,m,max_iterations=80,tolerance=1e-12)
 old=json.loads((ROOT/'DVR_NH2/request.json').read_text())['points'];new=json.loads((BASE/'preflight.json').read_text())['points'];items=[]
 for p in old:items.append((ROOT/'DVR_NH2/points'/p['id']/'source_payload.npz',[*p['q'],0.],False))
 for p in new:items.append((BASE/'points'/p['id']/'source_payload.npz',p['q'],p['role']=='validation'))
 if len(old)!=63 or len(new)!=32:raise RuntimeError('Finite source budget changed')
 fields={k:[] for k in ['q','energy_hartree','gradient_hartree_per_q','hessian_hartree_per_q2','geometry_A','dipole_au','dipole_gradient_au_per_q','tangent_A_per_q','validation']};provenance={}
 for i,(path,q,validation) in enumerate(items):
  f=np.load(path);x=f['geometry_A'];g=f['gradient_hartree_per_bohr']/BOHR;h=f['hessian_hartree_per_bohr2']/BOHR**2;B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows);aug=np.vstack([B,chart.rigid_constraint_rows]);D=np.linalg.solve(aug,np.vstack([S,np.zeros((6,12))]));bp=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=x)
  if bp.numerical_fallback_primitives:raise RuntimeError('Analytic B prime is required')
  b2=np.einsum('iac,aj,ck->ijk',bp.to_dense(),D,D,optimize=True);second=-np.linalg.solve(aug,np.vstack([b2.reshape(12,144),np.zeros((6,144))])).reshape(18,12,12)
  F=D.T@h@D+np.einsum('a,aij->ij',g,second);G=D.T@g
  values=dict(q=q,energy_hartree=float(f['energy_hartree']),gradient_hartree_per_q=G,hessian_hartree_per_q2=(F+F.T)/2,geometry_A=x,dipole_au=f['dipole_au'],dipole_gradient_au_per_q=f['dipole_jacobian_au_per_bohr']@D/BOHR,tangent_A_per_q=D,validation=validation)
  for k,v in values.items():fields[k].append(v)
  provenance[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
  if i%10==0:status('native_derivative_transport',completed=i,total=len(items))
 fields={k:np.array(v) for k,v in fields.items()};fields.update(active_modes=active,reference_A=ref,masses_amu=m,sonic_displacement_per_q=S)
 oldfields=np.load(ROOT/'DVR_NH2/native_modal_source.npz');error=float(np.max(abs(fields['hessian_hartree_per_q2'][:63]-oldfields['hessian_hartree_per_q2'])))
 if error>1e-9:raise RuntimeError(f'Old source identity failed: {error}')
 np.savez_compressed(BASE/'native_modal_source_3D.npz',**fields);save(OUT/'source_provenance.json',dict(policy_id='dvr-sparse-analytic-fit.v1',old_points=63,new_points=32,new_QM_jobs_for_fit=0,source_sha256=provenance,old_native_hessian_max_difference_hartree=error));return fields

def fit_potential(z,*,family="exponential"):
 if family not in ("exponential","rational"):raise ValueError("Unknown analytic feature family")
 if family=="rational" and z["q"].shape[1]!=1:raise ValueError("Rational wall fit requires one coordinate")
 q=z['q'];active=z['active_modes'];n,dim=q.shape;zero=int(np.argmin(np.linalg.norm(q,axis=1)));E=(z['energy_hartree']-z['energy_hartree'][zero])*CM;g=z['gradient_hartree_per_q'][:,active]*CM;h=z['hessian_hartree_per_q2'][:,active][:,:,active]*CM;H=h[zero];Y=np.array([E,*g.T,*[h[:,i,j] for i in range(dim) for j in range(i,dim)]]);base=reference_values(q,H);scale=np.max(abs(q),axis=0);orders=orders_up_to_two(dim);factors=np.array([.2**sum(o) for o in orders]);weights=1/np.sqrt(1+(E/WEIGHT_SCALE)**WEIGHT_POWER);train=~z['validation'];target=(Y-base)*factors[:,None]*weights[None,:];candidates=[]
 if family=='rational':
  factors=np.array([1.,.1,.01]);weights=np.ones(n);target=(Y-base)*factors[:,None]
 mask=np.asarray(z.get('observation_mask',np.ones_like(Y,dtype=bool)),bool)
 if mask.shape!=Y.shape or not np.all(mask[:1+dim]):raise ValueError('Every source needs energy/gradient observations; Hessians may be explicitly absent')
 if not np.all(mask[:,zero]):raise ValueError('The common reference Hessian must be supplied')
 for degree in tuple(int(v) for v in os.environ.get('FAM_FIT_DEGREES','6,8,10').split(',')):
  powers=all_powers(dim,degree,minimum=4)
  def solve(alpha,keep=train):
   mats=basis(q,powers,scale,alpha,family=family);A=(mats*factors[:,None,None]*weights[None,:,None]*mask[:,:,None])[:,keep,:].reshape(-1,len(powers));y=(target*mask)[:,keep].reshape(-1);coef,_,rank,_=np.linalg.lstsq(A,y,rcond=1e-12);return A@coef-y,coef,mats,int(rank)
  status('fitting_analytic_potential',degree=degree,coefficient_count=len(powers)+dim*(dim+1)//2)
  best=None
  bounds=(-5,.99999) if family=="rational" else (-5,5)
  starts=[np.array([0.]),np.array([.5])] if family=="rational" else [np.zeros(dim*(dim+1)//2),np.array([1. if i==j else 0. for i in range(dim) for j in range(i,dim)])]
  for start in starts:
   opt=least_squares(lambda a:solve(a)[0],start,bounds=bounds,max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-7)
   if best is None or opt.cost<best.cost:best=opt
  _,coef,mats,rank=solve(best.x);prediction=base+np.einsum('knc,c->kn',mats,coef);err=prediction-Y
  # Internal grouped CV uses training geometries only. Holdouts stay excluded.
  groups={}
  for i,v in enumerate(q):
   if train[i]:groups.setdefault(min(tuple(np.round(v,8)),tuple(np.round(-v,8))),[]).append(i)
  folds=[[] for _ in range(5)]
  for k,group in enumerate(groups.values()):folds[k%5].extend(group)
  cv=np.full(n,np.nan)
  for fold in folds:
   keep=train.copy();keep[fold]=False
   opt=least_squares(lambda a:solve(a,keep)[0],best.x,bounds=bounds,max_nfev=40,ftol=1e-7,xtol=1e-7,gtol=1e-6)
   _,c,ms,_=solve(opt.x,keep);cv[fold]=base[0,fold]+ms[0,fold]@c-E[fold]
  low=train&(E<2000);model=dict(schema='matrix.dvr.nd_exponential_polynomial.v1',dimension=dim,degree=degree,powers=powers,scale=scale.tolist(),sample_extent_q=scale.tolist(),reference_hessian_cm=H.tolist(),exponential_parameters=best.x.tolist(),coefficients_cm=coef.tolist(),rank=rank,required_rank=len(powers),training_energy_RMS_cm=float(np.sqrt(np.mean(err[0,train]**2))),training_energy_max_cm=float(max(abs(err[0,train]))),training_gradient_RMS_cm_per_q=float(np.sqrt(np.mean(err[1:1+dim,train]**2))),training_hessian_RMS_cm_per_q2=float(np.sqrt(np.mean(err[1+dim:,train]**2))),internal_group_CV_RMS_cm=float(np.sqrt(np.nanmean(cv[train]**2))),internal_group_CV_low_energy_RMS_cm=float(np.sqrt(np.nanmean(cv[low]**2))),heldout_energy_errors_cm=err[0,~train].tolist(),heldout_energy_max_cm=float(max(abs(err[0,~train]))),heldout_gradient_RMS_cm_per_q=float(np.sqrt(np.mean(err[1:1+dim,~train]**2))),heldout_hessian_RMS_cm_per_q2=float(np.sqrt(np.mean(err[1+dim:,~train]**2))),energy_weight_scale_cm=WEIGHT_SCALE,energy_weight_power=WEIGHT_POWER,policy_id='dvr-sparse-analytic-fit.v1',sample_budget=95,source_points=n,holdout_points=int(sum(~train)),selection_uses_MW_data=False,new_QM_jobs=0,exact_origin_E_G_H_anchor=True)
  model.update(feature_family=family,rational_denominator='1-b*(q/extent)^2; pole outside acquired domain' if family=='rational' else None, sample_budget=int(z.get('sample_budget',n)),observation_counts=mask.sum(axis=1).tolist(),
      hessian_observations_optional=True)
  for label,subset in (('training',train),('heldout',~train)):
   selected=mask[1+dim:,subset]
   model[f'{label}_hessian_RMS_cm_per_q2']=(float(np.sqrt(np.mean(err[1+dim:,subset][selected]**2))) if np.any(selected) else None)
  save(OUT/f'potential_{family}_degree{degree}.json',model);candidates.append(model);status('candidate_fitted',**{k:model[k] for k in ['degree','rank','required_rank','internal_group_CV_RMS_cm','heldout_energy_max_cm']})
 save(OUT/'potential_comparison.json',candidates)
 return qualify_candidates(candidates)

def qualify_candidates(candidates):
 valid=[m for m in candidates if m['rank']==m['required_rank']]
 if not valid:raise RuntimeError('No full-rank analytic potential model')
 # The reserved points are a validation set, not a blind final test. Select
 # the least complex candidate meeting the fixed gate; never prefer a more
 # complex model that is already known to fail the validation set.
 passing=[m for m in valid if m['heldout_energy_max_cm']<=2.]
 best=min(passing,key=lambda m:m['degree']) if passing else min(valid,key=lambda m:m['internal_group_CV_low_energy_RMS_cm'])
 best['selection_policy']='Lowest degree with full rank and maximum validation error <=2 cm-1; reserved validation points are excluded from coefficient fitting.'
 best['heldout_gate_cm']=2.;best['qualified_for_DVR']=best['heldout_energy_max_cm']<=2.
 dim=best['dimension'];extent=(1.,2.,2.) if dim==3 else tuple(best['sample_extent_q'])
 axes=[np.linspace(-a,a,31) for a in extent];nodes=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,dim);v=evaluate(best,nodes)[0];best['minimum_on_sampled_box_cm']=float(v.min());best['minimum_on_sampled_box_q']=nodes[v.argmin()].tolist();best['qualified_for_DVR']=bool(best['qualified_for_DVR'] and v.min()>=-1e-3);best['DVR_box_q']=[[-a,a] for a in extent]
 save(OUT/'selected_potential.json',best);return best

def fit_dipole(z):
 q=z['q'];dim=q.shape[1];active=z['active_modes'];ref=z['reference_A'];e1=ref[1]-ref[0];e1/=np.linalg.norm(e1);normal=np.cross(e1,ref[2]-ref[0]);normal/=np.linalg.norm(normal);frame=np.column_stack([e1,np.cross(normal,e1),normal]);mu=z['dipole_au']@frame;grad=np.einsum('ab,nbj->naj',frame.T,z['dipole_gradient_au_per_q'][:,:,active]);scale=np.max(abs(q),axis=0);orders=[(0,)*dim]+[tuple(e) for e in np.eye(dim,dtype=int)];train=~z['validation'];models=[]
 for component in range(3):
  candidates=[];parity=0 if component<2 else 1
  for degree in (3,5,7):
   terms=all_powers(dim,degree,parity=parity);mats=np.array([design(q,terms,scale,o) for o in orders]);factor=np.array([1]+[.2]*dim);A=(mats*factor[:,None,None])[:,train].reshape(-1,len(terms));y=np.array([mu[:,component],*grad[:,component,:].T]);coef,_,rank,_=np.linalg.lstsq(A,(y*factor[:,None])[:,train].reshape(-1),rcond=1e-12);error=np.einsum('knc,c->kn',mats,coef)-y
   candidates.append(dict(degree=degree,powers=terms,coefficients=coef.tolist(),rank=int(rank),required_rank=len(terms),heldout_max_error_au=float(max(abs(error[0,~train]))),training_RMS_au=float(np.sqrt(np.mean(error[0,train]**2))),heldout_derivative_RMS_au_per_q=float(np.sqrt(np.mean(error[1:,~train]**2)))))
  valid=[m for m in candidates if m['rank']==m['required_rank']];best=min(valid,key=lambda m:m['heldout_max_error_au']);models.append(best)
 save(OUT/'dipole_model.json',dict(schema='matrix.dvr.vector_dipole_polynomial.v1',frame_columns_in_chart=frame.tolist(),scale=scale.tolist(),component_models=models,retained_source_dipole_derivatives=True,new_QM_jobs=0,scope='Frozen nine-mode bath; in-plane components even, normal component odd under simultaneous coordinate inversion'))
 return max(m['heldout_max_error_au'] for m in models)
def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Numerical campaign must run remotely')
 if json.loads((BASE/'status.json').read_text())['stage']!='source_acquisition_complete':raise RuntimeError('Incomplete QM source')
 OUT.mkdir(exist_ok=True);status('starting');z=collect();best=fit_potential(z);dipole_error=fit_dipole(z);status('fit_complete' if best['qualified_for_DVR'] else 'fit_needs_attention',selected_degree=best['degree'],heldout_energy_max_cm=best['heldout_energy_max_cm'],dipole_heldout_max_error_au=dipole_error,qualified_for_DVR=best['qualified_for_DVR'],DVR_completed=False)
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
