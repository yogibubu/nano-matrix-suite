"""Qualify an analytic Hermite residual using only the existing 63 QM points."""
from pathlib import Path
import os,sys,json,itertools,numpy as np
from scipy.optimize import least_squares
ROOT=Path(os.environ.get('FAM_CAMPAIGN_ROOT',Path(__file__).resolve().parent));sys.path.insert(0,str(ROOT))
from fit_exponential_surface import ExponentialPotential,basis
from matrix_dvr.hermite_kernel import fit_hermite_kernel_residual
from run_joint_geometry_spectrum import save
if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote fit only')
OUT=ROOT/'analytic_BO_refinement';base=ROOT/'DVR_NH2';src=np.load(base/'native_modal_source.npz');q=src['q'];CM=219474.6313632
old=json.loads((base/'analytic_fit/selected_model.json').read_text());oldfun=ExponentialPotential(old);orders=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2));factors=np.array([1,.2,.2,.04,.04,.04]);E=src['energy_hartree']*CM;E-=E[np.argmin(np.linalg.norm(q,axis=1))];g=src['gradient_hartree_per_q'][:,[0,2]]*CM;h=src['hessian_hartree_per_q2'][:,[0,2]][:,:,[0,2]]*CM;Y=np.array([E,g[:,0],g[:,1],h[:,0,0],h[:,0,1],h[:,1,1]])
groupmap={}
for i,v in enumerate(q):groupmap.setdefault(min(tuple(np.round(v,8)),tuple(np.round(-v,8))),[]).append(i)
groups=list(groupmap.values());oldpred=np.array([oldfun.ev(q[:,0],q[:,1],*o) for o in orders]);residual=Y-oldpred;weights=1/np.sqrt(1+(E/3000)**2);H=np.array(old['reference_hessian_cm']);scale=np.array(old['scale']);powers=old['powers'];quadratic=np.array([.5*np.einsum('ni,ij,nj->n',q,H,q),(q@H.T)[:,0],(q@H.T)[:,1],np.full(len(q),H[0,0]),np.full(len(q),H[0,1]),np.full(len(q),H[1,1])]);candidates=[]
for lx,ly,ridge in itertools.product((.25,.4,.6,.9),(.6,1.,1.5),(1e-6,1e-4)):
 model,audit=fit_hermite_kernel_residual(q,orders,residual,lengthscales=[lx,ly],ridge=ridge,derivative_weights=factors,groups=groups,inversion_even=True,zero_jet_orders=((0,0),(2,0),(1,1),(0,2)))
 cv=audit['leave_group_out_errors'][0];origin=np.array([model.evaluate(np.zeros((1,2)),o)[0] for o in orders]);score=float(np.sqrt(np.mean(cv[E<2000]**2)));candidate=dict(lengthscales=[lx,ly],ridge=ridge,conditional_low_energy_CV_cm=score,training_RMS_cm=float(np.sqrt(np.mean(audit['training_errors'][0]**2))),origin_correction=origin)
 candidates.append(candidate)
save(OUT/'conditional_candidates.json',candidates);ranked=sorted(candidates,key=lambda v:v['conditional_low_energy_CV_cm'])[:3];qualified=[]
for candidate in ranked:
 cv=np.zeros(len(q));baselinecv=np.zeros(len(q))
 for group in groups:
  keep=np.ones(len(q),bool);keep[group]=False
  def solve(alpha):
   mats=basis(q,powers,scale,alpha);A=np.vstack([(m*f*weights[:,None])[keep] for m,f in zip(mats,factors)]);y=np.concatenate([((t-b)*f*weights)[keep] for t,b,f in zip(Y,quadratic,factors)]);coef=np.linalg.lstsq(A,y,rcond=1e-12)[0];return A@coef-y,coef,mats
  opt=least_squares(lambda a:solve(a)[0],old['exponential_parameters'],bounds=(-5,5),max_nfev=60,ftol=1e-7,xtol=1e-7,gtol=1e-6);_,coef,mats=solve(opt.x);pred=quadratic+np.array([m@coef for m in mats]);m,a=fit_hermite_kernel_residual(q[keep],orders,(Y-pred)[:,keep],lengthscales=candidate['lengthscales'],ridge=candidate['ridge'],derivative_weights=factors,inversion_even=True,zero_jet_orders=((0,0),(2,0),(1,1),(0,2)))
  baselinecv[group]=pred[0,group]-E[group];cv[group]=baselinecv[group]+m.evaluate(q[group])
 candidate.update(full_refit_pair_CV_cm=float(np.sqrt(np.mean(cv**2))),full_refit_low_energy_CV_cm=float(np.sqrt(np.mean(cv[E<2000]**2))),baseline_pair_CV_cm=float(np.sqrt(np.mean(baselinecv**2))),baseline_low_energy_CV_cm=float(np.sqrt(np.mean(baselinecv[E<2000]**2))))
 qualified.append(candidate);print('QUALIFIED',candidate,flush=True)
save(OUT/'qualified_candidates.json',qualified)
best=min(qualified,key=lambda v:v['full_refit_low_energy_CV_cm']);model,a=fit_hermite_kernel_residual(q,orders,residual,lengthscales=best['lengthscales'],ridge=best['ridge'],derivative_weights=factors,inversion_even=True,zero_jet_orders=((0,0),(2,0),(1,1),(0,2)))
# Check the complete potential on an independent numerical mesh, not new QM.
a1,a2=np.meshgrid(np.linspace(-1.8,1.8,151),np.linspace(-3,3,151),indexing='ij');points=np.column_stack([a1.ravel(),a2.ravel()]);correction=model.evaluate(points);values=oldfun.ev(points[:,0],points[:,1])+correction
best.update(minimum_BO_on_extended_mesh_cm=float(values.min()),maximum_absolute_correction_cm=float(max(abs(correction))),new_QM_jobs=0,protocol='dvr-sparse-analytic-fit.v1',source_points=len(q),selection_uses_MW_data=False,selected_model=model.to_dict())
best['qualified']=bool(best['full_refit_low_energy_CV_cm']<best['baseline_low_energy_CV_cm'] and best['minimum_BO_on_extended_mesh_cm']>=-1e-3 and max(abs(np.array(best['origin_correction'])[3:]))<1e-3)
save(OUT/'selected_residual.json',best);print('SELECTION', {k:v for k,v in best.items() if k!='selected_model'},flush=True)
