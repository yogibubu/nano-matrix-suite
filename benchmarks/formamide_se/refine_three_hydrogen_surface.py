"""Analytic N-D Hermite residual from the same finite source; no new QM.

Select kernel settings using conditional grouped CV on training geometries.
Report the five independent off-plane validation points separately. Preserve
exactly the baseline value, gradient and Hessian at the planar reference.
"""
from pathlib import Path
from datetime import datetime,timezone
import itertools,json,os,sys,traceback
import numpy as np
from fit_three_hydrogen_surface import BASE,OUT,CM,save,evaluate,orders_up_to_two
from hermite_kernel import fit_hermite_kernel_residual,HermiteKernelResidual

def status(stage,**kw):
 r=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**kw);save(OUT/'residual_status.json',r);print(json.dumps(r),flush=True)
def energy(model,q):
 if model.get('schema')=='matrix.dvr.plane_anchored_potential.v1':
  from fit_three_hydrogen_plane_anchored import PlaneAnchoredPotential
  return PlaneAnchoredPotential(model).evaluate(q)
 from fit_three_hydrogen_surface import design
 q=np.asarray(q);scale=np.array(model['scale']);dim=q.shape[1];A=np.zeros((dim,dim));pairs=[(i,j) for i in range(dim) for j in range(i,dim)]
 for a,(i,j) in zip(model['exponential_parameters'],pairs):A[i,j]=A[j,i]=a if i==j else a/2
 u=q/scale;v=.5*np.einsum('ni,ij,nj->n',q,np.array(model['reference_hessian_cm']),q)+np.exp(np.einsum('ni,ij,nj->n',u,A,u))*(design(q,model['powers'],scale,(0,)*dim)@model['coefficients_cm'])
 if model.get('hermite_residual'):v+=HermiteKernelResidual.from_dict(model['hermite_residual']).evaluate(q)
 return v

def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical campaign only')
 model=json.loads((OUT/'selected_potential.json').read_text());z=np.load(BASE/'native_modal_source_3D.npz');q=z['q'];active=z['active_modes'];train=~z['validation'];dim=q.shape[1];zero=np.argmin(np.linalg.norm(q,axis=1));E=(z['energy_hartree']-z['energy_hartree'][zero])*CM;g=z['gradient_hartree_per_q'][:,active]*CM;h=z['hessian_hartree_per_q2'][:,active][:,:,active]*CM;Y=np.array([E,*g.T,*[h[:,i,j] for i in range(dim) for j in range(i,dim)]]);orders=orders_up_to_two(dim);residual=Y-evaluate(model,q);weights=np.array([.2**sum(o) for o in orders]);anchors=[o for o in orders if sum(o) in (0,2)];groupmap={}
 for i,v in enumerate(q[train]):groupmap.setdefault(min(tuple(np.round(v,8)),tuple(np.round(-v,8))),[]).append(i)
 candidates=[];best=None;bestmodel=None
 length_options=json.loads(os.environ.get('FAM_HERMITE_LENGTH_OPTIONS','[[0.3,0.5,0.8],[0.7,1.2,2.0],[0.6,1.0,1.6]]'));ridge_options=json.loads(os.environ.get('FAM_HERMITE_RIDGE_OPTIONS','[1e-5,1e-3]'))
 if len(length_options)!=dim or any(not values or any(not np.isfinite(v) or v<=0 for v in values) for values in [*length_options,ridge_options]):raise ValueError('Finite positive kernel length and ridge candidates required')
 search_count=int(np.prod([len(values) for values in [*length_options,ridge_options]]));save(OUT/'residual_search_request.json',dict(length_options=length_options,ridge_options=ridge_options,candidate_count=search_count,source_points=95,new_QM_jobs=0))
 for lx,ly,lz,ridge in itertools.product(*length_options,ridge_options):
  kernel,audit=fit_hermite_kernel_residual(q[train],orders,residual[:,train],lengthscales=[lx,ly,lz],ridge=ridge,derivative_weights=weights,groups=list(groupmap.values()),inversion_even=True,zero_jet_orders=anchors)
  cv=audit['leave_group_out_errors'][0]
  if not np.all(np.isfinite(cv)):raise RuntimeError('Nonfinite grouped validation errors')
  low=E[train]<2000;score=float(np.sqrt(np.mean(cv[low]**2)))
  row=dict(lengthscales=[lx,ly,lz],ridge=ridge,conditional_group_CV_low_energy_RMS_cm=score,conditional_group_CV_all_RMS_cm=float(np.sqrt(np.mean(cv**2))),training_energy_RMS_cm=float(np.sqrt(np.mean(audit['training_errors'][0]**2))))
  candidates.append(row)
  if best is None or score<best['conditional_group_CV_low_energy_RMS_cm']:best=row;bestmodel=kernel
  if len(candidates)%6==0:status('kernel_selection',completed=len(candidates),total=search_count,best=best)
 save(OUT/'residual_candidates.json',candidates)
 errors=np.array([bestmodel.evaluate(q[~train],o) for o in orders])-residual[:,~train];best.update(heldout_energy_errors_cm=errors[0].tolist(),heldout_energy_max_cm=float(max(abs(errors[0]))),heldout_gradient_RMS_cm_per_q=float(np.sqrt(np.mean(errors[1:1+dim]**2))),heldout_hessian_RMS_cm_per_q2=float(np.sqrt(np.mean(errors[1+dim:]**2))),CV_scope='Conditional kernel CV: physical baseline fixed from training data; five heldout points excluded from both fits',source_points=95,fit_points=90,heldout_points=5,new_QM_jobs=0)
 model['hermite_residual']=bestmodel.to_dict();model['residual_audit']=best;axes=[np.linspace(-a,a,25) for a in (1.,2.,2.)];mesh=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,dim);v=energy(model,mesh);origin=np.array([bestmodel.evaluate(np.zeros((1,dim)),o)[0] for o in orders]);model.update(heldout_energy_max_cm=best['heldout_energy_max_cm'],minimum_on_sampled_box_cm=float(v.min()),minimum_on_sampled_box_q=mesh[v.argmin()].tolist(),reference_jet_residual_max=float(max(abs(origin))),qualified_for_DVR=bool(best['heldout_energy_max_cm']<=model['heldout_gate_cm'] and v.min()>=-1e-3 and max(abs(origin))<1e-4),fit_data_policy='All 95 geometries retained in source archive. Model trained on 90; five untouched validation points retained, not refitted.',kernel_source_sha256=__import__('hashlib').sha256(Path(sys.modules['hermite_kernel'].__file__).read_bytes()).hexdigest())
 save(OUT/'selected_refined_potential.json',model);status('refinement_complete',qualified_for_DVR=model['qualified_for_DVR'],heldout_energy_max_cm=model['heldout_energy_max_cm'],minimum_potential_cm=float(v.min()))
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
