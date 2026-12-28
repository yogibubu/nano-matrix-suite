"""Matched native reduced VPT2 counterterms for the shared three-H DVR path.

All electronic field entries remain unchanged. Counterterms are contracted
only for the final observable replacement full VPT2 - reduced VPT2 + DVR.
The selected coordinates are read from the frozen ORACLE/SMITH chart artifact.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,traceback
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_trinity.sonic_rovibrational import rovibrational_constants_from_modal_derivatives
OUT=BASE/os.environ.get('FAM_COUNTERTERM_OUT','matched_counterterms_3D');CM_MHZ=29979.2458;KINETIC=2*505379.0090099937/CM_MHZ

def state(stage,**kw):
 r=dict(stage=stage,host=os.uname().nodename,updated_utc=datetime.now(timezone.utc).isoformat(),**kw);save(OUT/'status.json',r);print(json.dumps(r),flush=True)
def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical work only')
 state('starting')
 cfg=np.load(BASE/'chart_3D.npz');ref=cfg['reference_A'];m0=cfg['masses_amu'];A=cfg['sonic_displacement_per_q'];dim=A.shape[1];definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,m0,tolerance=2e-14,max_iterations=100);modelpath=BASE/'analytic_fit_lowenergy/selected_potential.json';model=json.loads(modelpath.read_text());H=np.array(model['reference_hessian_cm']);reports={};response_path=None
 if os.environ.get('FAM_ACTIVE_RESPONSE_PATH'):
  from matrix_dvr.analytic_bath import AnalyticHarmonicBath
  from matrix_smith.response_path import AdiabaticResponseChart
  data=json.loads(Path(os.environ['FAM_ACTIVE_RESPONSE_PATH']).read_text())
  if not data['qualified']:raise ValueError('Unqualified active/bath response')
  full=np.load(ROOT/'DVR_NH2/chart.npz')['sonic_displacement_per_q']
  response_path=AdiabaticResponseChart(chart,definition,full,data['active_modes'],data['bath_modes'],AnalyticHarmonicBath.from_dict(data['model']))
 if dim!=3 or H.shape!=(dim,dim):raise RuntimeError('Frozen active-space identity mismatch')
 save(OUT/'request.json',dict(physical_path='analytic transverse mean response' if response_path is not None else 'frozen transverse coordinates',response_model_path=os.environ.get('FAM_ACTIVE_RESPONSE_PATH'),counterterm_Hessian='Bare BO; transverse ZPE not inserted in the leading VPT2 subtraction',new_QM_jobs=0))
 # All three selected amplitudes are odd under the planar reflection. Their
 # pure cubic potential tensor is therefore zero for every isotope.
 for label in ('parent','13C','15N','D_syn','D_anti'):
  source=ROOT/'isotope_fields/transformed'/f'{label}.npz';normal=np.load(source);m=normal['masses_amu'];reference=ref-np.average(ref,axis=0,weights=m)
  def metric(q):
   if response_path is None:
    raw=chart.geometry_at_displacement_angstrom(A@q);B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=raw).rows);tangent=np.linalg.solve(np.vstack([B,chart.rigid_constraint_rows]),np.vstack([A,np.zeros((6,dim))]))
   else:
    jet=response_path.cartesian_jet(q);raw=jet['coordinates_angstrom'];tangent=jet['tangents'].reshape(18,dim)
   center=raw-np.average(raw,axis=0,weights=m);u,_,vt=np.linalg.svd((center*m[:,None]).T@reference);R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt;x=center@R;d=tangent.T.reshape(dim,6,3);d-=np.einsum('i,kia->ka',m,d)[:,None,:]/m.sum();d=d@R;angular=sum(mm*((a@b)*np.eye(3)-np.outer(b,a)) for mm,a,b in zip(m,reference,x))
   for k in range(dim):
    omega=np.linalg.solve(angular,-np.einsum('i,ia->a',m,np.cross(reference,d[k])));d[k]+=np.cross(omega,x)
   if np.max(abs(np.einsum('i,kia->ka',m,np.cross(reference[None,:,:],d))))>1e-9:raise RuntimeError('Isotope Eckart tangent identity failed')
   rotations=np.cross(np.eye(3)[:,None,:],x[None,:,:]);vectors=np.concatenate([d,rotations]);return KINETIC*np.linalg.inv(np.einsum('aic,i,bic->ab',vectors,m,vectors))
  G=metric(np.zeros(dim))[:dim,:dim];values,U=np.linalg.eigh(G);half=(U*np.sqrt(values))@U.T;values,V=np.linalg.eigh(half@H@half);w=np.sqrt(values);T=half@V/np.sqrt(w)[None,:];transform=np.eye(dim+3);transform[:dim,:dim]=np.linalg.inv(T)
  def modal_metric(q):return transform@metric(T@q)@transform.T
  g0=modal_metric(np.zeros(dim));tensors=[];variants=[]
  for step in (.02,.01,.005):
   g1=[];g2=[]
   for i in range(dim):
    q=step*np.eye(dim)[i];plus=modal_metric(q);minus=modal_metric(-q);g1.append((plus-minus)/(2*step));g2.append((plus-2*g0+minus)/step**2)
   g1=np.stack(g1,axis=-1);g2=np.stack(g2,axis=-1);tensors.append((g1,g2));result=rovibrational_constants_from_modal_derivatives(w,np.zeros((dim,)*3),g1[:dim,:dim],g0,g1,g2);variants.append(dict(step=step,model_VPT2_MHz=result.delta_b_mhz.tolist()))
  rich=[]
  for i in range(2):
   g1=(4*tensors[i+1][0]-tensors[i][0])/3;g2=(4*tensors[i+1][1]-tensors[i][1])/3;result=rovibrational_constants_from_modal_derivatives(w,np.zeros((dim,)*3),g1[:dim,:dim],g0,g1,g2);rich.append(result.delta_b_mhz)
  alpha=np.load(ROOT/'isotope_fields/transformed'/f'{label}_alpha.npz');full=-.5*alpha['alpha_MHz'].sum(axis=0);row=dict(isotopologue=label,active_modes_parent_one_based=[1,3,4],model_frequencies_cm=w.tolist(),model_VPT2_MHz=rich[-1].tolist(),full_molecular_VPT2_MHz=np.real_if_close(full).tolist(),metric_steps=variants,Richardson_variants_MHz=[r.tolist() for r in rich],Richardson_change_MHz=float(max(abs(rich[1]-rich[0]))),source_field_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),electronic_field_modes_retained=12,electronic_field_mode_exclusions=[],pure_reduced_cubic='Zero by planar reflection parity for three odd amplitudes',scope=('Counterterm for the same analytic transverse mean-response path' if response_path is not None else 'Counterterm for the same frozen nine-mode bath geometry')+'; isotope-specific modalization and Eckart gauge; full molecular cross terms retained in full VPT2',new_QM_jobs=0)
  np.savez_compressed(OUT/f'{label}_tensors.npz',g0=g0,g1=g1,g2=g2,w=w,T=T,masses_amu=m,reference_A=ref,H_parent=H)
  reports[label]=row;save(OUT/'results.json',reports);state('counterterm_complete',**row)
 state('complete',electronic_field_transform_unchanged=True,observable_formula='Delta_hybrid=Delta_full_VPT2-Delta_reduced_3D_VPT2+Delta_3D_DVR',maximum_Richardson_change_MHz=max(r['Richardson_change_MHz'] for r in reports.values()),final_DeltaVib_ready=False)
if __name__=='__main__':
 try:main()
 except Exception as e:state('failed',error=str(e),traceback=traceback.format_exc());raise
