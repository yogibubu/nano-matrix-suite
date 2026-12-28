"""Apply a qualified analytic BO residual to existing isotope DVR surfaces."""
from pathlib import Path
from dataclasses import replace
import os,sys,json,shutil,numpy as np
ROOT=Path(os.environ.get('FAM_CAMPAIGN_ROOT',Path(__file__).resolve().parent));sys.path.insert(0,str(ROOT))
from matrix_dvr.hermite_kernel import HermiteKernelResidual
from matrix_rovib.lam_rotation import read_lam_rotation_surface,write_lam_rotation_surface
from run_joint_geometry_spectrum import save
if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical DVR only')
d=json.loads((ROOT/'analytic_BO_refinement/selected_residual.json').read_text())
if not d['qualified']:raise RuntimeError('Analytic residual did not qualify')
model=HermiteKernelResidual.from_dict(d['selected_model']);out=ROOT/'analytic_BO_refinement/isotopes';audit=[]
for label in ('parent','13C','15N','D_syn','D_anti'):
 src=ROOT/'root_cause_audit/domain_180/2D'/label;target=out/'2D'/label;target.mkdir(parents=True,exist_ok=True)
 for name in ('source_fields.npz','models.json','fit_audit.json'):shutil.copy2(src/name,target/name)
 surface=read_lam_rotation_surface(src/'surface.npz');points=np.stack([v.ravel() for v in np.meshgrid(*surface.coordinates,indexing='ij')],axis=-1);corr=model.evaluate(points).reshape(surface.grid_shape);v=np.array(surface.potential_MHz)+corr*29979.2458;v-=v.min();changed=replace(surface,potential_MHz=v,metadata=dict(surface.metadata,BO_residual='Qualified even analytic Hermite kernel residual, all derivative anchors through degree two preserved',BO_residual_source=str(ROOT/'analytic_BO_refinement/selected_residual.json'),new_QM_jobs=0));write_lam_rotation_surface(target/'surface.npz',changed)
 audit.append(dict(label=label,maximum_correction_cm=float(max(abs(corr).ravel())),minimum_potential_MHz=float(v.min()),same_metric=True))
save(out/'surface_audit.json',dict(rows=audit,new_QM_jobs=0,harmonic_counterterm='Unchanged: exact Hessian anchor and inversion-even potential preserve the full cubic jet of the active BO model. Mixed/bath metric and force fields unchanged.',selection_uses_MW_data=False))
print('SURFACES_READY',len(audit),flush=True)
