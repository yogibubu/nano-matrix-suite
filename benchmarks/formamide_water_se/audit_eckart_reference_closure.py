from pathlib import Path
import os,sys,json,numpy as np
r=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(r));import run_normal_parent_active as b
from matrix_dvr.periodic_hermite import periodic_surface_from_dict
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
root=r/'eckart_physical_mean_bath';canonical=np.load(r/'physical_mean_bath/full_minimum_reference_eckart.npz');model=b.PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()));s=periodic_surface_from_dict(json.loads((r/'physical_mean_bath/final_source_minimum_eckart/positive_w0.005_r1e-06_soft1.0.json').read_text()));v=model.evaluate(np.zeros((1,4)),second=True)
print('minimum H diff',abs(s.baseline.reference_hessian-canonical['reference_H']).max());print('Hbb diff',abs(v['hessian'][0]-canonical['reference_H_full'][4:,4:]).max());print('b1 diff',abs(v['response_first'][0]-canonical['reference_response_first']).max());print('b2 diff',abs(v['response_second'][0]-canonical['reference_response_second']).max())
c=b.RetainedBathInternalTreeChart.from_dict(json.loads((r/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));p=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);p['bath_order']=json.loads((root/'coordinates.json').read_text())['bath_order'];j=mean_tree_bath_jets(c.path,np.zeros((1,4)),v['response'],v['response_first'],p,response_second=v['response_second']);print('D diff',abs(j['first'][0,:,:4]-canonical['cartesian_D']).max());print('fullref H invariants',canonical['reference_H'].diagonal());print('Hbb odd even cross',abs(v['hessian'][0,:15,15:]).max())

from odd_bath_fields import build_fields
from matrix_rovib.vibin import modes_from_hessian
source=np.load(r/'analytic_4D/native_source.npz');m=source['masses_amu'];surf=b.DampedPeriodicHermiteSurface.from_dict(json.loads((r/'global_angular_chart/damped_periodic_case9.json').read_text()))
f=build_fields(c,model,surf,m,source['reference_A'],np.zeros((1,4)),embedding='physical_tree',bath_order=p['bath_order'],minimum_surface=s)
H6=np.zeros((6,6));H6[:4,:4]=s.baseline.reference_hessian;H6[4:,4:]=f['H2'][0];L=np.linalg.cholesky(f['G'][0,:6,:6]);ev=np.linalg.eigvalsh(L.T@H6@L);freq=np.sign(ev)*np.sqrt(abs(ev))
parent=np.load(r/'parent_cartesian_field.npz');w,modes=modes_from_hessian(m,parent['F2'][np.tril_indices(27)],parent['coordinates_angstrom']);_,_,axes=np.linalg.svd(parent['coordinates_angstrom']-parent['coordinates_angstrom'].mean(0));normal=axes[-1];proj=np.einsum('sia,a->si',modes.reshape(21,9,3),normal);mask=(proj**2).sum(1)>.5*(modes.reshape(21,-1)**2).sum(1);error=float(abs(freq-w[mask]).max())
report=dict(six_odd_frequencies_cm=freq.tolist(),full_odd_frequencies_cm=w[mask].tolist(),maximum_error_cm=error,new_QM=0)
b.save(root/'reference_closure_audit.json',report);print(json.dumps(report))
if error>1e-6:raise ValueError('Reference is not exact')
