from pathlib import Path
import os,sys,numpy as np,json
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from run_mean_adiabatic_parent import polynomial_grid_gradient
from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation
from matrix_trinity.projected_bath_rotation import dress_projected_fixed_bath_rotation
folder=ROOT/'cartesian_normal_bath/parent_active/P4_q9_k3_w17_sigma0.3';f=np.load(folder/'fields.npz');states=np.load(folder/'states.npz');partition=np.load(ROOT/'cartesian_normal_bath/predictive_hermite/partition.npz')
b=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,4,[9]*3,3,17);q=b['points'];center=np.argmin(np.linalg.norm(q,axis=1));root=np.exp(.5*(f['log_volume']-f['log_volume'][center]));R=states['physical_basis_transform'];u=(root[:,None]*b['values'])@R;p=(root[:,None,None]*b['momenta'])@R
axes=[axis['points'] for axis in b['axes']]+[np.unique(q[:,3])];gradient=polynomial_grid_gradient(f['log_volume'],axes);p-=.5j*gradient[:,:,None]*u[:,None,:];C=states['vectors'];U=u@C;P=p@C;e=states['energies_cm'];coords=np.sin(q);c=np.einsum('gs,sbr->gbr',coords,partition['coupling_c_derivative'])
old=dress_lam_fixed_quadratic_bath_rotation(e,U,P,partition['active_kinetic'],partition['bath_kinetic'],partition['bath_force'],partition['coupling_a'],c)
pa=U.conj().T@P[:,:,0];qa=U.conj().T@(coords*U[:,0,None]);q2=np.einsum('g,gs,gt->st',abs(U[:,0])**2,coords,coords);psi=np.eye(len(e))[:,0]
new=dress_projected_fixed_bath_rotation(np.diag(e),e[0],psi,pa,qa,q2,partition['active_kinetic'],partition['bath_kinetic'],partition['bath_force'],partition['coupling_a'],partition['coupling_c_derivative'],relative_tolerance=1e-12)
result=dict(maximum_paired_tensor_difference_MHz=float(abs(old['paired_tensor_cm']-new['paired_tensor_cm']).max())*29979.2458,maximum_resolvent_relative_residual=float(new['response_relative_residuals'].max()),basis_dimension=len(e),new_QM=0)
if result['maximum_paired_tensor_difference_MHz']>1e-7:raise ValueError(result)
base.save(ROOT/'cartesian_normal_bath/projected_resolvent_audit.json',result);print(json.dumps(result),flush=True)
