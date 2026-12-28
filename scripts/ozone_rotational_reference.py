"""Full low-J ozone reference using existing rovibrational/rotor owners."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh
from full_metric_benchmark_common import require_compute_host
from reference_ozone_full_ci import build_complete_ozone_operator
from matrix_trinity.rotational_product import unfactored_rotation_operator
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host()
import torch
torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
data=np.load(a.output/'reference_derivatives.npz');reports=[]
for size,nq in [(10,26),(12,30),(14,34)]:
 output=a.output/f'rotational_J1_{size}_{nq}.npz'
 if output.exists():reports.append(json.loads(str(np.load(output)['report'])));continue
 start=time.perf_counter();h,linear,quadratic,grid,raw_dipole=build_complete_ozone_operator(data,a.source,size,nq)
 ja,jb,jc=angular_momentum_operators(1,'Ir');rotation=(jb,jc,ja)
 hj=unfactored_rotation_operator(h,linear,quadratic,rotation)
 e,u=eigsh(hj,k=12,which='SA',tol=1e-10,v0=np.random.default_rng(7191).normal(size=hj.shape[0]))
 take=np.argsort(e);e=e[take];u=u[:,take]
 saved=np.load(a.output/f'full_ci_{size}_{nq}.npz');e0=saved['energies_cm'];u0=saved['vectors'][:,0]
 abc=[]
 for i in range(4):
  gaps=e[3*i:3*i+3]-e0[i];c1,c2,c3=gaps
  abc.append([(c2+c3-c1)/2,(c1+c3-c2)/2,(c1+c2-c3)/2])
 with torch.no_grad():mu=raw_dipole(torch.tensor(grid)).numpy()
 theta=grid[:,2]/2;body=np.stack((mu[:,0]*np.sin(theta)+mu[:,1]*np.cos(theta),np.zeros(len(grid)),mu[:,0]*np.cos(theta)-mu[:,1]*np.sin(theta)),axis=1)
 phi=body_fixed_direction_cosines(0,1,'Ir')[[1,2,0],0,:]
 lower=h.evaluate_grid(u0[:,None])[:,0];strength=[]
 for i in range(12):
  upper=h.evaluate_grid(u[:,i].reshape(-1,3))
  amplitude=np.einsum('s,sk,sa,ak->',lower,upper,body,phi)
  strength.append(abs(amplitude)**2)
 residual=np.linalg.norm(hj@u-u*e,axis=0)
 report=dict(host=host,basis=size,quadrature=nq,J=1,products=hj.shape[0],constants_ABC_cm=abc,
  J1_origins_from_J0_ground_cm=(e-e0[0]).tolist(),line_strengths_au2=strength,
  line_intensities_km_mol=(IR_TRANSITION_FACTOR*(e-e0[0])*strength).tolist(),residuals_cm=residual.tolist(),seconds=time.perf_counter()-start,
  scope='full J=1 source-PES calculation; ABC extracted from three J=1 sublevels including finite-J effects')
 np.savez(output,energies_cm=e,vectors=u,report=json.dumps(report));reports.append(report)
 (a.output/'rotational_report.json').write_text(json.dumps(reports,indent=2)+'\n');print(report,flush=True)
