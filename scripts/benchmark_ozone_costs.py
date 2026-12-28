"""Five warm repetitions of the published-PES ozone reference, Oracle only."""
import argparse,json,time,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh
from full_metric_benchmark_common import require_compute_host
from reference_ozone_full_ci import build_complete_ozone_operator
from benchmark_reduced_ozone import eckart_dipole_surface

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host()
import torch
torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
d=np.load(a.output/'reference_derivatives.npz');times=[];cross=[]
for repeat in range(5):
 start=time.perf_counter();h,_,_,grid,raw=build_complete_ozone_operator(d,a.source,10,26)
 e,u=eigsh(h,k=4,which='SA',tol=1e-10,v0=np.random.default_rng(20261122).normal(size=h.shape[0]));order=np.argsort(e);e=e[order];u=u[:,order]
 wave=h.evaluate_grid(u);dipole=eckart_dipole_surface(raw,d['equilibrium'])
 with torch.no_grad():mu=np.vstack([torch.vmap(dipole)(torch.tensor(chunk)).numpy() for chunk in np.array_split(grid,9)])
 moments=np.einsum('s,sr,sc->rc',wave[:,0],wave,mu)
 residual=float(np.max(np.linalg.norm(h@u-u*e,axis=0)))
 times.append(dict(seconds=time.perf_counter()-start,basis_products=1000,quadrature_points=len(grid),maximum_residual_cm=residual,origins_cm=(e-e[0]).tolist()))
 subprocess.run([sys.executable,'scripts/replay_cross_ozone.py','--source',str(a.source),'--output',str(a.output)],check=True,stdout=subprocess.DEVNULL)
 cross.append(json.loads((a.output/'cross_replay.json').read_text()))
report=dict(host=host,threads=2,repetitions=5,full_ci=times,cross=cross,
 scope='warm imports; no electronic jobs; published PES/DMS already available; complete-CI includes native quadrature and dipole projection; model acquisition and solve timed separately',
 full_ci_median_seconds=float(np.median([x['seconds'] for x in times])),cross_median_seconds=float(np.median([x['seconds'] for x in cross])))
(a.output/'cost_control.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
