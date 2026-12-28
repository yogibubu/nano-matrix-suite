import json,time
from pathlib import Path
import numpy as np
from matrix_sparks.execution import require_compute_host
from matrix_apoc import electronic_state_from_gaussian_fchk
from matrix_sparks.continuum.molecular import AOHartreePotential
from pyscf.gto import moleintor
from pyscf.gto.mole import NGRIDS,PTR_GRIDS
host=require_compute_host()
r=Path('/Users/vincenzobarone/matrix_jobs/sparks_completion_20261106/furan-final')
c=json.loads((r/'continuum-derivatives-atomic-l9-launch.json').read_text())['command']
state=electronic_state_from_gaussian_fchk(c[c.index('--reference-density')+1]);h=AOHartreePotential(state);mol=h.molecule
pts=np.random.default_rng(16).normal(size=(8192,3))*7
name=mol._add_suffix('int1e_grids');opt=moleintor.make_cintopt(mol._atm,mol._bas,mol._env,name);ao_loc=mol.ao_loc_nr()
results=[];ref=None
for bs in [32,128,512,2048,h.batch_size]:
 for cache in [False,True]:
  times=[]
  for rep in range(3):
   start=time.perf_counter();out=[]
   for i in range(0,len(pts),bs):
    p=pts[i:i+bs]
    if cache:
     env=np.append(mol._env,p.ravel());env[NGRIDS]=len(p);env[PTR_GRIDS]=len(mol._env)
     ints=moleintor.getints(name,mol._atm,mol._bas,env,comp=1,hermi=1,cintopt=opt,ao_loc=ao_loc)
    else:ints=mol.intor('int1e_grids',grids=p,hermi=1)
    out.append(np.einsum('pij,ji->p',ints,h.density,optimize=True))
   values=np.concatenate(out);times.append(time.perf_counter()-start)
  if ref is None:ref=values
  err=float(np.max(abs(values-ref)));assert err<1e-10,err
  results.append(dict(batch=bs,cached=cache,seconds=float(np.median(times)),maxerror=err));print(results[-1],flush=True)
Path('coulomb-probe.json').write_text(json.dumps(dict(host=host,nao=mol.nao_nr(),results=results),indent=2)+'\n')
