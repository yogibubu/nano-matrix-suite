import json,time
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from matrix_sparks.execution import require_compute_host
from matrix_sparks.continuum import SparseResolventBackend,BoundaryWaves
host=require_compute_host();p=Path('water-sparse')
data=np.load(p/'sources-waves.npz');args=[load_npz(p/(name+'.npz')) for name in ['hamiltonian','overlap','boundary']]+[data['sources']]
waves=BoundaryWaves(*(data[name][0] for name in ['regular','irregular','regular_derivative','irregular_derivative']))
rows=[]
for rep in range(3):
 for reuse in ([False,True] if rep%2 else [True,False]):
  start=time.perf_counter();solver=SparseResolventBackend(*args,reuse_structure=reuse);setup=time.perf_counter()-start
  times=[];amps=[];diagnostics=[]
  for energy in [.29,.30,.31]:
   start=time.perf_counter();amps.append(solver.evaluate_amplitudes(energy,waves));times.append(time.perf_counter()-start);diagnostics.append(solver.last_diagnostics)
  rows.append(dict(repetition=rep,reuse=reuse,setup_seconds=setup,seconds=times,diagnostics=diagnostics))
  if reuse:cached=amps
  else:original=amps
 for x,y in zip(cached,original):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
report=dict(host=host,threads=1,scope='Three nearby energies with identical saved boundary waves, numerical solver benchmark only',rows=rows)
Path('sparse-reuse.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
