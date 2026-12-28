import sys,time,json,tempfile
from pathlib import Path
root=Path.cwd()
sys.path[:0]=[str(p) for p in (root/'packages').glob('*/src')]+[str(root)]
import numpy as np
from threadpoolctl import threadpool_limits
from tests.test_selected_transition_workspace import case,scalar_reference
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace
rng=np.random.default_rng(304)
field,result,prop=case()
n=32
result.states=tuple((i,0) for i in range(n))
u,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
result.blocks=(dict(indices=np.arange(n),eigenvectors=u,basis_to_root=np.arange(n),hamiltonian_cm=np.eye(n)),)
workspace=SelectedTransitionWorkspace(result,field,prop)
for i in range(n):
 for j in range(i,n):
  value=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
  workspace.bare[i,j]=value.real if i==j else value
pairs=np.array([(i,j) for i in range(16) for j in range(16)])
with threadpool_limits(limits=1):
 start=time.perf_counter();reference=scalar_reference(workspace,pairs);scalar=time.perf_counter()-start
 start=time.perf_counter();actual=workspace._contract_blocks(pairs,workspace._column);blocked=time.perf_counter()-start
np.testing.assert_allclose(actual,reference,atol=2e-14,rtol=2e-12)
# Measure old full-archive rewrite versus one incremental addition on the same data.
with tempfile.TemporaryDirectory() as directory:
 ws=SelectedTransitionWorkspace(result,field,prop,cache_path=Path(directory)/'cache.npz')
 for k in range(20000):ws.bare[k,k+1]=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
 ws._pending_keys.update(ws.bare);ws.save()
 old={p:p.stat().st_size for p in ws._journal.glob('part-*.npz')}
 for k in range(20000,20200):ws.bare[k,k+1]=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3));ws._pending_keys.add((k,k+1))
 start=time.perf_counter();ws.save();append=time.perf_counter()-start
 start=time.perf_counter();ws.compact();full=time.perf_counter()-start
report=dict(contraction=dict(polyad_states=n,queries=len(pairs),scalar_seconds=scalar,blocked_seconds=blocked,speedup=scalar/blocked,max_absolute_error=float(abs(actual-reference).max())),checkpoint=dict(existing_entries=20000,new_entries=200,incremental_seconds=append,full_compaction_seconds=full,ratio=full/append),scope='Synthetic component benchmarks; not a whole-cascade speedup. Model, phases and cutoffs unchanged.')
out=root/'docs/reports/benzonitrile_cascade_20261024/block_affinity_incremental.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
