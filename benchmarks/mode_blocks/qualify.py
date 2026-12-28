from pathlib import Path
import sys,json,time
from itertools import permutations
from math import factorial
import numpy as np
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (CODE/'packages').glob('*/src')]
from matrix_trinity.mode_blocks import VibrationalModePartition, solve_mode_blocks, _modal_field
from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2
from matrix_trinity import SonicPropertyDerivatives, NativeResonantProperty
import argparse
parser=argparse.ArgumentParser(description='Compare selected factorized and global GVPT2 properties on a separable 12-mode model.')
parser.add_argument('--output',type=Path,required=True)
output=parser.parse_args().output
output.parent.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261025);n=12;w=700.+43*np.arange(n)
p=VibrationalModePartition(n,((0,1),(2,3),(4,5)),(6,7,8),(9,10,11))
tensors=[np.zeros((n,)*r) for r in (3,4,3,4)]
for b,tier in zip(p.blocks,p.tiers):
 if tier=='harmonic':continue
 for out,r in zip(tensors,(3,4,3,4)):
  raw=rng.normal(size=(len(b),)*r)*.15
  # Fully symmetric is also a valid metric-index symmetry.
  raw=sum(raw.transpose(a) for a in permutations(range(r)))/factorial(r)
  out[np.ix_(*(b,)*r)]=raw
field=_modal_field(w,tuple(tensors),'complete')
arrays=[]
for rank in (1,2,3):
 raw=rng.normal(size=(3,)+(n,)*rank)*(.1**(rank-1))
 raw=sum(raw.transpose((0,)+tuple(i+1 for i in a)) for a in permutations(range(rank)))/factorial(rank)
 arrays.append(raw)
derivatives=SonicPropertyDerivatives(*arrays)
with threadpool_limits(limits=1):
 start=time.perf_counter();model=solve_mode_blocks(field,p,coordinate_id='qualified-12',max_quanta=3,solver_options={'resonance_policy':'none'});block_s=time.perf_counter()-start
 start=time.perf_counter();reference=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='none');full_s=time.perf_counter()-start
 prop=model.properties(derivatives,coordinate_id='qualified-12')
 native=NativeResonantProperty.from_gvpt2(reference,field,derivatives)
 all_configs=np.array([[r.states.index(tuple(s[i] for i in b)) for b,r in zip(p.blocks,model.results)] for s in reference.states])
 ai=rng.integers(0,len(reference.states),32);bi=rng.integers(0,len(reference.states),32)
 ni=np.array([reference.states[i] for i in ai]);nf=np.array([reference.states[i] for i in bi])
 rev=np.array([(sum(f),int(j))<(sum(a),int(i)) for a,f,i,j in zip(ni,nf,ai,bi)])
 left=ni.copy();right=nf.copy();left[rev],right[rev]=nf[rev],ni[rev]
 # Compile both numerical paths before timing; preserve complete references.
 native.moments(left[:1],right[:1]);prop.moments(all_configs[ai[:1]],all_configs[bi[:1]])
 start=time.perf_counter();expected=native.moments(left,right);expected[rev]=expected[rev].conj();full_m=time.perf_counter()-start
 start=time.perf_counter();actual=prop.moments(all_configs[ai],all_configs[bi]);block_m=time.perf_counter()-start
 np.testing.assert_allclose(actual,expected,rtol=3e-10,atol=3e-11)
 np.testing.assert_allclose(model.energies(all_configs),reference.energies_cm,rtol=1e-12,atol=1e-9)
 report=dict(modes=n,pairs=len(ai),local_dimensions=model.diagnostics['block_state_counts'],sum_local_dimensions=sum(model.diagnostics['block_state_counts']),finite_product_states=model.diagnostics['product_state_count'],global_three_quantum_states=len(reference.states),block_solve_seconds=block_s,global_solve_seconds=full_s,block_moments_seconds=block_m,global_moments_seconds=full_m,selected_moment_speedup=full_m/block_m,maximum_absolute_moment_difference=float(abs(actual-expected).max()),partition=p.as_dict(),scope='Exactly block-separable synthetic curvilinear Hamiltonian; identical selected cold/hot product states and full mixed electrical tensors; numerical paths warmed before timing; not molecular model qualification')
 output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
