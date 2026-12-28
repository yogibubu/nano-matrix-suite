from itertools import combinations_with_replacement,permutations
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'benchmarks/mode_blocks'))
import prepare_native_cascade_case as p
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM

def test_parallel_diagonals_preserve_resonant_polyads_and_energies():
 rng=np.random.default_rng(730);n=3;w=np.array([900.,1500.,1800.]);c=rng.normal(size=(n,)*3)*5;c=sum(c.transpose(ix) for ix in permutations(range(3)))/6;q=rng.normal(size=(n,)*4);q=sum(q.transpose(ix) for ix in permutations(range(4)))/24;scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
 f=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,np.diag(w/scale),np.zeros_like(c),np.zeros_like(q),.17,quartic_coverage='semidiagonal')
 states=[]
 for degree in range(4):
  for indices in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(indices,minlength=n)))
 def run(workers):
  p.ASSEMBLY_WORKERS=workers
  return p.accelerated(f,candidate_states=tuple(states),max_quanta=3,max_mode_quanta=3,max_states=len(states),resonance_policy='gdv',_workspace={'modalized':_modalize_sonic_field(f)})
 original_operator=p.operator_module.GVPT2EffectiveOperator
 sequential=run(1)
 assert p.operator_module.GVPT2EffectiveOperator is original_operator
 parallel=run(3);p.ASSEMBLY_WORKERS=1
 assert p.operator_module.GVPT2EffectiveOperator is original_operator
 np.testing.assert_allclose(parallel.deperturbed_cm,sequential.deperturbed_cm,atol=2e-10,rtol=1e-12)
 np.testing.assert_allclose(parallel.energies_cm,sequential.energies_cm,atol=2e-10,rtol=1e-12)
 assert len(parallel.blocks)==len(sequential.blocks)
 for a,b in zip(parallel.blocks,sequential.blocks):np.testing.assert_array_equal(a['indices'],b['indices'])
 assert [(r['i'],r['j'],r['kind']) for r in parallel.resonances]==[(r['i'],r['j'],r['kind']) for r in sequential.resonances]
