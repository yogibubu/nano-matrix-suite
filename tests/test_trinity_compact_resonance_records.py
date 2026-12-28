from collections import Counter
from itertools import combinations_with_replacement,permutations
import numpy as np
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2


def test_compact_screening_retains_the_identical_hamiltonians_and_decision_counts():
    n=3;w=np.array([900.,1500.,1800.]);c=np.zeros((n,)*3);q=np.zeros((n,)*4)
    for key in set(permutations((0,0,2))):c[key]=70.
    for key in set(permutations((0,1,1,2))):q[key]=3.
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,np.diag(w/scale),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    states=[]
    for degree in range(4):
        for ix in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(ix,minlength=n)))
    options=dict(candidate_states=tuple(states),max_quanta=3,max_mode_quanta=3,max_states=len(states),resonance_policy='gdv')
    full=solve_sonic_gvpt2(field,**options)
    compact=solve_sonic_gvpt2(field,retain_rejected_resonances=False,**options)
    np.testing.assert_array_equal(compact.energies_cm,full.energies_cm)
    np.testing.assert_array_equal(compact.deperturbed_cm,full.deperturbed_cm)
    assert compact.resonances==tuple(r for r in full.resonances if r['decision']=='accepted')
    assert compact.diagnostics['resonance_recording']['decision_counts']==dict(Counter(r['decision'] for r in full.resonances))
    assert compact.diagnostics['candidate_pair_count']==full.diagnostics['candidate_pair_count']
    for a,b in zip(compact.blocks,full.blocks):
        assert a['indices']==b['indices']
        np.testing.assert_array_equal(a['hamiltonian_cm'],b['hamiltonian_cm'])
