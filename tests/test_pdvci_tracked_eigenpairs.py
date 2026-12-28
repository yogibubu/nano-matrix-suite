"""Target Davidson agrees with full diagonalization and exact moment sums."""
import numpy as np
from scipy import sparse
from matrix_pdvci.recycled_roots import RecycledRoots
from matrix_pdvci.algebraic import (PDVCI,BosonPolynomial,coordinate_terms,
    GradedBosonOperator,algebraic_vp2td_reference)


def test_interior_root_reuses_trinity_and_matches_dense_reference():
    n=300
    h=sparse.diags((np.full(n-2,.03),np.arange(1,n)*2.,np.full(n-2,.03)),(-1,0,1),shape=(n-1,n-1))
    h=sparse.block_diag((sparse.csr_matrix((1,1)),h),format='csr')
    e,u=np.linalg.eigh(h.toarray());roots=(0,157)
    initial=u[:,roots]+1e-5*np.random.default_rng(41).normal(size=(n,2))
    actual,v,info=RecycledRoots().solve_tracked(h,tuple((i,)for i in range(n)),initial,signature='test',tolerance=1e-8)
    np.testing.assert_allclose(actual,e[list(roots)],atol=1e-8)
    assert np.max(np.linalg.norm(h@v-v*actual,axis=0))<1e-8
    assert not info['full_spectral_diagonalization']


def test_partial_roots_reproduce_full_transition_moments_and_sum_rule():
    zero=BosonPolynomial.zero(1)
    mu=GradedBosonOperator(coordinate_terms(1,[(1.,((0,'q'),)),(.1,((0,'q_q_q'),))]),zero,zero)
    ref=algebraic_vp2td_reference((1000.,),zero,zero,properties={'mu':mu})
    states=tuple((i,)for i in range(8));solver=PDVCI(ref,states,max_states=8,resonance_domain=states,fixed_normal_form_states=((0,),))
    full=solver.solve(roots=8,matrix_free=False)
    part=solver.solve(roots=2,matrix_free=False,tracked_vectors=full.vectors[:,:2])
    np.testing.assert_allclose(part.energies_cm,full.energies_cm[:2],atol=1e-9)
    np.testing.assert_allclose(part.transition_moments('mu'),full.transition_moments('mu')[:2,:2],atol=1e-10)
    np.testing.assert_allclose(part.inelastic_strength_sum('mu'),full.inelastic_strength_sum('mu'),atol=1e-10)
    assert abs(part.transition_moments('mu')[0,1])**2<part.inelastic_strength_sum('mu')
