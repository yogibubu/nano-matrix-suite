from itertools import combinations_with_replacement,permutations
import numpy as np
import pytest
from matrix_trinity.product_diagonal import ProductDiagonalPolynomial


def test_energy_limited_samples_do_not_turn_unacquired_pairs_into_zeros():
    states=np.array([[0,0],[1,0],[0,1],[2,0],[1,1]])
    values=np.array([4.,9.,11.,17.,19.])
    p=ProductDiagonalPolynomial.from_samples(states,values)
    assert p.evaluate([2,1])==30.
    with pytest.raises(ValueError,match='unacquired'):p.evaluate([0,2])


def test_quadratic_diagonal_matches_independent_ladder_contractions_with_resonance():
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    rng=np.random.default_rng(318);n=3;w=np.array([900.,1500.,1800.])
    c=rng.normal(size=(n,)*3)*3;c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=rng.normal(size=(n,)*4);q=sum(q.transpose(p) for p in permutations(range(4)))/24
    g1=rng.normal(size=(n,)*3)*.01;g1=(g1+g1.swapaxes(0,1))/2
    g2=rng.normal(size=(n,)*4)*.01;g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,np.diag(w/scale),g1/scale,g2/scale,.17,quartic_coverage='semidiagonal')
    op=GVPT2EffectiveOperator(field,workspace={'modalized':_modalize_sonic_field(field)},resonance_policy='gdv')
    states=[]
    for degree in range(3):
        for indices in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(indices,minlength=n)))
    polynomial=ProductDiagonalPolynomial.from_samples(states,[op.diagonal(s) for s in states])
    targets=[(3,0,0),(1,1,1),(0,2,1),(2,0,2),(1,2,2)]
    np.testing.assert_allclose([polynomial.evaluate(s) for s in targets],[op.diagonal(s) for s in targets],atol=2e-10,rtol=1e-12)
