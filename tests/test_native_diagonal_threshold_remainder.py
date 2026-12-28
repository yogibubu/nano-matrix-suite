from itertools import combinations_with_replacement,permutations
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import benzonitrile  # noqa: F401
from native_effective_operator import NativeEffectiveOperator
from native_diagonal_remainder import threshold_sensitive_groups,diagonal_threshold_remainder
from matrix_trinity.product_diagonal import ProductDiagonalPolynomial
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_threshold_crossing_is_retained_as_an_explicit_nonquadratic_remainder():
    n=3;w=np.array([900.,1500.,2400.03]);c=np.zeros((n,)*3);q=np.zeros((n,)*4)
    for ix in permutations(range(n)):c[ix]=.0093*np.sqrt(8)
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    f=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,np.diag(w/scale),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    modal=_modalize_sonic_field(f);op=NativeEffectiveOperator(f,workspace={'modalized':modal},resonance_policy='gdv_legacy')
    direct=GVPT2EffectiveOperator(f,workspace={'modalized':modal},resonance_policy='gdv_legacy')
    groups,report=threshold_sensitive_groups(op)
    assert report['threshold_sensitive_shift_groups']==2
    states=[]
    for degree in range(3):
        for ix in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(ix,minlength=n)))
    values=np.array([direct.diagonal(s) for s in states])
    def remainder(rows):return diagonal_threshold_remainder(np.asarray(rows,np.int64),groups,op.native.data,op.zero,op.denominator_tolerance,op.native._field_cache())
    raw=ProductDiagonalPolynomial.from_samples(states,values)
    corrected=ProductDiagonalPolynomial.from_samples(states,values-remainder(states))
    targets=[(1,1,1),(2,1,0),(1,2,0),(0,1,2),(2,2,1)]
    expected=np.array([direct.diagonal(s) for s in targets])
    assert np.max(abs(np.array([raw.evaluate(s) for s in targets])-expected))>1e-4
    np.testing.assert_allclose(np.array([corrected.evaluate(s) for s in targets])+remainder(targets),expected,atol=2e-10,rtol=1e-12)
