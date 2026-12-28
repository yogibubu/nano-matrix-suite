"""Native mechanical contractions must retain resonant poles and kinetic terms."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import benzonitrile  # noqa: F401
from native_effective_operator import NativeEffectiveOperator
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_native_full_virtual_paths_with_fermi_resonance_and_kinetic_derivatives():
    rng=np.random.default_rng(8);n=3;w=np.array([900.,1500.,1800.])
    c=rng.normal(size=(n,)*3)*3
    c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=rng.normal(size=(n,)*4)*.5
    q=sum(q.transpose(p) for p in permutations(range(4)))/24
    g1=rng.normal(size=(n,)*3)*.01;g1=(g1+g1.swapaxes(0,1))/2
    g2=rng.normal(size=(n,)*4)*.01
    g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/scale),g1/scale,g2/scale,.17,quartic_coverage='semidiagonal')
    modal=_modalize_sonic_field(field)
    direct=GVPT2EffectiveOperator(field,workspace={'modalized':modal})
    native=NativeEffectiveOperator(field,workspace={'modalized':modal})
    expected_flags=np.zeros(len(native.native.data.shifts),bool)
    for group in range(native.native.data.offsets[0],native.native.data.offsets[1]):
        shift=native.native.data.shifts[group]
        a=tuple(map(int,np.maximum(-shift,0)));b=tuple(map(int,np.maximum(shift,0)))
        expected_flags[group]=direct.resonant_fermi(a,b,1.)
    np.testing.assert_array_equal(native.resonant_groups,expected_flags)
    states=[(0,0,0),(1,0,0),(0,0,1),(2,0,0),(1,1,1),(3,0,0),(2,1,0)]
    np.testing.assert_allclose([native.diagonal(s) for s in states],[direct.diagonal(s) for s in states],atol=2e-10,rtol=1e-12)
    for a,b in [(states[1],states[2]),(states[3],states[4]),(states[5],states[6])]:
        np.testing.assert_allclose(native.second_order(a,b),direct.second_order(a,b),atol=2e-10,rtol=1e-12)


def test_indexed_quartic_diagonal_matches_independent_ladder_actions():
    from native_effective_operator import quartic_expectation_indexed
    from matrix_trinity.curvilinear_vpt2 import _quartic_expectation
    rng=np.random.default_rng(319);n=5
    f4=rng.normal(size=(n,)*4);f4=sum(f4.transpose(p) for p in permutations(range(4)))/24
    # Keep a fully nonsymmetric metric here to check all p-q orderings.
    g2=rng.normal(size=(n,)*4)
    states=[np.zeros(n,dtype=int),np.array([3,1,0,2,4]),np.array([0,7,2,0,1])]
    for state in states:
        np.testing.assert_allclose(quartic_expectation_indexed(state,f4,g2,.23),
            _quartic_expectation(tuple(state),f4,g2,.23,0.),atol=1e-12,rtol=1e-13)


def test_one_resonant_leg_retains_the_other_python_owner_contribution():
    from native_effective_operator import selected_leg_inverse
    from spectator_effective_operator import SpectatorEffectiveOperator
    n=3;w=np.array([900.,1500.,2400.03])
    f3=np.zeros((n,)*3)
    for indices in permutations(range(n)):f3[indices]=2.
    # A second cubic supplies paths sharing precisely one selected Fermi leg.
    for indices in set(permutations((0,0,1))):f3[indices]=1.
    q=np.zeros((n,)*4);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f3/CM_PER_HARTREE,q,
        np.diag(w/scale),np.zeros_like(f3),q,0.,quartic_coverage='semidiagonal')
    modal=_modalize_sonic_field(field)
    owner=GVPT2EffectiveOperator(field,workspace={'modalized':modal})
    native=NativeEffectiveOperator(field,workspace={'modalized':modal})
    reused=SpectatorEffectiveOperator(field,workspace={'modalized':modal})
    witnessed=0
    for a,b in (((0,0,0),(1,0,1)),((1,1,0),(2,1,1)),((2,2,1),(3,2,2))):
        ca=owner.cubic(a,retain=False);cb=owner.cubic(b,retain=False)
        discarded=0j
        for r in ca.keys() & cb.keys():
            va,vb=ca[r],cb[r]
            ra=owner.resonant_fermi(a,r,va);rb=owner.resonant_fermi(b,r,vb)
            if ra != rb:
                witnessed+=1
                state=b if ra else a
                discarded+=.5*np.conjugate(va)*vb/(owner.harmonic(state)-owner.harmonic(r))
        expected=owner.second_order(a,b)
        np.testing.assert_allclose(native.second_order(a,b),expected,atol=2e-10,rtol=1e-12)
        np.testing.assert_allclose(reused.second_order(a,b),expected,atol=2e-10,rtol=1e-12)
        np.testing.assert_allclose(reused.second_order(b,a),np.conjugate(expected),atol=2e-10,rtol=1e-12)
        assert abs(discarded)>1e-12
    assert witnessed>0
    assert reused.spectator_statistics['reused_pairs']>0
    # A selected exact pole is excluded; an unresolved nonzero one still fails.
    assert selected_leg_inverse(0.,True,1.,.01,1e-6)==0.
    import pytest
    with pytest.raises(ValueError,match='Unresolved'):
        selected_leg_inverse(0.,False,1.,.01,1e-6)
