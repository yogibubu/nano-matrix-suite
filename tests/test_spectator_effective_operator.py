"""Spectator reuse preserves native virtual paths, kinetic terms and weak poles."""
from pathlib import Path
from itertools import permutations,combinations_with_replacement
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import benzonitrile  # noqa: F401
from spectator_effective_operator import SpectatorEffectiveOperator
from native_effective_operator import NativeEffectiveOperator
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field,_resonance_kind
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_spectator_reuse_matches_virtual_paths_with_kinetic_terms_and_threshold_crossings():
    rng=np.random.default_rng(291);n=4;w=np.array([900.,1500.,2400.03,1800.])
    f3=rng.normal(size=(n,)*3)*.3;f3=sum(f3.transpose(p) for p in permutations(range(3)))/6
    for ix in permutations((0,1,2)):f3[ix]=.0093*np.sqrt(8)
    f4=rng.normal(size=(n,)*4);f4=sum(f4.transpose(p) for p in permutations(range(4)))/24
    g1=rng.normal(size=(n,)*3)*.0001;g1=(g1+g1.swapaxes(0,1))/2
    # Preserve the deliberate numerical-cutoff crossing.
    for ix in permutations((0,1,2)):g1[ix]=0.
    g2=rng.normal(size=(n,)*4)*.01;g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4/CM_PER_HARTREE,np.diag(w/scale),g1/scale,g2/scale,.17,quartic_coverage='semidiagonal')
    modal=_modalize_sonic_field(field)
    old=NativeEffectiveOperator(field,workspace={'modalized':modal})
    new=SpectatorEffectiveOperator(field,workspace={'modalized':modal})
    independent=GVPT2EffectiveOperator(field,workspace={'modalized':modal})
    states=[]
    for degree in range(4):
        for ix in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(ix,minlength=n)))
    pairs=[(a,b) for a in states for b in states if a<b and _resonance_kind(a,b) in ('1-1','2-2','1-3')]
    selected=rng.choice(len(pairs),min(160,len(pairs)),replace=False)
    for number,index in enumerate(selected):
        a,b=pairs[index]
        try:expected=old.second_order(a,b)
        except ValueError:
            with pytest.raises(ValueError,match='Unresolved'):new.second_order(a,b)
            continue
        np.testing.assert_allclose(new.second_order(a,b),expected,atol=2e-10,rtol=1e-11)
        np.testing.assert_allclose(new.second_order(b,a),old.second_order(b,a),atol=2e-10,rtol=1e-11)
        if number<10:np.testing.assert_allclose(new.second_order(a,b),independent.second_order(a,b),atol=2e-10,rtol=1e-11)
        common=rng.integers(0,3,size=n);aa=tuple(np.asarray(a)+common);bb=tuple(np.asarray(b)+common)
        try:expected=old.second_order(aa,bb)
        except ValueError:
            with pytest.raises(ValueError,match='Unresolved'):new.second_order(aa,bb)
            continue
        np.testing.assert_allclose(new.second_order(aa,bb),expected,atol=2e-9,rtol=1e-11)
    assert new.spectator_statistics['reused_pairs']>0
    assert new.spectator_statistics['maximum_check_error_cm']<2e-10


def test_complete_polyads_and_screening_are_unchanged(monkeypatch):
    import prepare_native_cascade_case as prepare
    rng=np.random.default_rng(79);n=3;w=np.array([900.,1750.,1800.])
    c=rng.normal(size=(n,)*3)*12;c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=rng.normal(size=(n,)*4)*2;q=sum(q.transpose(p) for p in permutations(range(4)))/24
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,np.diag(w/scale),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    states=[]
    for degree in range(4):
        for ix in combinations_with_replacement(range(n),degree):states.append(tuple(np.bincount(ix,minlength=n)))
    def solve():return prepare.accelerated(field,candidate_states=tuple(states),max_quanta=3,max_mode_quanta=3,max_states=len(states),resonance_policy='gdv',_workspace={'modalized':_modalize_sonic_field(field)})
    monkeypatch.setattr(prepare,'ASSEMBLY_WORKERS',2)
    monkeypatch.setattr(prepare.operator_module,'GVPT2EffectiveOperator',NativeEffectiveOperator)
    monkeypatch.setattr(prepare,'NativeEffectiveOperator',NativeEffectiveOperator)
    baseline=solve()
    monkeypatch.setattr(prepare,'NativeEffectiveOperator',SpectatorEffectiveOperator)
    fast=solve()
    np.testing.assert_allclose(fast.energies_cm,baseline.energies_cm,atol=2e-10,rtol=1e-12)
    np.testing.assert_array_equal(fast.deperturbed_cm,baseline.deperturbed_cm)
    assert [(r['i'],r['j'],r['kind']) for r in fast.resonances]==[(r['i'],r['j'],r['kind']) for r in baseline.resonances]
    for a,b in zip(fast.blocks,baseline.blocks):
        assert a['indices']==b['indices']
        np.testing.assert_allclose(a['hamiltonian_cm'],b['hamiltonian_cm'],atol=2e-10,rtol=1e-12)
    assert fast.diagnostics['spectator_reuse']['direct_verifications']>0


def test_degree_bounded_join_retains_every_cubic_group_in_original_order():
    from cubic_shift_join import cubic_product_groups
    from matrix_trinity.native_resonant_property import _product_groups
    rng=np.random.default_rng(981);n=4;w=np.array([907.,1301.,1709.,2417.])
    c=rng.normal(size=(n,)*3);c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=np.zeros((n,)*4);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q,np.diag(w/scale),np.zeros_like(c),q,0.,quartic_coverage='semidiagonal')
    op=NativeEffectiveOperator(field,workspace={'modalized':_modalize_sonic_field(field)})
    data=op.native.data;memo=op.native._field_cache();shifts=data.shifts[data.offsets[0]:data.offsets[1]]
    selected=[]
    for _ in range(200):
        a,b=rng.integers(0,len(shifts),size=2);shift=shifts[a]+shifts[b]
        if np.abs(shift).sum() in (2,4,6):selected.append(shift)
    assert {int(abs(s).sum()) for s in selected}=={2,4,6}
    for shift in selected:
        np.testing.assert_array_equal(cubic_product_groups(shift,data,memo),_product_groups(0,0,shift,data,memo))


def test_path_local_coefficients_include_unchanged_spectator_powers():
    from spectator_effective_operator import (fixed_spectator_coefficients,partition_virtual_pairs,
        virtual_pair_sum,ladder_factor)
    from native_diagonal_remainder import threshold_sensitive_groups
    n=5;w=np.array([903.,1277.,1631.,2129.,2797.]);rng=np.random.default_rng(401)
    c=rng.normal(size=(n,)*3)*.3;c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=np.zeros((n,)*4);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q,np.diag(w/scale),np.zeros_like(c),q,0.,quartic_coverage='semidiagonal')
    op=NativeEffectiveOperator(field,workspace={'modalized':_modalize_sonic_field(field)})
    data=op.native.data;memo=op.native._field_cache();sensitive=np.zeros(len(data.shifts),bool)
    groups,_=threshold_sensitive_groups(op);sensitive[groups]=True
    for shift in (np.array([1,-1,0,0,0]),np.array([2,0,0,0,0])):
        base=np.maximum(-shift,0)
        fixed,_=partition_virtual_pairs(shift,data,op.resonant_groups,sensitive,op.denominator_tolerance,memo)
        def direct(a):return virtual_pair_sum(a,shift,fixed,data,op.resonant_groups,op.zero,op.denominator_tolerance,memo,False)/ladder_factor(a,shift)
        old_origin=direct(base)
        old_linear=np.array([direct(base+np.eye(n,dtype=int)[k])-old_origin for k in range(n)])
        origin,linear=fixed_spectator_coefficients(base,shift,fixed,data,memo,op.resonant_groups)
        np.testing.assert_allclose(origin,old_origin,atol=2e-12,rtol=1e-11)
        np.testing.assert_allclose(linear,old_linear,atol=2e-12,rtol=1e-11)
        assert np.any(abs(linear[2:])>1e-12)
