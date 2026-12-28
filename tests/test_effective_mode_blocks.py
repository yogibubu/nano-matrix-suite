"""Effective blocks retain vacuum virtual paths through omitted modes."""
import numpy as np
import pytest

from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2
from matrix_trinity.effective_mode_blocks import solve_vacuum_dressed_mode_blocks
from matrix_trinity.mode_blocks import VibrationalModePartition, solve_mode_blocks
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from tests.test_trinity_reduced_transition_polynomials import _case


@pytest.mark.parametrize('metric',[False,True])
@pytest.mark.parametrize('policy',['none','gdv'])
def test_one_effective_block_reproduces_full_gvpt2(metric,policy):
    _,_,field,prop=_case(3,metric)
    full=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy=policy)
    partition=VibrationalModePartition(3,((0,1,2),))
    model=solve_vacuum_dressed_mode_blocks(field,partition,coordinate_id='common',
        candidate_states_per_block=(full.states,),solver_options={'resonance_policy':policy})
    np.testing.assert_allclose(model.results[0].deperturbed_cm,full.deperturbed_cm,atol=2e-10)
    np.testing.assert_allclose(model.results[0].energies_cm,full.energies_cm,atol=2e-10)
    np.testing.assert_allclose(model.zero_point_cm,full.zero_point_cm,atol=2e-10)


@pytest.mark.parametrize('metric',[False,True])
def test_vacuum_contraction_preserves_full_diagonal_and_mixed_effective_property(metric):
    _,_,field,_=_case(3,metric)
    derivatives=SonicPropertyDerivatives(*(np.ones((2,)+(3,)*rank) for rank in (1,2,3)))
    partition=VibrationalModePartition(3,((0,1),),diagonal_modes=(2,))
    bases=(((0,0),(1,0),(0,1),(1,1)),((0,),(1,),(2,)))
    model=solve_vacuum_dressed_mode_blocks(field,partition,coordinate_id='same',
        candidate_states_per_block=bases,solver_options={'resonance_policy':'none'})
    op=GVPT2EffectiveOperator(field,resonance_policy='none')
    e0=op.diagonal((0,0,0))
    for block,result in zip(partition.blocks,model.results):
        for state,actual in zip(result.states,result.energies_cm):
            full=np.zeros(3,int);full[list(block)]=state
            np.testing.assert_allclose(actual,op.diagonal(tuple(full))-e0,atol=1e-12)
    raw=solve_mode_blocks(field,partition,coordinate_id='same',max_quanta=2,
                         solver_options={'resonance_policy':'none'})
    assert max(abs(model.results[0].fundamentals_cm-raw.results[0].fundamentals_cm))>1e-5
    full=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='none')
    provider=NativeResonantProperty.from_gvpt2(full,field,derivatives)
    initial=np.array([[0,0],[1,1],[3,2]])
    final=np.array([[1,0],[2,0],[2,1]])
    expected=[]
    for n,f in zip(initial,final):
        ni,_=model.bare_column(n);nf,_=model.bare_column(f)
        if (sum(nf[0]),tuple(nf[0]))<(sum(ni[0]),tuple(ni[0])):
            expected.append(provider.moments(nf,ni)[0].conj())
        else:
            expected.append(provider.moments(ni,nf)[0])
    actual=model.moments(provider,initial,final,coordinate_id='same')
    np.testing.assert_allclose(actual,expected,atol=1e-13)
    with pytest.raises(ValueError,match='coordinate_id'):
        model.moments(provider,initial,final,coordinate_id='different')
    assert not model.diagnostics['raw_derivative_masking']


def test_dressed_harmonic_tier_keeps_a_linear_ladder_and_validates_local_support():
    _,_,field,_=_case(2,False)
    p=VibrationalModePartition(2,diagonal_modes=(0,),harmonic_modes=(1,))
    bases=(((0,),(1,),(2,)),)*2
    model=solve_vacuum_dressed_mode_blocks(field,p,coordinate_id='ladder',
        candidate_states_per_block=bases,solver_options={'resonance_policy':'none'})
    np.testing.assert_allclose(model.results[1].energies_cm,[0,model.results[1].energies_cm[1],2*model.results[1].energies_cm[1]])
    with pytest.raises(ValueError,match='one candidate'):
        solve_vacuum_dressed_mode_blocks(field,p,coordinate_id='bad',candidate_states_per_block=bases[:1])
    with pytest.raises(ValueError,match='invalid or incomplete'):
        solve_vacuum_dressed_mode_blocks(field,p,coordinate_id='bad',candidate_states_per_block=(((0,),),bases[1]))
    with pytest.raises(MemoryError,match='matrix-storage budget'):
        solve_vacuum_dressed_mode_blocks(field,p,coordinate_id='budget',candidate_states_per_block=bases,
            maximum_matrix_bytes=1)


def test_exact_fermi_block_retains_coherent_local_columns():
    from matrix_trinity.mode_blocks import _modal_field, _column
    f3=np.zeros((2,)*3)
    f3[0,0,1]=f3[0,1,0]=f3[1,0,0]=60.
    field=_modal_field(np.array([1000.,2000.]),(f3,np.zeros((2,)*4),np.zeros((2,)*3),np.zeros((2,)*4)),'complete')
    full=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv')
    model=solve_vacuum_dressed_mode_blocks(field,VibrationalModePartition(2,((0,1),)),
        coordinate_id='fermi',candidate_states_per_block=(full.states,),solver_options={'resonance_policy':'gdv'})
    assert model.results[0].blocks
    np.testing.assert_allclose(model.results[0].energies_cm,full.energies_cm,atol=1e-11)
    dipole=SonicPropertyDerivatives(np.array([[0.,1.]]),np.zeros((1,2,2)),np.zeros((1,2,2,2)))
    provider=NativeResonantProperty.from_gvpt2(full,field,dipole)
    uppers=np.array([full.states.index((0,1)),full.states.index((2,0))])
    ground=full.states.index((0,0))
    actual=model.moments(provider,np.full((2,1),ground),uppers[:,None],coordinate_id='fermi')
    expected=[]
    for upper in uppers:
        ids,weights=_column(full,int(upper))
        values=provider.moments(np.zeros((len(ids),2),int),np.asarray([full.states[i] for i in ids]))
        expected.append(np.einsum('p,prc->rc',weights.conj(),values))
    np.testing.assert_allclose(abs(actual),abs(np.asarray(expected)),atol=1e-12)


@pytest.mark.parametrize('policy', ['gdv', 'gdv_legacy'])
def test_fundamental_contacts_use_the_requested_screening_in_both_solvers(policy):
    from itertools import permutations
    from matrix_trinity.mode_blocks import _modal_field
    f3=np.zeros((3,)*3)
    for mode,value in ((1,60.),(2,65.)):
        for indices in set(permutations((0,0,mode))):f3[indices]=value
    field=_modal_field(np.array([1000.,2000.,2010.]),
        (f3,np.zeros((3,)*4),np.zeros((3,)*3),np.zeros((3,)*4)),'complete')
    full=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy=policy)
    model=solve_vacuum_dressed_mode_blocks(field,VibrationalModePartition(3,((0,1,2),)),
        coordinate_id='closure',candidate_states_per_block=(full.states,),solver_options={'resonance_policy':policy})
    assert any(len(b['indices'])==3 for b in full.blocks)
    np.testing.assert_allclose(model.results[0].energies_cm,full.energies_cm,atol=1e-10)


def test_linear_reference_dipole_requires_internal_curvature_terms():
    from matrix_trinity.curvilinear_rechart import rechart_rectilinear_field, rechart_property_derivatives
    _,_,field,_=_case(2,False)
    b=np.zeros((2,)*3);b[0,0,1]=b[0,1,0]=.03;b[1,0,0]=-.02
    c=np.zeros((2,)*4)
    _,details=rechart_rectilinear_field(field,b,c)
    first=np.array([[1.,.4]])
    original=(first,np.zeros((1,2,2)),np.zeros((1,2,2,2)))
    internal=rechart_property_derivatives(*original,details['inverse_second'],details['inverse_third'])
    assert np.linalg.norm(internal[1])>0
    assert np.linalg.norm(internal[2])>0
    recovered=rechart_property_derivatives(*internal,b,c)
    for actual,expected in zip(recovered,original):
        np.testing.assert_allclose(actual,expected,atol=1e-14)


def test_workspace_reuses_contractions_across_partitions_and_rejects_other_fields():
    _,_,field,_=_case(3,False)
    full=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv')
    workspace={}
    for partition in (VibrationalModePartition(3,((0,1,2),)),
                      VibrationalModePartition(3,((0,1),),diagonal_modes=(2,))):
        bases=tuple(tuple(sorted({tuple(s[i] for i in b) for s in full.states})) for b in partition.blocks)
        kw=dict(coordinate_id='reuse',candidate_states_per_block=bases,solver_options={'resonance_policy':'gdv'})
        reused=solve_vacuum_dressed_mode_blocks(field,partition,workspace=workspace,**kw)
        fresh=solve_vacuum_dressed_mode_blocks(field,partition,**kw)
        for a,b in zip(reused.results,fresh.results):
            np.testing.assert_allclose(a.energies_cm,b.energies_cm,atol=1e-12)
        if len(partition.blocks)==1:
            np.testing.assert_allclose(reused.results[0].energies_cm,
                [full.energies_cm[full.states.index(s)] for s in reused.results[0].states],atol=1e-10)
        assert workspace['effective_diagonal_elements']
    _,_,other,_=_case(3,False)
    with pytest.raises(ValueError,match='different field'):
        solve_vacuum_dressed_mode_blocks(other,partition,workspace=workspace,**kw)
    with pytest.raises(ValueError,match='different operator profiles'):
        solve_vacuum_dressed_mode_blocks(field,partition,workspace=workspace,
            **{**kw,'solver_options':{'resonance_policy':'none'}})
