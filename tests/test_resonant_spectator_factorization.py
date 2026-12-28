"""A decoupled spectator must not change a resonant emission probability."""
from itertools import permutations,product
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.mark.parametrize('metric',[False,True])
@pytest.mark.parametrize('electrical',[False,True])
@pytest.mark.parametrize('resonance_order',[2,3])
def test_mixed_cold_and_hot_emission_factorizes_with_decoupled_spectator(metric,electrical,resonance_order):
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,_curvilinear_basis_moments_by_order
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
    from matrix_trinity.resonant_support import lower_closed_extension

    # Mode 0 is an exactly decoupled spectator. Both first- and second-order
    # resonant partners must survive the boundary of the primary q<=3 box.
    w=np.array([100.,1000.,resonance_order*1000.+.04]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    f3[1,1,1]=.2
    if resonance_order==2:
        for p in set(permutations((1,1,2))):f3[p]=.8
    for p in set(permutations((1,1,1,2))):f4[p]=.8
    g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    if metric:g2[1,1,1,2]=g2[1,1,2,1]=.03
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4/CM_PER_HARTREE,
        np.diag(w/scale),g1/scale,g2/scale,0.,quartic_coverage='complete')
    modal=_modalize_sonic_field(field)
    np.testing.assert_allclose(modal[0],w,atol=1e-10)
    operator=GVPT2EffectiveOperator(field,workspace={'modalized':modal},resonance_policy='gdv')
    base=np.array(sorted((s for s in product(range(4),repeat=3) if sum(s)<=3 and np.dot(s,w)<=3400),
                         key=lambda s:(sum(s),s)),np.int64)
    spectators=(0,1,2)
    states=lower_closed_extension(base,[(2,resonance_order,0)])
    assert not np.any(np.all(base==[2,resonance_order,0],axis=1))
    np.testing.assert_array_equal(states[:len(base)],base)
    lookup={tuple(s):i for i,s in enumerate(states)}
    blocks=[];matrices=[];members=[]
    for spectator in spectators:
        occupations=[(spectator,0,1),(spectator,resonance_order,0)]
        indices=np.array([lookup[s] for s in occupations])
        h=np.diag([operator.diagonal(s) for s in occupations])
        coupling=operator.coupling(*occupations) if resonance_order==2 else operator.dd_coupling(*occupations,'1-3')
        h[0,1]=h[1,0]=float(np.real(coupling))
        blocks.append(dict(indices=indices,hamiltonian_cm=h));matrices.append(h);members.append(indices)
    for spectator,h in zip(spectators[1:],matrices[1:]):
        np.testing.assert_allclose(h-spectator*w[0]*np.eye(2),matrices[0],atol=1e-10,rtol=1e-12)
    result=SimpleNamespace(states=tuple(map(tuple,states)),frequencies_cm=w,blocks=tuple(blocks),
        diagnostics={'effective_operator_profile':dict(resonance_policy='gdv')})
    first=np.array([[0.,.05,.2],[0.,.05,.2]])
    second=np.zeros((2,3,3));third=np.zeros((2,3,3,3))
    if electrical:
        second[0,1,2]=second[0,2,1]=.01
        third[0,1,1,1]=.01;third[0,2,2,2]=.02
    derivatives=SonicPropertyDerivatives(first,second,third)
    provider=NativeResonantProperty.from_gvpt2(result,field,derivatives,
        modalized=modal,support_wave_limit=.3)
    records=[];reference_cache={}
    for spectator,indices,h in zip(spectators,members,matrices):
        lower=(spectator,0,0)
        bare=provider.moments(np.repeat([lower],2,axis=0),states[indices])
        reverse=provider.moments(states[indices],np.repeat([lower],2,axis=0))
        np.testing.assert_allclose(reverse,bare.conjugate(),atol=2e-12,rtol=2e-10)
        reference=_curvilinear_basis_moments_by_order(result,derivatives,2,field,
            initial_state=lower,final_indices=tuple(indices),_reduced_cache=reference_cache)
        np.testing.assert_allclose(np.asarray(reference)[:,indices,:].transpose(1,0,2),bare,
                                   atol=2e-12,rtol=2e-10)
        energies,vectors=np.linalg.eigh(h)
        mixed=np.einsum('boc,br->roc',bare,vectors)
        gaps=energies-operator.diagonal(lower)
        strengths=abs(mixed.sum(axis=1))**2
        rates=EINSTEIN_PER_CM3_AU2*gaps[:,None]**3*strengths
        records.append((bare,gaps,strengths,rates))
    for record in records[1:]:
        for cold,hot in zip(records[0],record):
            np.testing.assert_allclose(hot,cold,atol=2e-11,rtol=2e-10)
    # The two resonant branches exhaust the same total intensity for both
    # spectator sectors, including mechanical and electrical channels.
    for record in records[1:]:
        np.testing.assert_allclose(record[2].sum(axis=0),records[0][2].sum(axis=0),atol=2e-12)
