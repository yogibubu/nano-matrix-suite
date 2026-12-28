"""A Hamiltonian Fermi partition must reach virtual spectator occupations."""
from itertools import product,permutations
import numpy as np
import pytest
from matrix_trinity.reduced_resonant_transitions import PairReducedField,PairReducedProperty
from matrix_trinity.native_resonant_property import NativeResonantProperty,_internal


@pytest.mark.parametrize('metric',[False,True])
@pytest.mark.parametrize('momentum',[False,True])
def test_implicit_fermi_partition_matches_explicit_virtual_buffer(metric,momentum):
    omega=np.array([500.,700.,1200.2]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for p in permutations(range(3)):f3[p]=.8
    g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    if metric:
        g1[0,1,2]=g1[1,0,2]=.02
    tensors=(omega,f3,f4,g1,g2);shift=(1,1,-1)
    implicit=PairReducedField(*tensors,{},fermi_shifts=[shift])
    buffer=[s for s in product(range(9),repeat=3) if sum(s)<=8]
    mask={}
    for a in buffer:
        for change in (shift,tuple(-x for x in shift)):
            b=tuple(x+y for x,y in zip(a,change))
            if min(b)>=0 and sum(b)<=8 and implicit.internal(a,change):
                mask.setdefault(a,set()).add(b)
    explicit=PairReducedField(*tensors,mask)
    rng=np.random.default_rng(573)
    d1=rng.normal(size=(1,3))*.1;d2=rng.normal(size=(1,3,3))*.03;d2=(d2+d2.swapaxes(1,2))/2
    d3=np.zeros((1,3,3,3));arrays=(d1,d2,d3)
    native=NativeResonantProperty(implicit,*arrays,momentum=momentum)
    control=NativeResonantProperty(explicit,*arrays,momentum=momentum)
    independent=PairReducedProperty(implicit,*arrays,momentum=momentum)
    from matrix_trinity.signed_mode_sums import SignedModeField, SignedModeProperty
    signed_field=SignedModeField(*tensors,virtual_fermi_partition=implicit)
    signed=SignedModeProperty(signed_field,*arrays,momentum=momentum)
    n=np.array([0,0,3]);change=np.array(shift)
    assert sum(n+change)==4
    assert _internal(n,change,native.data)
    assert _internal(n+change,-change,native.data)
    assert signed_field.internal(tuple(n+change),tuple(n))
    assert signed_field.internal(tuple(n),tuple(n+change))
    # The ordinary finite-root mask omits this q=4 virtual partner.
    assert not PairReducedField(*tensors,{}).internal(tuple(n),shift)
    for a,b in (((0,0,2),(0,0,3)),((1,0,1),(0,1,1)),((0,0,0),(0,0,1))):
        values=native.moments(np.array([a]),np.array([b]))
        expected=control.moments(np.array([a]),np.array([b]))
        np.testing.assert_allclose(values,expected,atol=2e-11,rtol=2e-11)
        np.testing.assert_allclose(values[0],independent.moment(a,b),atol=2e-11,rtol=2e-11)
        np.testing.assert_allclose(values[0],signed.moment(a,b),atol=2e-11,rtol=2e-11)


def test_virtual_fermi_partition_validates_pattern_and_amplitude():
    from matrix_trinity.signed_mode_sums import SignedModeField
    tensors=(np.array([500.,700.,1200.2]),np.zeros((3,)*3),np.zeros((3,)*4),np.zeros((3,)*3),np.zeros((3,)*4))
    with pytest.raises(ValueError,match='1:2'):
        PairReducedField(*tensors,{},fermi_shifts=[(1,-1,0)])
    with pytest.raises(ValueError,match='amplitude'):
        PairReducedField(*tensors,{},fermi_numerical_zero_cm=-1.)
    field=PairReducedField(*tensors,{},fermi_shifts=[(1,1,-1)])
    assert not field.internal((0,0,3),(1,1,-1))
    signed=SignedModeField(*tensors,virtual_fermi_partition=field)
    assert not signed.internal((1,1,2),(0,0,3))
    with pytest.raises(ValueError,match='partition must match'):
        SignedModeField(tensors[0]+1.,*tensors[1:],virtual_fermi_partition=field)


def test_even_screening_measures_numerator_before_dividing_an_exact_pole(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
    from even_projector_update import even_resonance_numerators
    omega=np.array([500.,700.,500.,700.]);f3=np.zeros((4,)*3);f4=np.zeros((4,)*4)
    for p in permutations(range(4)):f4[p]=.2
    states=np.array([[1,1,0,0],[0,0,1,1]])
    field=PairReducedField(omega,f3,f4,np.zeros_like(f3),np.zeros_like(f4),{})
    arrays=(np.ones((1,4)),np.zeros((1,4,4)),np.zeros((1,4,4,4)))
    native=NativeResonantProperty(field,*arrays)
    nums=even_resonance_numerators(native,states,np.array([[0,1]]))
    np.testing.assert_allclose(nums,[[.05,.05]],atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('metric',[False,True])
@pytest.mark.parametrize('cubic_coefficient',[.8,1.6])
def test_declared_hamiltonian_profile_reaches_native_and_python_properties(metric,cubic_coefficient):
    from copy import copy
    from types import SimpleNamespace
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    from matrix_trinity.gvpt2_operator import property_fermi_partition
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,_curvilinear_basis_moments_by_order
    omega=np.array([500.,700.,1200.2]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for p in permutations(range(3)):f3[p]=cubic_coefficient
    g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    if metric:g1[0,1,2]=g1[1,0,2]=.02
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(omega/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4/CM_PER_HARTREE,
        np.diag(omega/scale),g1/scale,g2/scale,0.)
    modal=_modalize_sonic_field(field)
    states=tuple(s for s in product(range(4),repeat=3) if sum(s)<=3)
    result=SimpleNamespace(states=states,frequencies_cm=omega,blocks=(),
        diagnostics={'effective_operator_profile':dict(resonance_policy='gdv')})
    partition=property_fermi_partition(result,field,modalized=modal)
    # The original 0.8 coefficient is below the unchanged Martin criterion;
    # 1.6 selects the same channel and exercises its virtual occupations.
    expected_shifts={(1,1,-1),(-1,-1,1)} if cubic_coefficient==1.6 else set()
    assert set(map(tuple,partition['fermi_shifts']))==expected_shifts
    explicit=copy(result);explicit.virtual_fermi_shifts=partition['fermi_shifts']
    explicit.virtual_fermi_zero_cm=partition['fermi_numerical_zero_cm']
    prop=SonicPropertyDerivatives(np.array([[.1,.2,.3]]),np.zeros((1,3,3)),np.zeros((1,3,3,3)))
    native=NativeResonantProperty.from_gvpt2(result,field,prop,modalized=modal)
    control=NativeResonantProperty.from_gvpt2(explicit,field,prop,modalized=modal)
    a=(0,0,2);b=(0,0,3);pair=(np.array([a]),np.array([b]))
    expected=control.moments(*pair)
    np.testing.assert_allclose(native.moments(*pair),expected,atol=2e-11,rtol=2e-11)
    for formulas,backend in ((True,'signed_modes'),(True,'reduced'),(False,'signed_modes')):
        orders=_curvilinear_basis_moments_by_order(result,prop,1,field,initial_state=a,
            final_indices=(states.index(b),),explicit_formulas=formulas,transition_backend=backend)
        actual=np.array([v[states.index(b)] for v in orders])
        np.testing.assert_allclose(actual,expected[0],atol=2e-10,rtol=2e-10)


def test_signed_property_cache_follows_changed_virtual_partition():
    from copy import copy
    from types import SimpleNamespace
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,_curvilinear_basis_moments_by_order
    omega=np.array([500.,700.,1200.2]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for p in permutations(range(3)):f3[p]=1.6
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(omega/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4,
        np.diag(omega/scale),np.zeros_like(f3),f4,0.)
    states=tuple(s for s in product(range(4),repeat=3) if sum(s)<=3)
    selected=SimpleNamespace(states=states,frequencies_cm=omega,blocks=(),
        virtual_fermi_shifts=((1,1,-1),),virtual_fermi_zero_cm=.01)
    unselected=copy(selected);unselected.virtual_fermi_shifts=()
    prop=SonicPropertyDerivatives(np.array([[.1,.2,.3]]),np.zeros((1,3,3)),np.zeros((1,3,3,3)))
    index=states.index((0,0,3));cache={}
    def evaluate(result,storage):
        orders=_curvilinear_basis_moments_by_order(result,prop,1,field,initial_state=(0,0,2),
            final_indices=(index,),_reduced_cache=storage)
        return np.array([v[index] for v in orders])
    on=evaluate(selected,cache)
    off=evaluate(unselected,cache)
    np.testing.assert_allclose(off,evaluate(unselected,{}),atol=2e-10,rtol=2e-10)
    assert np.max(abs(on-off))>1e-5
    np.testing.assert_allclose(evaluate(selected,cache),on,atol=2e-10,rtol=2e-10)
