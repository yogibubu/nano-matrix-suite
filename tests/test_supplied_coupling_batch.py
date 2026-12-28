"""Batched frame validation preserves independent Hamiltonian couplings."""
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pytest


def test_batch_matches_independent_hamiltonian_with_metric_and_all_contact_kinds():
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
    from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from spectator_effective_operator import SpectatorEffectiveOperator
    from native_dd_coupling import supplied_coupling_batch
    rng=np.random.default_rng(819);w=np.array([900.,1500.,2700.03]);n=3
    f3=rng.normal(size=(n,)*3);f3=sum(f3.transpose(p) for p in permutations(range(3)))/6
    f4=rng.normal(size=(n,)*4);f4=sum(f4.transpose(p) for p in permutations(range(4)))/24
    g1=rng.normal(size=(n,)*3)*.01;g1=(g1+g1.swapaxes(0,1))/2
    g2=rng.normal(size=(n,)*4)*.01;g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4/CM_PER_HARTREE,np.diag(w/scale),g1/scale,g2/scale,0.,quartic_coverage='complete')
    modal=_modalize_sonic_field(field);operator=SpectatorEffectiveOperator(field,workspace={'modalized':modal})
    direct=GVPT2EffectiveOperator(field,workspace={'modalized':modal})
    provider=NativeResonantProperty(PairReducedField(w,f3,f4,g1,g2,{}),np.zeros((1,n)),np.zeros((1,n,n)),np.zeros((1,n,n,n)))
    states=np.array([(1,0,0),(0,1,0),(2,0,0),(0,2,0),(3,0,0),(0,0,1),(1,1,0)])
    pairs=np.array([(0,1),(2,3),(4,5),(6,5)]);kinds=('1-1','2-2','1-3','1-2')
    expected=[direct.dd_coupling(tuple(states[i]),tuple(states[j]),kind) for (i,j),kind in zip(pairs[:3],kinds[:3])]
    expected.append(_field_value(0,states[6],states[5]-states[6],provider.data,np.zeros(1,np.int64),1000000000,provider._field_cache()).real)
    with ThreadPoolExecutor(max_workers=2) as pool:actual=supplied_coupling_batch(operator,provider,states,pairs,kinds,executor=pool)
    np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=2e-10)


def test_different_modal_frames_cannot_enter_batch():
    from native_dd_coupling import supplied_coupling_batch
    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(AssertionError):
            supplied_coupling_batch(SimpleNamespace(frequencies=np.array([1000.])),SimpleNamespace(data=SimpleNamespace(omega=np.array([1001.]))),np.array([[0],[1]]),np.array([[0,1]]),('1-1',),executor=pool)
