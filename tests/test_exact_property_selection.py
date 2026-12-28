"""Degree and parity selection is exact, including more than 64 modes."""
from types import SimpleNamespace
import numpy as np
import pytest
from exact_property_selection import ExactPropertySelection
from check_property_batch import check_property_batch


def test_degree_and_parity_quotients_match_direct_binary_reduction():
    from matrix_trinity.reduced_resonant_transitions import _gf2_reduce
    rng=np.random.default_rng(581);states=rng.integers(0,2,size=(120,94));basis=tuple(1<<k for k in range(2,94));cosets=frozenset((1,2))
    provider=SimpleNamespace(h_symmetry_basis=basis,allowed_property_cosets=cosets)
    selection=ExactPropertySelection(states,provider);pairs=rng.integers(0,len(states),size=(1000,2))
    expected=[]
    for i,j in pairs:
        distance=int(abs(states[i]-states[j]).sum());parity=int.from_bytes(np.packbits((states[i]^states[j])&1,bitorder='little').tobytes(),'little')
        expected.append(((distance%2==0 and distance>4) or (distance%2==1 and distance>7)) or _gf2_reduce(parity,basis) not in cosets)
    np.testing.assert_array_equal(selection.zeros(pairs),expected)
    assert selection.labels is not None


def test_wide_quotient_keeps_native_path_and_zero_contradictions_fail():
    states=np.zeros((3,94),int);states[1,0]=states[2,1]=3
    provider=SimpleNamespace(h_symmetry_basis=(),allowed_property_cosets=frozenset((1,)))
    selection=ExactPropertySelection(states,provider);assert selection.labels is None
    class Never:
        def moments(self,*args):raise AssertionError('A proven zero needs no contraction')
    pairs=np.array([[1,2]]);expected=np.zeros((1,3,6),complex)
    result=check_property_batch(Never(),states,pairs,expected,{},selection=selection);assert not result['failures']
    expected[0,2,0]=1e-30
    result=check_property_batch(Never(),states,pairs,expected,{},selection=selection)
    assert result['failures'][0]['reason']=='saved orders contradict exact property selection'


def test_direct_native_contractions_confirm_selected_zeros_with_metric():
    from itertools import permutations
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    rng=np.random.default_rng(811);n=3;w=np.array([1000.,1700.,2500.13])
    f3=rng.normal(size=(n,)*3)*.1;f3=sum(f3.transpose(p) for p in permutations(range(3)))/6
    f4=rng.normal(size=(n,)*4)*.1;f4=sum(f4.transpose(p) for p in permutations(range(4)))/24
    g1=np.zeros_like(f3);g1[0,0,1]=.01;g2=np.zeros_like(f4);g2[0,0,1,1]=.01
    provider=NativeResonantProperty(PairReducedField(w,f3,f4,g1,g2,{}),np.ones((2,n)),np.ones((2,n,n)),np.ones((2,n,n,n)),moment_cache_bytes=0)
    states=np.array([[3,0,0],[0,3,0],[8,0,0],[0,1,0],[0,0,9]],np.int64)
    pairs=np.array([[0,1],[2,3],[0,4]]);selection=ExactPropertySelection(states,provider)
    assert np.all(selection.zeros(pairs))
    np.testing.assert_array_equal(provider.moments(states[pairs[:,0]],states[pairs[:,1]]),0.)


@pytest.mark.parametrize('contradiction',[False,True])
def test_refresh_preserves_proven_zero_without_recomputing_it(tmp_path,contradiction):
    from refresh_property_journal import refresh_property_journal
    states=np.array([[3,0],[0,3],[1,0]],np.int64);source=tmp_path/'old';source.mkdir()
    pairs=np.array([[0,1],[0,2]]);orders=np.zeros((2,3,6),complex)
    if contradiction:orders[0,2,0]=1e-30
    np.savez(source/'part_00000000.npz',identity='old',pairs=pairs,orders=orders)
    class Provider:
        data=object();calls=0
        def moments(self,a,b):self.calls+=len(a);return np.zeros((len(a),3,6),complex)
    provider=Provider()
    if contradiction:
        with pytest.raises(ValueError,match='contradicts exact'):refresh_property_journal(provider,states,source,tmp_path/'new','old','new')
    else:
        report=refresh_property_journal(provider,states,source,tmp_path/'new','old','new')
        assert report['verified'] and report['exact_zero_pairs_this_run']==1 and provider.calls==1
