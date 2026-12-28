from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from compare_uv_conditional_polyads import importance_distribution,cold_packet_bias


def test_radiative_proposal_restores_target_expectations_without_clipping():
    target=np.array([.2,.3,0.,.5]);bias=np.array([2.,4.,3.,.1])
    proposal,weight=importance_distribution(target,bias)
    for observable in (np.ones(4),np.array([1.,-3.,1000.,7.]),np.array([0.,1.,0.,0.])):
        np.testing.assert_allclose(proposal@(weight*observable),target@observable,atol=1e-14)
    assert proposal[3]>0 and weight[3]>1
    assert proposal[2]==0


def test_defensive_proposal_cannot_drop_target_states():
    with pytest.raises(ValueError,match='positive'):
        importance_distribution([.5,.5],[1.,0.])


def test_cold_packet_proposal_preserves_support_and_is_scale_invariant(tmp_path):
    from types import SimpleNamespace
    result=SimpleNamespace(states=((0,0),(0,1),(2,0)),frequencies_cm=np.array([1500.,3000.]),
        blocks=(dict(indices=[1,2],hamiltonian_cm=np.array([[2900.,20.],[20.,2950.]])),))
    gaps=np.array([2890.,2960.]);path=tmp_path/'cold.npz'
    np.savez(path,gaps_cm=gaps,power_relative=np.array([gaps**4,gaps**4]))
    s=np.array([[0,0],[1,1],[2,3]]);L=np.array([1500.,3000.]);X=np.diag([-10.,-20.])
    bias=cold_packet_bias(s,L,X,10000.,result,path)
    assert np.all(np.isfinite(bias)) and np.all(bias>0)
    p,_=importance_distribution([.2,.3,.5],bias)
    np.savez(path,gaps_cm=gaps,power_relative=np.array([7*gaps**4,7*gaps**4]))
    other=cold_packet_bias(s,L,X,10000.,result,path)
    q,_=importance_distribution([.2,.3,.5],other)
    np.testing.assert_allclose(p,q,rtol=2e-14)


def test_stratified_weights_preserve_stratum_mass():
    from compare_uv_conditional_polyads import stratified_draw
    target=np.array([.1,.2,.3,.4]);proposal=np.array([.2,.4,.3/7,.4/7])
    groups=np.array([[0,0],[0,0],[1,1],[1,1]])
    chosen,weight,labels=stratified_draw(target,proposal,groups,12,np.random.default_rng(4))
    assert len(chosen)==12
    for g,mass in [(0,.3),(1,.7)]:
        np.testing.assert_allclose(weight[labels==g].sum()/12,mass)
        assert np.count_nonzero(labels==g)>=2
    with pytest.raises(ValueError,match='two samples'):
        stratified_draw(target,proposal,groups,3,np.random.default_rng(4))
