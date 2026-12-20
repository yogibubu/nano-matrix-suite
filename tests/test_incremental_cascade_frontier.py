"""Incremental first-hit flow must match a full DAG replay after every addition."""
import numpy as np
from matrix_trinity._cascade.cascade_frontier_only import FrontierOnlyPropagation,IncrementalFrontierPropagation


def test_incremental_flow_matches_full_replay_in_arbitrary_acquisition_order():
    rng=np.random.default_rng(3917);e=np.r_[0.,np.sort(rng.uniform(1,4000,70))]
    initial=rng.random(len(e));initial/=initial.sum()
    original=FrontierOnlyPropagation(e,initial,{})
    incremental=IncrementalFrontierPropagation(e,initial,{})
    held,_=incremental.propagate();saved=held.copy()
    for source in rng.permutation(np.arange(1,len(e))):
        lower=rng.choice(source,size=min(source,9),replace=False)
        rates=rng.random((2,len(lower)))
        if source%5==0:rates[0]=0
        if source%11==0:rates[1]=0
        for engine in (original,incremental):engine.add(int(source),lower,rates)
        expected=original.propagate();actual=incremental.propagate()
        for x,y in zip(actual,expected):np.testing.assert_allclose(x,y,atol=3e-15,rtol=3e-14)
        assert np.all(actual[0]>=0) and np.all(actual[1]>=0)
    np.testing.assert_array_equal(held,saved)
    assert not np.any(incremental.propagate()[0])


def test_restoration_replacement_dark_models_and_late_upstream_feeding():
    e=np.array([0.,100.,100.,300.,600.]);initial=np.array([0.,0.,0.,0.,1.])
    acquired={3:(np.array([1,2]),np.array([[1.,1.],[0.,0.]]))}
    old=FrontierOnlyPropagation(e,initial,acquired);new=IncrementalFrontierPropagation(e,initial,acquired)
    np.testing.assert_array_equal(new.propagate()[0],old.propagate()[0])
    for source,lower,rates in [(1,[0],[[1.],[1.]]),(4,[3],[[2.],[2.]]),(2,[0],[[1.],[0.]]),(3,[0],[[2.],[3.]])]:
        for engine in (old,new):engine.add(source,np.array(lower),np.array(rates))
        for actual,expected in zip(new.propagate(),old.propagate()):np.testing.assert_array_equal(actual,expected)
