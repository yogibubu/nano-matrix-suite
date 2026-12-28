"""Archive-level comparisons retain every saved-order consistency check."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from verify_sparse_cascade import _restore_order_batch


def original(cache,pairs,orders,known):
    new=[]
    for offset,((i,j),order,keep) in enumerate(zip(pairs,orders,np.any(orders,axis=(1,2)))):
        pair=int(i),int(j)
        if pair in cache:np.testing.assert_array_equal(cache[pair],order)
        elif known[offset]:np.testing.assert_array_equal(order,0.)
        elif keep:cache[pair]=order.copy();new.append(offset)
    return new


@pytest.mark.parametrize('seed',range(4))
def test_batched_orders_equal_individual_checks_for_complex_journals(seed):
    rng=np.random.default_rng(seed)
    pairs=np.array([(i,j) for i in range(10) for j in range(i,10)])
    orders=rng.normal(size=(len(pairs),3,6))+1j*rng.normal(size=(len(pairs),3,6))
    orders[::4]=0
    known=np.zeros(len(pairs),bool);known[::8]=True
    for function in (original,_restore_order_batch):
        cache={tuple(p):v.copy() for p,v in zip(pairs[1::3],orders[1::3])}
        result=function(cache,pairs,orders,known)
        if function is original:expected=result;reference=cache
        else:
            assert result==expected
            assert cache.keys()==reference.keys()
            for key in cache:np.testing.assert_array_equal(cache[key],reference[key])
    orders[:]=0
    assert np.any(cache[tuple(pairs[2])]!=0)  # Newly stored values own their data.


@pytest.mark.parametrize('value',[1.,1j,np.nan,np.inf])
def test_changed_phase_or_known_zero_is_rejected(value):
    pairs=np.array([[0,1],[1,2]])
    orders=np.zeros((2,3,6),complex)
    for cached in (True,False):
        for function in (original,_restore_order_batch):
            cache={(0,1):orders[0].copy()} if cached else {}
            known=np.array([not cached,False])
            bad=orders.copy();bad[0,1,2]=value
            with pytest.raises(AssertionError):function(cache,pairs,bad,known)


def test_empty_and_matching_nan_orders_keep_original_comparison_semantics():
    assert _restore_order_batch({},np.empty((0,2),int),np.empty((0,3,6),complex),np.empty(0,bool))==[]
    pairs=np.array([[0,1],[0,2]])
    orders=np.zeros((2,3,6),complex);orders[0,0,0]=complex(np.nan,2.)
    for function in (original,_restore_order_batch):
        cache={(0,1):orders[0].copy()}
        assert function(cache,pairs,orders,np.array([False,True]))==[]
