from itertools import combinations_with_replacement, permutations

import numpy as np
import pytest

from matrix_trinity.resonance_migration import even_mask_transition_keys, pairs_in_transition_keys


def test_support_covers_full_native_mask_difference():
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    states = np.array([np.bincount(m, minlength=4) for q in range(4)
        for m in combinations_with_replacement(range(4), q)])
    lookup = {tuple(s): i for i, s in enumerate(states)}
    edges = np.array([(lookup[(0, 0, 0, 1)], lookup[(1, 1, 1, 0)]),
        (lookup[(1, 1, 0, 0)], lookup[(0, 0, 1, 1)])])
    rng = np.random.default_rng(20261031)
    f3 = np.zeros((4,)*3)
    for modes in combinations_with_replacement(range(4), 3):
        value = rng.normal()*3
        for p in set(permutations(modes)): f3[p] = value
    zero4 = np.zeros((4,)*4)
    tensors = (np.array([300., 407., 503., 1201.]), f3, zero4, np.zeros_like(f3), zero4)
    d1 = np.array([[.3, 0., 1e-15, .7], [0., .2, 0., 0.]])
    d2 = rng.normal(size=(2,4,4)); d2 = (d2+d2.swapaxes(1,2))/2
    d3 = np.zeros((2,4,4,4))
    mask = {}
    for i,j in edges:
        a,b = tuple(states[i]),tuple(states[j]);mask.setdefault(a,set()).add(b);mask.setdefault(b,set()).add(a)
    before = NativeResonantProperty(PairReducedField(*tensors, {}), d1,d2,d3)
    after = NativeResonantProperty(PairReducedField(*tensors, mask), d1,d2,d3)
    pairs = np.array(list(combinations_with_replacement(range(len(states)),2)))
    old = before.moments(states[pairs[:,0]],states[pairs[:,1]])
    new = after.moments(states[pairs[:,0]],states[pairs[:,1]])
    support = pairs_in_transition_keys(pairs,even_mask_transition_keys(states,edges,d1),len(states))
    np.testing.assert_array_equal(old[~support],new[~support])
    np.testing.assert_array_equal(old[:,:2],new[:,:2])
    assert np.any(abs(new[support]-old[support])>1e-8)
    assert support.sum()<len(pairs)//2


def test_even_support_rejects_odd_edges_and_handles_empty_keys():
    states=np.array([[0,0],[1,0],[0,1]])
    with pytest.raises(ValueError,match='even-parity'):
        even_mask_transition_keys(states,[[0,1]],np.ones((1,2)))
    result=pairs_in_transition_keys([[0,1],[1,2]],np.array([],np.uint64),3)
    np.testing.assert_array_equal(result,False)
