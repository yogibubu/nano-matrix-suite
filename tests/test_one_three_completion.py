"""Whole-catalog 1:3 completion, including occupied spectators."""
from itertools import combinations_with_replacement, combinations

import numpy as np
import pytest

from matrix_trinity.resonance_completion import missing_one_three_candidates
from matrix_trinity.curvilinear_vpt2 import _resonance_kind


def test_repeated_one_three_and_one_one_match_exhaustive_pairs():
    from itertools import product
    from matrix_trinity.resonance_completion import missing_one_one_candidates
    states=np.array([s for s in product(range(5),repeat=4) if sum(s)<=4])
    w=np.array([625.923999785,1289.5114289085,3204.8440567332,3204.901])
    expected13=set();expected11=set()
    for i,j in combinations(range(len(states)),2):
        delta=states[j]-states[i]
        left=int(np.maximum(delta,0).sum());right=int(np.maximum(-delta,0).sum())
        if abs(delta@w)>100:continue
        if {left,right}=={1,3}:expected13.add((i,j))
        if left==right==1:expected11.add((i,j))
    assert set(map(tuple,missing_one_three_candidates(states,w,window_cm=100,four_distinct_only=False)))==expected13
    assert expected13
    assert expected11
    assert not len(missing_one_three_candidates(states,w,window_cm=100))
    assert set(map(tuple,missing_one_one_candidates(states,w,window_cm=100)))==expected11


def test_even_candidate_support_is_bounded_by_the_second_order_operator_degree():
    from matrix_trinity.resonance_completion import degenerate_quartic_candidates
    states=np.array([[4,0],[0,4],[3,0],[0,3]])
    found=set(map(tuple,degenerate_quartic_candidates(states,np.array([500.,500.001]),
                                                    tolerance_cm=.1,quartic_only=False)))
    assert (0,1) not in found  # Degree eight is identically absent at PT2.
    assert (2,3) in found


def test_candidates_match_exhaustive_search_with_spectators():
    w = np.array([300., 400., 500., 1200.1])
    states = np.array([np.bincount(modes, minlength=4)
        for q in range(5) for modes in combinations_with_replacement(range(4), q)])
    actual = set(map(tuple, missing_one_three_candidates(states, w, window_cm=.2)))
    expected = set()
    for i, j in combinations(range(len(states)), 2):
        delta = states[i]-states[j]
        if (np.count_nonzero(delta) == 4 and np.abs(delta).sum() == 4
                and _resonance_kind(tuple(states[i]), tuple(states[j])) == '1-3'
                and abs(delta @ w) <= .2):
            expected.add((i, j))
    assert actual == expected
    assert len(actual) == 5  # Vacuum spectators and each possible one-quantum spectator.
    assert not len(missing_one_three_candidates(states, w, window_cm=.05))


def test_candidates_validate_input_and_empty_result():
    assert missing_one_three_candidates(np.zeros((1, 4), int), np.ones(4)).shape == (0, 2)
    with pytest.raises(ValueError):
        missing_one_three_candidates(np.zeros((2, 4), int), np.ones(4))
    with pytest.raises(ValueError):
        missing_one_three_candidates(np.zeros((1, 4), int), np.ones(4), window_cm=-1)


def test_one_three_mask_removes_cubic_pole_and_keeps_coherent_rotation():
    from itertools import permutations
    from types import SimpleNamespace
    from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
    w = np.array([300., 400., 500., 1200.1])
    f3 = np.zeros((4,)*3); zero4 = np.zeros((4,)*4)
    for indices, value in (((3, 0, 0), 30.), ((0, 1, 2), 20.)):
        for permutation in set(permutations(indices)):
            f3[permutation] = value
    states = ((0, 0, 0, 0), (0, 0, 0, 1), (1, 1, 1, 0))
    d1 = np.array([[0., 0., 0., 1.]])
    d2 = np.zeros((1, 4, 4)); d3 = np.zeros((1, 4, 4, 4))
    tensors = (w, f3, zero4, np.zeros_like(f3), zero4)
    unmasked = NativeResonantProperty(PairReducedField(*tensors, {}), d1, d2, d3)
    before = unmasked.moments(np.array([states[0]]), np.array([states[2]]))
    result = SimpleNamespace(states=states, blocks=(),
        direct_resonance_states=((states[1], states[2]),))
    mask = _direct_polyad_exclusions(result)
    field = PairReducedField(*tensors, mask)
    native = NativeResonantProperty(field, d1, d2, d3)
    after = native.moments(np.array([states[0]]), np.array([states[2]]))
    independent = PairReducedProperty(field, d1, d2, d3)
    np.testing.assert_allclose(after[0], independent.moment(states[0], states[2]), atol=2e-12)
    assert np.linalg.norm(after) < .01*np.linalg.norm(before)
    moments = native.moments(np.array([states[0], states[0]]), np.array(states[1:])).sum(axis=1)
    # Reintroduce the finite coupling variationally; both endpoint moments rotate.
    _, c = np.linalg.eigh(np.array([[1200., .2], [.2, 1120.]]))
    rotated = c.T @ moments
    np.testing.assert_allclose(np.sum(abs(rotated)**2), np.sum(abs(moments)**2), atol=2e-12)
