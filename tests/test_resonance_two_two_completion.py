"""Four-distinct resonance completion beyond a roundoff degeneracy screen."""
from itertools import product, combinations
import numpy as np
import pytest
from matrix_trinity.resonance_completion import missing_two_two_candidates


def test_two_two_candidates_match_exhaustive_catalog_with_spectators():
    states = np.array([s for s in product(range(4), repeat=4) if sum(s) <= 3])
    frequencies = np.array([496.6772391, 496.6772424, 1668.3726564, 1668.3726567])
    expected = []
    for i, j in combinations(range(len(states)), 2):
        delta = states[i]-states[j]
        if (np.count_nonzero(delta) == 4 and sorted(delta) == [-1, -1, 1, 1]
                and abs(delta @ frequencies) <= 100.):
            expected.append((i, j))
    actual = missing_two_two_candidates(states, frequencies)
    np.testing.assert_array_equal(actual, np.array(expected).reshape(-1, 2))
    assert len(actual) and len(np.unique(actual, axis=0)) == len(actual)
    # The original 1e-6 gap screen misses physically near-degenerate exchanges.
    gaps = abs((states[actual[:, 0]]-states[actual[:, 1]]) @ frequencies)
    assert np.any((gaps > 1e-6) & (gaps < 1e-5))
    # An unchanged occupied spectator is retained, including a changed mode.
    assert np.any(states[actual[:, 0]].sum(axis=1) == 3)


def test_two_two_candidates_apply_declared_window_and_validate_catalog():
    states = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    frequencies = np.array([10., 20., 21., 22.])
    assert missing_two_two_candidates(states, frequencies, window_cm=12.).shape == (0, 2)
    np.testing.assert_array_equal(missing_two_two_candidates(states, frequencies, window_cm=13.), [[0, 1]])
    with pytest.raises(ValueError, match='Duplicate'):
        missing_two_two_candidates(np.repeat(states[:1], 2, axis=0), frequencies)


def test_four_distinct_formula_matches_full_quartic_operator():
    from types import SimpleNamespace
    from four_distinct_resonance import four_distinct_direct
    from matrix_trinity.curvilinear_vpt2 import (
        _canonical_quartic_terms, _operator_terms_by_changed_modes,
        _compiled_operator_matrix_element)
    from itertools import permutations
    from math import factorial
    rng = np.random.default_rng(1907)
    for metric in (False, True):
        raw = rng.normal(size=(4,)*4)
        f4 = sum(raw.transpose(p) for p in permutations(range(4)))/factorial(4)
        g2 = rng.normal(size=(4,)*4) if metric else np.zeros((4,)*4)
        g2 = (g2+g2.swapaxes(0,1))/2
        g2 = (g2+g2.swapaxes(2,3))/2
        operator = SimpleNamespace(f4=f4, g2=g2)
        terms = _canonical_quartic_terms(f4, g2)
        index = _operator_terms_by_changed_modes(terms)
        a = np.array([1, 1, 0, 0]); b = np.array([0, 0, 1, 1])
        for spectator in (np.zeros(4, int), *np.eye(4, dtype=int)):
            initial, final = a+spectator, b+spectator
            expected = _compiled_operator_matrix_element(tuple(final), tuple(initial), terms, index)
            np.testing.assert_allclose(four_distinct_direct(operator, initial, final), expected,
                                       atol=1e-12, rtol=1e-12)


def test_near_degenerate_two_two_pole_is_transferred_to_resonant_block():
    from itertools import permutations
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
    omega = np.array([496.6772391, 496.6772424, 1668.3726564, 1668.3726567])
    f3 = np.zeros((4,)*3); f4 = np.zeros((4,)*4)
    for ix in permutations(range(4)): f4[ix] = .2
    tensors = (omega, f3, f4, np.zeros_like(f3), np.zeros_like(f4))
    d1 = np.array([[0., 0., 0., 1.]])
    arrays = (d1, np.zeros((1,4,4)), np.zeros((1,4,4,4)))
    left = (0,1,1,0); right = (1,0,0,1)
    initial = np.array([[1,0,0,0]]); final = np.array([left])
    old = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    before = old.moments(initial, final)
    assert abs(before[0,2,0]) > 1000.
    mask = {left: (right,), right: (left,)}
    corrected = NativeResonantProperty(PairReducedField(*tensors, mask), *arrays)
    after = corrected.moments(initial, final)
    independent = PairReducedProperty(PairReducedField(*tensors, mask), *arrays)
    np.testing.assert_allclose(after[0], independent.moment(tuple(initial[0]), left), atol=1e-12)
    np.testing.assert_array_equal(after[:,:2], before[:,:2])
    # The finite counter-rotating quartic pathway remains in PT2.
    assert abs(after[0,2,0]) < 1e-3
    # Coupling is retained in the Hamiltonian, giving finite normalized mixing.
    h = np.array([[np.dot(left, omega), .05], [.05, np.dot(right, omega)]])
    energies, coefficients = np.linalg.eigh(h)
    np.testing.assert_allclose(coefficients.T@coefficients, np.eye(2), atol=1e-12)
    assert .49 < abs(coefficients[0,0])**2 < .51


def test_sparse_even_update_matches_fresh_orders_with_cubic_and_metric():
    from itertools import permutations
    from math import factorial
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from even_projector_update import even_projector_update
    rng = np.random.default_rng(414)
    omega = np.array([910., 1100., 1500., 1700.])
    def symmetric(rank):
        raw = rng.normal(size=(4,)*rank)*.1
        return sum(raw.transpose(p) for p in permutations(range(rank)))/factorial(rank)
    f3, f4 = symmetric(3), symmetric(4)
    g1 = rng.normal(size=(4,)*3)*.01; g1 = (g1+g1.swapaxes(0,1))/2
    g2 = rng.normal(size=(4,)*4)*.01; g2 = (g2+g2.swapaxes(0,1))/2; g2 = (g2+g2.swapaxes(2,3))/2
    tensors = (omega, f3, f4, g1, g2)
    arrays = tuple(rng.normal(size=(2,)+(4,)*rank)*.1 for rank in (1,2,3))
    arrays = (arrays[0], (arrays[1]+arrays[1].swapaxes(1,2))/2,
              sum(arrays[2].transpose((0,)+tuple(i+1 for i in p)) for p in permutations(range(3)))/6)
    states = np.array([s for s in product(range(3), repeat=4) if sum(s) <= 2])
    left, right = (1,1,0,0), (0,0,1,1)
    lookup = {tuple(s):i for i,s in enumerate(states)}; pairs = np.array([[lookup[left],lookup[right]]])
    old = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    new = NativeResonantProperty(PairReducedField(*tensors, {left:(right,),right:(left,)}), *arrays)
    correction, _ = even_projector_update(old, states, pairs, arrays[0])
    for initial in ((0,0,0,0), (1,0,0,0), (0,0,1,0), left):
        i = lookup[initial]; initials = np.repeat([initial], len(states), axis=0)
        before = old.moments(initials, states); after = new.moments(initials, states)
        np.testing.assert_array_equal(after[:,:2], before[:,:2])
        delta = np.column_stack([d[:,i].toarray().ravel() for d in correction])
        np.testing.assert_allclose(after[:,2]-before[:,2], delta, atol=2e-12, rtol=2e-12)


def test_mixing_selection_retains_strong_subthreshold_couplings():
    from matrix_trinity.resonance_completion import select_mixing_edges
    states = np.eye(4, dtype=int); frequencies = np.array([100., 100.000003, 110., 120.])
    edges = np.array([[0,1,.005], [0,2,.5], [0,3,3.], [1,2,0.]])
    selected = select_mixing_edges(states, frequencies, edges, minimum_mixing=.1)
    np.testing.assert_array_equal(selected, edges[[0,2]])
    # This amplitude criterion corresponds to <1% two-state admixture below it.
    h = np.array([[0.,.1],[.1,1.]])
    _, c = np.linalg.eigh(h)
    assert abs(c[1,0])**2 < .01
    with pytest.raises(ValueError):
        select_mixing_edges(states, frequencies, [[0,.5,1]], minimum_mixing=.1)


def test_general_two_two_candidates_include_repeated_indices_and_spectators():
    states = np.array([s for s in product(range(4), repeat=4) if sum(s) <= 3])
    frequencies = np.array([384.7279645,384.7279662,1246.2341438,1246.2341451])
    expected = []
    for i,j in combinations(range(len(states)),2):
        d = states[i]-states[j]
        if (d[d>0].sum()==2 and -d[d<0].sum()==2
                and abs(d@frequencies)<=.1):expected.append((i,j))
    actual=missing_two_two_candidates(states,frequencies,window_cm=.1,four_distinct_only=False)
    np.testing.assert_array_equal(actual,np.array(expected).reshape(-1,2))
    assert np.any(np.max(abs(states[actual[:,0]]-states[actual[:,1]]),axis=1)==2)


def test_real_and_complex_block_completion_agree_without_changing_old_entries():
    from matrix_trinity.resonance_completion import merge_reference_blocks
    class Reference(dict):
        @property
        def files(self):return list(self)
    states=np.eye(4,dtype=int)
    original=Reference(states=states,frequencies_cm=np.array([10.,11.,12.,13.]),
        energies_cm=np.array([10.,11.,12.,13.]),deperturbed_cm=np.array([10.,11.,12.,13.]),
        zero_point_cm=np.array(23.),block_count=np.array(0))
    edges=[(0,1,.03),(1,2,.1),(2,3,.02)]
    fast,_,_=merge_reference_blocks(original,edges,prefer_real=True)
    control,_,_=merge_reference_blocks(original,edges,prefer_real=False)
    np.testing.assert_allclose(fast['energies_cm'],control['energies_cm'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(fast['c_0'],control['c_0'],atol=1e-12,rtol=1e-12)
    complex_edges=[(0,1,.03j),(1,2,.1),(2,3,.02)]
    result,report,_=merge_reference_blocks(original,complex_edges)
    assert report['maximum_eigenproblem_residual_cm']<1e-10
    assert np.max(abs(result['h_0'].imag))>.01


def test_native_dd_lookup_matches_complete_operator_for_repeated_indices():
    from tests.test_trinity_reduced_transition_polynomials import _case
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
    from native_dd_coupling import supplied_dd_coupling
    for metric in (False,True):
        _,tensors,field,_=_case(3,metric)
        op=GVPT2EffectiveOperator(field,resonance_policy='gdv')
        arrays=tuple(np.zeros((1,)+(3,)*rank) for rank in (1,2,3))
        native=NativeResonantProperty(PairReducedField(*tensors,{}),*arrays)
        for a,b,kind in (((2,0,0),(0,2,0),'2-2'),
                         ((2,0,1),(0,2,1),'2-2'),
                         ((2,0,0),(0,1,1),'2-2'),
                         ((1,0,0),(0,1,0),'1-1'),
                         ((1,0,0),(0,3,0),'1-3')):
            np.testing.assert_allclose(supplied_dd_coupling(op,native,a,b,kind),
                op.dd_coupling(a,b,kind),atol=1e-10,rtol=1e-10)


def test_property_selection_uses_directed_coefficients_and_keeps_zero_projectors():
    from matrix_trinity.resonance_completion import select_property_edges
    states=np.array([[2,0,0],[0,2,0],[0,0,2]])
    frequencies=np.array([100.,100.000003,110.])
    edges=np.array([[0,1,0.],[0,2,.005],[1,2,30.]])
    numerators=np.array([[.001,-.001],[.001,.001],[.001,.001]])
    selected,decisions=select_property_edges(states,frequencies,edges,numerators)
    np.testing.assert_array_equal(selected,edges[[0,2]])
    assert decisions[0]['coefficient_selected'] and not decisions[0]['energy_selected']
    assert decisions[2]['energy_selected']
    assert decisions[1]['decision']!='accepted'
