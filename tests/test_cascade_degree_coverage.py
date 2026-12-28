"""Degree zeros must preserve exact coherent moments and incremental counts."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from cascade_degree_coverage import pt2_d3_selection
from cascade_pair_inventory import CanonicalPairInventory, SparsePairCoverage, restore_pair_coverage


@pytest.mark.parametrize('seed', [13, 49, 91])
def test_degree_counts_match_independent_dense_pairs_and_resume(seed):
    rng = np.random.default_rng(seed)
    states = np.array([s for s in product(range(4), repeat=3) if sum(s) <= 3])
    # Include a higher-order state: the conservative rule must leave it alone.
    states = np.vstack((states, [4, 0, 0]))
    n = len(states)
    raw = rng.normal(size=(n, n))
    raw[rng.random((n, n)) < .65] = 0
    raw[np.arange(n), np.arange(n)] = 1
    columns = csc_matrix(raw)
    energies = rng.integers(0, 10, n).astype(float)
    sectors = rng.integers(0, 3, n)
    allowed = np.array([[True, False, True], [False, True, False], [True, False, False]])
    q = states.sum(axis=1)
    distance = abs(states[:, None, :]-states[None, :, :]).sum(axis=2)
    zeros = (q[:, None] == 3) & (q[None, :] == 3) & (distance == 6)
    dense = (~allowed[sectors[:, None], sectors[None, :]]) | zeros
    selection = pt2_d3_selection(states)
    coverage = SparsePairCoverage(sectors, allowed, selection)
    inventory = CanonicalPairInventory(columns, energies, sectors, allowed, selection)
    for source in range(n):
        np.testing.assert_array_equal(selection.zeros(np.arange(n), source), zeros[:, source])
    journal = []
    for pairs in [np.empty((0, 2), int), *np.array_split(rng.integers(0, n, (300, 2)), 5)]:
        journal.append(pairs)
        before = dense.copy()
        canonical = np.unique(np.sort(pairs, axis=1), axis=0)
        new = canonical[~before[canonical[:, 0], canonical[:, 1]]]
        assert inventory.mark_known(pairs, coverage) == len(new)
        dense[canonical[:, 0], canonical[:, 1]] = True
        dense[canonical[:, 1], canonical[:, 0]] = True
        for source in range(n):
            np.testing.assert_array_equal(coverage.known(np.arange(n), source), dense[:, source])
            targets, upper = inventory.supports(source)
            expected = sorted({tuple(sorted((int(i), int(j)))) for i in targets for j in upper
                               if not dense[i, j]})
            expected = np.asarray(expected, dtype=np.int64).reshape(-1, 2)
            assert inventory.counts[source] == len(expected)
            np.testing.assert_array_equal(coverage.missing_pairs(targets, upper), expected)
            np.testing.assert_array_equal(coverage.missing_prefix(targets, upper, 7), expected[:7])
    restored = SparsePairCoverage(sectors, allowed, selection)
    restored_inventory = CanonicalPairInventory(columns, energies, sectors, allowed, selection)
    restore_pair_coverage(restored_inventory, restored, iter(journal), maximum_pending_pairs=17)
    np.testing.assert_array_equal(restored_inventory.counts, inventory.counts)


def test_nonzero_saved_degree_zero_is_rejected():
    selection = pt2_d3_selection(np.array([[3, 0], [0, 3], [2, 1]]))
    pairs = np.array([[0, 1], [0, 2]])
    orders = np.zeros((2, 3, 2), complex)
    orders[1] = 1  # Overlapping supports are not screened.
    selection.validate_moments(pairs, orders)
    orders[0, 1, 0] = 1e-100
    with pytest.raises(ValueError, match='contradicts'):
        selection.validate_moments(pairs, orders)


@pytest.mark.parametrize('metric', [False, True])
@pytest.mark.parametrize('momentum', [False, True])
def test_degree_zeros_agree_with_independent_reduced_moments(metric, momentum):
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
    from tests.test_trinity_reduced_transition_polynomials import _case
    rng, tensors, _, _ = _case(2, metric)
    arrays = tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3))
    field = PairReducedField(*tensors, {})
    native = NativeResonantProperty(field, *arrays, momentum=momentum)
    independent = PairReducedProperty(field, *arrays, momentum=momentum)
    initial = np.array([[3, 0], [0, 3]])
    final = initial[::-1].copy()
    expected = np.array([independent.moment(tuple(i), tuple(j)) for i, j in zip(initial, final)])
    np.testing.assert_array_equal(expected, 0)
    np.testing.assert_array_equal(native.moments(initial, final), expected)


def test_coherent_resonant_rates_preserve_mixed_q3_amplitudes():
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from tests.test_trinity_reduced_transition_polynomials import _case
    from run_sparse_cascade import projected_rates
    from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
    rng, tensors, _, _ = _case(2, True)
    arrays = tuple(rng.normal(size=(6,)+(2,)*rank) for rank in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays, momentum=True)
    states = np.array([[3, 0], [2, 1], [1, 2], [0, 3]])
    pairs = np.array([(i, j) for i in range(4) for j in range(i, 4)])
    orders = native.moments(states[pairs[:, 0]], states[pairs[:, 1]])
    selection = pt2_d3_selection(states)
    selection.validate_moments(pairs, orders)
    zero = np.array([selection.zeros(np.array([j]), i)[0] for i, j in pairs])
    assert zero.sum() == 1 and np.any(orders[~zero])
    raw = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
    columns = csc_matrix(np.linalg.qr(raw)[0])
    full = SparsePairCoverage(np.zeros(4, int), np.ones((1, 1), bool))
    screened = SparsePairCoverage(np.zeros(4, int), np.ones((1, 1), bool), selection)
    full.add(pairs)
    screened.add(pairs[~zero])
    cache = {tuple(pair):order for pair, order in zip(pairs, orders)}
    sparse_cache = {tuple(pair):order for pair, order in zip(pairs[~zero], orders[~zero])}
    index = SparseMomentIndex(4)
    index.add(pairs[~zero], orders[~zero])
    energies = np.arange(4)*100.+3000.
    projection = PreparedCascadeProjection(columns, energies)
    for source in range(1, 4):
        lower, expected = projected_rates(source, columns, energies, cache, full)
        for moment_index in (None, index):
            actual_lower, actual = projected_rates(source, columns, energies, sparse_cache, screened, moment_index)
            np.testing.assert_array_equal(actual_lower, lower)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        actual_lower, actual = projected_rates(source, columns, energies, sparse_cache, screened, index, projection)
        np.testing.assert_array_equal(actual_lower, lower)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
