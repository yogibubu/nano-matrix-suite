"""Canonical journal scans against the original dictionary contraction."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from cascade_journal_projection import JournalMomentProjection
from cascade_moment_index import SparseMomentIndex


@pytest.mark.parametrize('seed', [7, 43, 103])
@pytest.mark.parametrize('batch_size', [1, 19, 300])
def test_independent_contraction_preserves_order_phases_and_cancellation(seed, batch_size):
    rng = np.random.default_rng(seed)
    n = 29
    pairs = np.array([(a, b) for a in range(n) for b in range(a, n)
                      if rng.random() < .6])
    rng.shuffle(pairs)
    orders = rng.normal(size=(len(pairs), 3, 6))+1j*rng.normal(size=(len(pairs), 3, 6))
    orders[::7, 2] = -(orders[::7, 0]+orders[::7, 1])
    journal = JournalMomentProjection(n)
    for k in range(0, len(pairs), batch_size):
        journal.add(pairs[k:k+batch_size], orders[k:k+batch_size])
    cache = {tuple(pair): value for pair, value in zip(pairs, orders)}
    for count in (0, 1, 13, n):
        ids = rng.permutation(n)[:count]
        coefficients = rng.normal(size=count)+1j*rng.normal(size=count)
        expected = np.zeros((n, 6), complex)
        for j, coefficient in zip(ids, coefficients):
            for i in range(n):
                value = cache.get((min(i, j), max(i, j)))
                if value is not None:
                    moment = value.sum(axis=0)
                    expected[i] += coefficient*(moment.conjugate() if i <= j else moment)
        np.testing.assert_array_equal(journal.contract(ids, coefficients), expected)


def test_empty_and_invalid_journal_inputs():
    journal = JournalMomentProjection(4)
    journal.add(np.empty((0, 2), int), np.empty((0, 3, 6), complex))
    np.testing.assert_array_equal(journal.contract([1], [2j]), np.zeros((4, 6)))
    with pytest.raises(ValueError, match='Canonical'):
        journal.add([[2, 1]], np.zeros((1, 3, 6)))
    with pytest.raises(ValueError, match='Six-component'):
        journal.add([[0, 1]], np.zeros((1, 3, 3)))
    with pytest.raises(ValueError, match='Unique source'):
        journal.contract([1, 1], [1, 1])
    with pytest.raises(ValueError, match='outside catalog'):
        journal.contract([4], [1])


def test_compaction_retains_complex_contractions_and_accepts_new_batches():
    rng = np.random.default_rng(246)
    n = 23
    pairs = np.array([(i, j) for i in range(n) for j in range(i, n)])
    rng.shuffle(pairs)
    orders = rng.normal(size=(len(pairs), 3, 6))+1j*rng.normal(size=(len(pairs), 3, 6))
    index = SparseMomentIndex(n)
    journal = JournalMomentProjection(n)
    cut = len(pairs)//2
    for k in range(0, cut, 7):
        index.add(pairs[k:min(k+7, cut)], orders[k:min(k+7, cut)])
    ids = rng.permutation(n)
    coefficients = rng.normal(size=n)+1j*rng.normal(size=n)
    before = index.contract(ids, coefficients)
    index.compact()
    assert max(map(len, index.rows)) == 1
    np.testing.assert_array_equal(index.contract(ids, coefficients), before)
    index.compact()
    index.add(pairs[cut:], orders[cut:])
    journal.add(pairs, orders)
    expected = journal.contract(ids, coefficients)
    np.testing.assert_array_equal(index.contract(ids, coefficients), expected)
    index.compact()
    np.testing.assert_array_equal(index.contract(ids, coefficients), expected)
