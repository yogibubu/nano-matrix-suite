import itertools
import numpy as np
import pytest
from matrix_trinity.gaussian_prefix_selection import GaussianOperatorPrefixMass
from matrix_trinity.gaussian_hermite import hermite_coefficients, hermite_recurrence_plan


def source():
    m = np.array([[.13, .04j, .02], [.04j, -.11, .03], [.02, .03, .08]])
    r = np.array([.2+.05j, -.1, .15j]); c = np.array([.3+.1j, -.2j])
    h = np.array([[.04, .06j, .02], [.03j, -.02, .05]])
    return m, r, c, h


def exact():
    m, r, c, h = source()
    states = np.array(list(itertools.product(range(12), repeat=3)))
    g = hermite_coefficients(m, r, np.exp(-.6), hermite_recurrence_plan(states, 0, 10000))
    lookup = {tuple(row): value for row, value in zip(states, g)}
    amplitudes = g[:, None]*c
    for i, row in enumerate(states):
        for k in np.flatnonzero(row):
            lower = row.copy(); lower[k] -= 1
            amplitudes[i] += h[:, k]*np.sqrt(row[k])*lookup[tuple(lower)]
    return states, amplitudes


def test_prefixes_trace_all_spectators_with_interference():
    m, r, c, h = source(); rows, amplitudes = exact()
    weights = np.sum(abs(amplitudes)**2, axis=1)
    owner = GaussianOperatorPrefixMass(m, r, -.6, c, h, order=np.array([2, 0, 1]))
    assert owner.total == pytest.approx(weights.sum(), abs=1e-10)
    for prefix in [(), (0,), (1,), (0, 2), (1, 0, 2)]:
        mask = np.all(rows[:, owner.order[:len(prefix)]] == prefix, axis=1)
        assert owner.masses(np.array([prefix], int))[0] == pytest.approx(weights[mask].sum(), abs=1e-10)


def test_best_first_lines_and_tail_are_accounted():
    m, r, c, h = source(); owner = GaussianOperatorPrefixMass(m, r, -.6, c, h)
    result = owner.best_first(maximum_lines=10, maximum_nodes=500, maximum_per_mode=3)
    rows, amp = exact(); mask = np.all(rows <= 3, axis=1)
    weights = np.sum(abs(amp[mask])**2, axis=1)
    expected = np.sort(weights)[::-1][:10]
    assert result['strengths'] == pytest.approx(expected, abs=1e-12)
    assert result['mass_balance_error'] < 1e-11
    assert result['capped_tail_strength'] > 0


def test_loop_hafnian_full_complex_bank_matches_recurrence():
    pytest.importorskip('thewalrus')
    from matrix_trinity.gaussian_loop_hafnian import loop_hafnian_operator_amplitudes
    m, r, c, h = source(); rows, amp = exact()
    ids = np.flatnonzero(rows.sum(axis=1) <= 5)
    actual = loop_hafnian_operator_amplitudes(m, r, -.6, c, h, rows[ids])
    assert actual == pytest.approx(amp[ids], abs=1e-12)
