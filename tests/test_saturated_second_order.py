"""Exercise both directions of the rank-saturated second-order contraction."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from saturated_second_order import prepare, saturated_moments, workspace
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def test_seven_quantum_paths_keep_resonance_masks_and_normalization():
    rng = np.random.default_rng(17)
    n = np.array([[1, 0], [4, 4], [3, 0], [0, 0], [0, 0], [0, 0]])
    m = np.array([[4, 4], [1, 0], [0, 4], [7, 0], [5, 2], [2, 5]])
    # Include explicit odd masks and an even endpoint for normalization.
    masks = {(1, 0): ((2, 2), (4, 3)), (2, 2): ((1, 0),), (4, 3): ((1, 0),)}
    field = PairReducedField(np.array([199., 419.]), np.full((2,)*3, 60.),
        np.zeros((2,)*4), np.zeros((2,)*3), np.zeros((2,)*4), masks,
        fermi_shifts=((-2, 1),))
    derivatives = [rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3)]
    provider = NativeResonantProperty(field, *derivatives)
    with np.errstate(over='ignore'):
        expected = provider.moments(n, m)[:, 2]
        actual = saturated_moments(n, m, provider.data, prepare(provider.data), workspace())
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-10)


def test_overlapping_packets_keep_coherent_reduction_order():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from complete_fixed_ranked_column import contract_packet, contract_packets

    states = np.arange(6, dtype=np.int64)[:, None]
    sources = np.array([3, 5, 1, 2])
    targets = np.arange(len(states))
    priority = np.full(len(states), -1)
    priority[sources] = np.arange(len(sources))
    screen = (states.sum(1), np.empty(0, np.uint64), np.ones(1, bool), priority,
              np.ones(len(states), bool))
    ket = np.arange(len(states))*(1+.1j)
    provider = SimpleNamespace(components=1)

    def orders(_, initial, final, degrees):
        values = np.zeros((len(initial), 3, 1), complex)
        values[:, 0, 0] = (initial[:, 0]+final[:, 0])/7
        values[:, 2, 0] = (final[:, 0]-initial[:, 0])*.2j
        return values

    spans = ((0, 2), (2, 4))
    with ThreadPoolExecutor(2) as pool:
        separate = [contract_packet(lo, hi, sources, targets, states, screen, ket, provider, pool, orders)
                    for lo, hi in spans]
        together = list(contract_packets(spans, sources, targets, states, screen, ket, provider, pool, orders))
    for (first, count), (second, repeated_count) in zip(separate, together):
        assert count == repeated_count
        np.testing.assert_array_equal(first, second)


def test_screening_allowance_counts_both_orientations_of_saved_pairs():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from complete_fixed_ranked_column import contract_packets

    states = np.array([[0], [1], [2]], dtype=np.int64)
    sources = targets = np.arange(3)
    ket = np.array([2j, -3., 5j])
    screen = (states.sum(1), np.empty(0, np.uint64), np.ones(1, bool), sources,
              np.ones(3, bool))

    def orders(_, initial, final, degrees):
        values = np.zeros((len(initial), 3, 1), complex)
        return values, np.where(degrees, .01*degrees, 0.)

    with ThreadPoolExecutor(2) as pool:
        first, second = contract_packets(((0, 1), (1, 3)), sources, targets, states,
                                         screen, ket, SimpleNamespace(components=1), pool,
                                         orders, track_bounds=True)
    assert (first[1], second[1]) == (3, 3)
    assert (first[3], second[3]) == (2, 1)
    assert type(first[3]) is int and type(second[3]) is int
    np.testing.assert_allclose(first[2], [.13, .02, .04])
    np.testing.assert_allclose(second[2], [0., .05, .03])
