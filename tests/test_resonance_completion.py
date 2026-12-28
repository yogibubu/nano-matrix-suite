from itertools import combinations_with_replacement, permutations
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_trinity.resonance_completion import degenerate_quartic_candidates, merge_reference_blocks
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty


def test_degenerate_quartic_repair_keeps_diagonal_and_resolves_property_pole(tmp_path):
    w = np.array([800., 800.+4e-7, 1000., 1000.+9e-7])
    states = [tuple(np.zeros(4, int))]
    for q in (1, 2):
        for modes in combinations_with_replacement(range(4), q):
            states.append(tuple(np.bincount(modes, minlength=4)))
    states = np.array(states); lookup = {tuple(s): i for i, s in enumerate(states)}
    energies = states @ w
    original = tmp_path/'reference.npz'
    np.savez(original, states=states, frequencies_cm=w, deperturbed_cm=energies,
             energies_cm=energies, zero_point_cm=w.sum()/2, block_count=0, identity='before')
    candidates = degenerate_quartic_candidates(states, w)
    a, b = lookup[(1, 0, 1, 0)], lookup[(0, 1, 0, 1)]
    assert abs(energies[a]-energies[b]) > 1e-6
    assert tuple(sorted((a, b))) in set(map(tuple, candidates))
    # The supplied q0*q1*q2*q3 potential has matrix element F0123/4.
    edges = [(int(i), int(j), .25) for i, j in candidates]
    with np.load(original) as reference:
        updated, report, accepted = merge_reference_blocks(reference, edges)
    assert report['diagonal_recomputed_states'] == 0
    np.testing.assert_array_equal(updated['deperturbed_cm'], energies)
    for k in range(int(updated['block_count'])):
        ix = updated[f'indices_{k}']; h = updated[f'h_{k}']
        np.testing.assert_array_equal(h.diagonal(), energies[ix])
        np.testing.assert_allclose(np.sort(updated['energies_cm'][ix]), np.linalg.eigvalsh(h), atol=1e-11)
    f3 = np.zeros((4,)*3); f4 = np.zeros((4,)*4)
    for indices in permutations(range(4)):
        f4[indices] = 1.
    tensors = (w, f3, f4, np.zeros_like(f3), np.zeros_like(f4))
    first = np.ones((1, 4)); second = np.zeros((1, 4, 4)); third = np.zeros((1, 4, 4, 4))
    initial = np.array([[0, 1, 0, 0]]); final = np.array([[1, 0, 1, 0]])
    # Use a sub-tolerance splitting for the direct pole reproduction.
    pole_w = np.array([800., 800.+4e-8, 1000., 1000.+9e-8])
    tensors = (pole_w, *tensors[1:])
    with pytest.raises(ValueError, match='unresolved native'):
        NativeResonantProperty(PairReducedField(*tensors, {}), first, second, third).moments(initial, final)
    result = SimpleNamespace(states=tuple(map(tuple, states)), blocks=tuple(
        dict(indices=updated[f'indices_{k}'], hamiltonian_cm=updated[f'h_{k}'])
        for k in range(int(updated['block_count']))))
    mask = _direct_polyad_exclusions(result)
    native = NativeResonantProperty(PairReducedField(*tensors, mask), first, second, third)
    actual = native.moments(initial, final)[0]
    independent = PairReducedProperty(PairReducedField(*tensors, mask), first, second, third)
    expected = independent.moment(tuple(initial[0]), tuple(final[0]))
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    assert np.all(np.isfinite(actual))
    repaired = tmp_path/'repaired.npz'; np.savez(repaired, **updated)
    with np.load(repaired) as reference:
        again, repeated, _ = merge_reference_blocks(reference, edges)
    assert repeated['added_edges'] == 0
    np.testing.assert_array_equal(again['energies_cm'], updated['energies_cm'])


def test_explicit_degenerate_projector_keeps_zero_edges_without_polyad_closure():
    states = ((0, 0), (1, 0), (0, 1), (2, 0))
    result = SimpleNamespace(states=states, direct_resonance_states=((states[1], states[2]),),
        blocks=(dict(indices=np.array([2, 3]), hamiltonian_cm=np.array([[1., .1], [.1, 2.]])),))
    mask = _direct_polyad_exclusions(result)
    assert states[2] in mask[states[1]] and states[1] in mask[states[2]]
    assert states[3] not in mask[states[1]]


def test_second_order_projector_includes_degenerate_six_quantum_zero_edges():
    w = np.array([100., 100.+1e-7, 200., 200.+1e-7, 300., 300.+1e-7])
    states = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 2, 0]])
    projected = set(map(tuple, degenerate_quartic_candidates(states, w, quartic_only=False)))
    assert (0, 1) in projected
    assert (0, 2) not in projected  # Odd first-order resonance policy is unchanged.
    assert len(degenerate_quartic_candidates(states, w)) == 0
