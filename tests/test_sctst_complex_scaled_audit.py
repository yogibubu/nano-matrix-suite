"""Independent ladder audit of SCTST coefficients; no molecular propagation."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/clary_tunneling'))
from audit_hch4_sctst_core import apply_ladder, complex_scaled_corrections
from matrix_trinity.transition_state import (
    TransitionStateField, solve_transition_state_normal_form, _action_polynomial_matrices,
)


@pytest.mark.parametrize('cubic,quartic', [(0., 24.), (6., 0.), (6., 24.)])
@pytest.mark.parametrize('resonance_index', [0, 1, 3])
def test_scalar_saddle_bilinear_corrections(cubic, quartic, resonance_index):
    field = TransitionStateField([-10.], np.full((1,) * 3, cubic), np.full((1,) * 4, quartic))
    harmonic, fourth, second = complex_scaled_corrections(field, [resonance_index])
    j = resonance_index + .5
    np.testing.assert_allclose(harmonic, -10j * j, atol=1e-12)
    np.testing.assert_allclose(fourth, -(quartic / 24) * (1.5 * j*j + 3/8), atol=1e-12)
    np.testing.assert_allclose(second, -(cubic / 6)**2 / 10 * (15/4 * j*j + 7/16), atol=1e-12)


@pytest.mark.parametrize('occupation', [0, 1, 2])
def test_two_mode_potential_and_ordered_metric_against_qnf(occupation):
    cubic = np.zeros((2,) * 3)
    quartic = np.zeros((2,) * 4)
    for indices, value in [((0, 0, 0), .8), ((0, 0, 1), .7), ((0, 1, 1), 1.2), ((1, 1, 1), .9)]:
        for key in set(permutations(indices)):
            cubic[key] = value
    for indices, value in [((0, 0, 0, 0), 1.3), ((0, 0, 1, 1), .6), ((1, 1, 1, 1), .4)]:
        for key in set(permutations(indices)):
            quartic[key] = value
    g1 = np.zeros_like(cubic)
    g1[0, 0, 0] = .17
    g1[0, 1, 0] = g1[1, 0, 0] = .11
    g2 = np.zeros_like(quartic)
    g2[0, 0, 0, 0] = .13
    field = TransitionStateField([-11., 7.], cubic, quartic, g1, g2)
    nf = solve_transition_state_normal_form(field)
    a, b, c = _action_polynomial_matrices(nf, ((occupation,),), nf.polynomial)
    for nr in (0, 1, 2):
        energy = sum(complex_scaled_corrections(field, [nr, occupation]))
        action = -1j * (nr + .5)
        np.testing.assert_allclose(energy, (a + b*action + c*action**2)[0, 0], atol=3e-12)


def test_virtual_states_are_not_truncated_to_target_shell():
    values = apply_ladder([0], (('q', 0),) * 3, 0)
    assert set(values) == {(1,), (3,)}
    np.testing.assert_allclose(abs(values[(3,)]), np.sqrt(3) / 2)


def test_bad_occupations_and_degenerate_virtual_couplings_are_rejected():
    field = TransitionStateField([-10.], np.zeros((1,) * 3), np.zeros((1,) * 4))
    with pytest.raises(ValueError, match='integer'):
        complex_scaled_corrections(field, [0.5])
    cubic = np.zeros((3,) * 3)
    for indices in set(permutations((1, 1, 2))):
        cubic[indices] = 1.
    resonant = TransitionStateField([-10., 7., 14.], cubic, np.zeros((3,) * 4))
    with pytest.raises(ValueError, match='resonant block'):
        complex_scaled_corrections(resonant, [0, 2, 0])
