import numpy as np
import pytest

from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.occupation_diagonal import build_occupation_diagonal
from matrix_trinity.mode_blocks import VibrationalModePartition
from tests.test_trinity_reduced_transition_polynomials import _case


@pytest.mark.parametrize('metric', [False, True])
def test_occupation_diagonal_and_interblock_energy_match_exact_operator(metric):
    _, _, field, _ = _case(3, metric)
    op = GVPT2EffectiveOperator(field, resonance_policy='gdv')
    checks = np.array([[3, 0, 0], [1, 1, 1], [0, 2, 1], [2, 1, 0]])
    model = build_occupation_diagonal(op, validation_states=checks)
    states = np.array([[2, 0, 1], [1, 0, 3], [0, 0, 0]])
    exact = np.array([op.diagonal(tuple(s)) - model.origin_cm for s in states])
    np.testing.assert_allclose(model.energies(states), exact, atol=1e-10)
    partition = VibrationalModePartition(3, ((0, 1),), diagonal_modes=(2,))
    local = []
    for s in states:
        a, b = s.copy(), s.copy()
        a[2] = 0
        b[:2] = 0
        local.append(op.diagonal(tuple(a)) + op.diagonal(tuple(b)) - 2 * model.origin_cm)
    np.testing.assert_allclose(model.interblock_energies(states, partition), exact - local, atol=1e-10)
    with pytest.raises(ValueError, match='integer occupation'):
        model.energies(states.astype(float))


def test_nonpolynomial_diagonal_is_rejected():
    class NonPolynomial:
        frequencies = np.ones(2)

        def diagonal(self, state):
            return sum(state) ** 3

    with pytest.raises(ValueError, match='fails independent validation'):
        build_occupation_diagonal(NonPolynomial(), validation_states=np.array([[3, 0]]))
    with pytest.raises(ValueError, match='above degree two'):
        build_occupation_diagonal(NonPolynomial(), validation_states=np.array([[1, 1]]))


def test_interblock_diagonal_is_contracted_through_mixed_local_columns():
    from itertools import permutations
    from matrix_trinity.mode_blocks import _modal_field
    from matrix_trinity.effective_mode_blocks import solve_vacuum_dressed_mode_blocks
    f3 = np.zeros((3,) * 3)
    for indices in set(permutations((0, 0, 1))):
        f3[indices] = 60.
    f4 = np.zeros((3,) * 4)
    for mode, value in ((0, 8.), (1, 20.)):
        for indices in set(permutations((mode, mode, 2, 2))):
            f4[indices] = value
    field = _modal_field(np.array([1000., 2000., 3000.]),
        (f3, f4, np.zeros((3,) * 3), np.zeros((3,) * 4)), 'complete')
    op = GVPT2EffectiveOperator(field, resonance_policy='gdv')
    diagonal = build_occupation_diagonal(op, validation_states=np.array([[2, 0, 1], [0, 1, 2]]))
    partition = VibrationalModePartition(3, ((0, 1),), diagonal_modes=(2,))
    bases = (((0, 0), (1, 0), (0, 1), (2, 0)), ((0,), (1,)))
    model = solve_vacuum_dressed_mode_blocks(field, partition, coordinate_id='same',
        candidate_states_per_block=bases, solver_options={'resonance_policy':'gdv'})
    initial = np.array([[2, 1], [2, 1], [3, 1]])
    final = np.array([[2, 1], [3, 1], [2, 1]])
    actual = diagonal.interblock_matrix_elements(model, initial, final)
    assert abs(actual[1]) > .1  # The diagonal primitive operator becomes mixed in this polyad.
    np.testing.assert_allclose(actual[1], actual[2].conjugate(), atol=1e-12)
    for row, (a, b) in enumerate(zip(initial, final)):
        sa, ca = model.bare_column(a)
        sb, cb = model.bare_column(b)
        expected = 0j
        for x, cx in zip(sa, ca):
            for y, cy in zip(sb, cb):
                if np.array_equal(x, y):
                    first, second = x.copy(), x.copy()
                    first[2] = 0
                    second[:2] = 0
                    value = op.diagonal(tuple(x)) - op.diagonal(tuple(first)) - op.diagonal(tuple(second)) + diagonal.origin_cm
                    expected += cx * cy.conjugate() * value
        np.testing.assert_allclose(actual[row], expected, atol=1e-10)
