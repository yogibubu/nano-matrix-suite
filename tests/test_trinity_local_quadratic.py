from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from matrix_trinity import (
    build_local_quadratic_model,
    transition_series,
)


def _matrix(edges: tuple[tuple[int, int, float], ...], n: int) -> np.ndarray:
    matrix = np.zeros((n, n))
    for i, j, value in edges:
        matrix[i, j] = matrix[j, i] = value
    return matrix


def _four_state_polyad():
    # C mixes 0 and 1; K connects them through states 2 and 3.
    # The resulting intra-polyad K^3 coefficient is nonzero.
    return build_local_quadratic_model(
        [0, 100, 160, 200], {(0, 1): 30},
        {(0, 2): 5, (1, 3): 7, (2, 3): 4},
        frequency_tolerance_cm=0.01,
        mixing_weight_tolerance=0.0001,
    )


def test_polyad_closure_and_analytic_k3_is_already_variational() -> None:
    model = _four_state_polyad()
    assert model.polyads == ((0, 1, 2, 3),)
    assert not model.external_k_edges
    reference = np.diag([0., 100, 160, 200])
    reference[0, 1] = reference[1, 0] = 30
    k = _matrix(model.polyad_k_edges, 4)
    for root in range(4):
        series = model.coupling_series(root)
        assert abs(series.energy_cm[3]) > 1e-5
        for scale in (0.05, 0.1):
            exact = np.linalg.eigvalsh(reference + scale * k)[root]
            approx = np.polynomial.polynomial.polyval(scale, series.energy_cm)
            assert abs(approx - exact) < 2e-6
    assert model.variational_energies_cm == pytest.approx(np.linalg.eigvalsh(reference + k))
    assert model.operative_energies_cm() == pytest.approx(model.variational_energies_cm)
    assert sorted(model.operative_spectrum().root_assignment) == list(range(4))
    assert sorted(model.root_assignment) == list(range(4))
    assert all(0 <= weight <= 1 for weight in model.assignment_overlap)
    for state in range(4):
        assert model.assigned_variational_energy_cm(state) == pytest.approx(
            model.variational_energies_cm[model.root_assignment[state]]
        )


def test_overlap_assignment_is_globally_optimal() -> None:
    from matrix_trinity.local_quadratic import _maximum_overlap_assignment

    rng = np.random.default_rng(711)
    for size in range(2, 6):
        for _ in range(10):
            weights = rng.random((size, size))
            assignment = _maximum_overlap_assignment(weights)
            score = sum(weights[row, col] for row, col in enumerate(assignment))
            best = max(sum(weights[row, col] for row, col in enumerate(candidate))
                       for candidate in permutations(range(size)))
            assert score == pytest.approx(best)


def test_external_k_is_second_order_and_not_sent_to_cubic_recursion() -> None:
    model = build_local_quadratic_model(
        [0, 100, 160, 200], {(0, 1): 30},
        {(0, 2): 5, (1, 3): 7, (2, 3): 4},
    )
    assert model.polyads == ((0, 1),)
    assert not model.polyad_k_edges
    assert len(model.external_k_edges) == 3
    assert model.coupling_series(0).energy_cm[3] == pytest.approx(0.0)
    assert model.coupling_series(2).energy_cm[3] == pytest.approx(0.0)
    for block in ((0, 1), (2,), (3,)):
        self_energy = model.external_second_order_block(block)
        assert self_energy == pytest.approx(self_energy.T)
    assert np.all(np.isfinite(model.operative_energies_cm()))
    assert sorted(model.operative_spectrum().root_assignment) == list(range(4))


def test_external_self_energy_matches_exact_small_coupling_to_second_order() -> None:
    base = np.diag([0., 100, 160, 200])
    base[0, 1] = base[1, 0] = 30
    k = _matrix(((0, 2, 5.), (1, 3, 7.), (2, 3, 4.)), 4)
    for scale in (0.02, 0.04):
        model = build_local_quadratic_model(
            [0, 100, 160, 200], {(0, 1): 30},
            {(0, 2): 5*scale, (1, 3): 7*scale, (2, 3): 4*scale},
        )
        exact = np.linalg.eigvalsh(base + scale*k)
        assert np.max(abs(model.operative_energies_cm() - exact)) < 1e-5


def test_pure_harmonic_bipartite_k_has_zero_cubic_energy_even_in_polyad() -> None:
    model = build_local_quadratic_model(
        [0, 100, 160], {}, {(0, 1): 30, (0, 2): 40},
    )
    assert model.polyads == ((0, 1, 2),)
    assert all(abs(model.coupling_series(root).energy_cm[3]) < 1e-12
               for root in range(3))


def test_near_resonant_graph_is_closed_and_keeps_weak_internal_edge() -> None:
    model = build_local_quadratic_model(
        [0, 3, 6, 100], {(0, 1): 4, (1, 2): 4}, {(0, 2): 0.2},
    )
    assert model.polyads == ((0, 1, 2),)
    assert model.polyad_k_edges == ((0, 2, 0.2),)
    assert model.external_k_edges == ()
    block = np.diag([0., 3, 6])
    block[0, 1] = block[1, 0] = 4
    block[1, 2] = block[2, 1] = 4
    block[0, 2] = block[2, 0] = 0.2
    assert model.variational_energies_cm[:3] == pytest.approx(np.linalg.eigvalsh(block))


def test_cancellation_between_operators_does_not_hide_a_resonant_pair() -> None:
    model = build_local_quadratic_model(
        [0, 2], {(0, 1): 5}, {(0, 1): -5},
    )
    assert model.polyads == ((0, 1),)
    assert model.selection[0].coupling_cm == pytest.approx(0.0)
    assert model.selection[0].variational
    assert model.variational_energies_cm == pytest.approx([0, 2])


def test_exact_degeneracy_is_selected_or_explicitly_rejected_by_size_limit() -> None:
    model = build_local_quadratic_model(
        [0, 0, 100], {}, {(0, 1): 1e-5},
        numerical_zero_cm=0.0,
    )
    assert model.polyads == ((0, 1),)
    with pytest.raises(ValueError, match="max_polyad_states"):
        build_local_quadratic_model(
            [0, 0, 0], {}, {(0, 1): 1e-5, (1, 2): 1e-5},
            numerical_zero_cm=0.0, max_polyad_states=2,
        )


def test_intra_polyad_third_order_intensity_matches_variational_limit() -> None:
    model = _four_state_polyad()
    ground, excited = model.coupling_series(0), model.coupling_series(1)
    series = transition_series(
        ground, excited, ({(0, 1): 0.8, (0, 2): 0.1, (1, 3): 0.2},),
    )
    reference = np.diag([0., 100, 160, 200])
    reference[0, 1] = reference[1, 0] = 30
    k = _matrix(model.polyad_k_edges, 4)
    dipole = _matrix(((0, 1, 0.8), (0, 2, 0.1), (1, 3, 0.2)), 4)
    final_values, final_vectors = np.linalg.eigh(reference + k)
    final = model.variational_transition(
        0, 1, ({(0, 1): 0.8, (0, 2): 0.1, (1, 3): 0.2},),
    )
    expected = (final_values[1] - final_values[0]) * (
        final_vectors[:, 1] @ dipole @ final_vectors[:, 0]
    ) ** 2
    assert final.intensity == pytest.approx(expected)
    for scale in (0.025, 0.05):
        values, vectors = np.linalg.eigh(reference + scale * k)
        exact = (values[1] - values[0]) * (vectors[:, 1] @ dipole @ vectors[:, 0]) ** 2
        approx = np.polynomial.polynomial.polyval(scale, series.intensity)
        assert abs(approx - exact) < 2e-6
