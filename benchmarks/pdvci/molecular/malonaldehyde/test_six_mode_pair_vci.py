"""Independent quadrature checks for sampled pair and channel contractions."""

from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parent))

from six_mode_pair_vci import (
    local_overlap_matrix, occupations, pair_matrix, pair_sparse_matrix,
    shifted_sine_modal_overlap,
)


def test_pair_matrix_matches_direct_product_quadrature():
    rng = np.random.default_rng(217)
    left, _ = np.linalg.qr(rng.normal(size=(7, 3)))
    right, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    potential = rng.normal(size=(7, 6))
    states = occupations(3, 2)
    integral = np.einsum(
        "xa,xb,xy,yc,yd->abcd", left, left, potential, right, right,
        optimize=True,
    )
    actual = pair_matrix(states, (0, 1), integral)
    expected = np.zeros_like(actual)
    for row, a in enumerate(states):
        for column, b in enumerate(states):
            if a[2] == b[2]:
                expected[row, column] = np.einsum(
                    "x,x,xy,y,y->", left[:, a[0]], left[:, b[0]], potential,
                    right[:, a[1]], right[:, b[1]],
                )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        pair_sparse_matrix(states, (0, 1), integral).toarray(), expected,
        rtol=0, atol=1e-13,
    )


def test_many_mode_state_enumeration_is_pruned():
    states = occupations(20, 3)
    assert states.shape == (1771, 20)
    assert np.all(states.sum(axis=1) <= 3)


def test_displaced_sine_modal_overlap_uses_physical_origins():
    nodes = 7
    one_mode = np.sqrt(2 / (nodes + 1)) * np.sin(
        np.pi * np.arange(1, nodes + 1) / (nodes + 1)
    )
    actual = shifted_sine_modal_overlap(
        one_mode[:, None], one_mode[:, None], 1.0, 0.0, 0.25,
    )[0, 0]
    expected = quad(
        lambda x: np.sin(np.pi * (x + 1) / 2)
        * np.sin(np.pi * (x - 0.25 + 1) / 2), -0.75, 1,
        epsabs=1e-12,
    )[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        shifted_sine_modal_overlap(
            one_mode[:, None], one_mode[:, None], 1.0, 0.0, 0.0,
        )[0, 0], 1.0, rtol=0, atol=1e-14,
    )


def test_modal_overlap_matches_full_grid_wavefunction_overlap():
    rng = np.random.default_rng(641)
    left = [np.linalg.qr(rng.normal(size=(5, 2)))[0] for _ in range(3)]
    right = [np.linalg.qr(rng.normal(size=(5, 2)))[0] for _ in range(3)]
    states = occupations(3, 1)
    coefficients_left = rng.normal(size=(len(states), 2))
    coefficients_right = rng.normal(size=(len(states), 2))
    actual = local_overlap_matrix(
        left, right, coefficients_left, coefficients_right, states,
    )
    product_left = np.stack([
        np.kron(np.kron(left[0][:, s[0]], left[1][:, s[1]]), left[2][:, s[2]])
        for s in states
    ], axis=1)
    product_right = np.stack([
        np.kron(np.kron(right[0][:, s[0]], right[1][:, s[1]]), right[2][:, s[2]])
        for s in states
    ], axis=1)
    expected = ((product_left @ coefficients_left).T
                @ (product_right @ coefficients_right))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
