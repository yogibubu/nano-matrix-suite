"""Independent oscillator-matrix check of algebraic local KQ/KCC terms."""

from itertools import permutations, product

import numpy as np
import pytest

from matrix_trinity import solve_local_algebraic_x


def test_local_kq_kcc_match_third_order_matrix_perturbation():
    rng = np.random.default_rng(23)
    n, levels = 2, 8
    frequencies = np.array([1090.0, 1610.0])
    kq = np.array([[0.0, 17.0], [17.0, 0.0]])
    kp = np.array([[0.0, 7.0], [7.0, 0.0]])
    f3 = rng.normal(size=(n,) * 3) * 45
    f3 = sum(np.transpose(f3, axes) for axes in permutations(range(3))) / 6
    f4 = rng.normal(size=(n,) * 4) * 20
    f4 = sum(np.transpose(f4, axes) for axes in permutations(range(4))) / 24
    g1 = rng.normal(size=(n,) * 3) * 6
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = rng.normal(size=(n,) * 4) * 5
    g2 = (g2 + g2.swapaxes(0, 1) + g2.swapaxes(2, 3)
          + g2.swapaxes(0, 1).swapaxes(2, 3)) / 4
    algebraic = solve_local_algebraic_x(frequencies, kq, kp, f3, f4, g1, g2)

    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    identity = np.eye(levels)
    q0 = (lowering + lowering.T) / np.sqrt(2)
    p0 = 1j * (lowering.T - lowering) / np.sqrt(2)
    q = (np.kron(q0, identity), np.kron(identity, q0))
    p = (np.kron(p0, identity), np.kron(identity, p0))
    size = levels**2
    k = np.zeros((size, size), complex)
    c = k.copy()
    quartic = k.copy()
    for i in range(n):
        for j in range(i + 1, n):
            k += kq[i, j] * q[i] @ q[j] + kp[i, j] * p[i] @ p[j]
    for i, j, mode in product(range(n), repeat=3):
        c += f3[i, j, mode] * q[i] @ q[j] @ q[mode] / 6
        c += g1[i, j, mode] * p[i] @ q[mode] @ p[j] / 2
    for i, j, mode, other in product(range(n), repeat=4):
        quartic += f4[i, j, mode, other] * q[i] @ q[j] @ q[mode] @ q[other] / 24
        quartic += g2[i, j, mode, other] * p[i] @ q[mode] @ q[other] @ p[j] / 4
    harmonic = np.array([
        frequencies[0] * i + frequencies[1] * j
        for i, j in product(range(levels), repeat=2)
    ])

    def third_order(state):
        index = state[0] * levels + state[1]
        gaps = harmonic[index] - harmonic
        gaps[index] = np.inf
        inverse = 1 / gaps
        kq_energy = np.sum(
            k[index] * inverse * quartic[:, index]
            + quartic[index] * inverse * k[:, index]
        ).real
        kcc_energy = (
            (k[index] * inverse) @ (c * inverse[None, :]) @ c[:, index]
            + (c[index] * inverse) @ (k * inverse[None, :]) @ c[:, index]
            + (c[index] * inverse) @ (c * inverse[None, :]) @ k[:, index]
        ).real
        return np.array([kq_energy, kcc_energy])

    ground = third_order((0, 0))
    first = third_order((1, 0))
    second = third_order((0, 1))
    double_first = third_order((2, 0))
    double_second = third_order((0, 2))
    combination = third_order((1, 1))
    for order, actual in enumerate((algebraic.kq_x_cm, algebraic.kcc_x_cm)):
        cross = combination[order] - first[order] - second[order] + ground[order]
        expected = np.array([
            [(double_first[order] - 2 * first[order] + ground[order]) / 2, cross],
            [cross, (double_second[order] - 2 * second[order] + ground[order]) / 2],
        ])
        assert actual == pytest.approx(expected, abs=1e-11)
    assert algebraic.total_x_cm == pytest.approx(
        algebraic.reference_x_cm + algebraic.kq_x_cm + algebraic.kcc_x_cm
    )
