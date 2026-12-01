"""Independent reductions of local K/curvilinear infrared contractions."""

from math import sqrt

import numpy as np

from matrix_trinity import solve_local_algebraic_ir


def test_two_mode_quadratic_coupling_borrows_fundamental_intensity() -> None:
    n = 2
    kq = np.zeros((n, n))
    kp = np.zeros((n, n))
    kq[0, 1] = kq[1, 0] = 0.04
    kp[0, 1] = kp[1, 0] = 0.01
    dipole = np.zeros((3, n))
    dipole[0] = (1.0, 0.2)
    result = solve_local_algebraic_ir(
        np.array((3.0, 1.7)), kq, kp,
        np.zeros((n,) * 3), np.zeros((n,) * 4),
        np.zeros((n,) * 3), np.zeros((n,) * 4),
        dipole, np.zeros((3, n, n)), np.zeros((3, n, n, n)),
        ((1, 0), (0, 1)),
    )
    expected_first = 0.2 / sqrt(2) * (
        (0.04 + 0.01) / (2 * (3.0 - 1.7))
        - (0.04 - 0.01) / (2 * (3.0 + 1.7))
    )
    np.testing.assert_allclose(result.moment_orders_au[0, 0, 0], 1 / sqrt(2))
    np.testing.assert_allclose(result.moment_orders_au[1, 0, 0], expected_first)
    kinetic = np.diag((3.0, 1.7)) + kp
    stiffness = np.diag((3.0, 1.7)) + kq
    eigenvalues, eigenvectors = np.linalg.eigh(kinetic)
    kinetic_half = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    squared, rotation = np.linalg.eigh(kinetic_half @ stiffness @ kinetic_half)
    exact = dipole @ kinetic_half @ rotation @ np.diag(squared ** -0.25) / sqrt(2)
    predicted = np.sum(result.moment_orders_au, axis=0)[:, 0]
    np.testing.assert_allclose(np.sort(abs(predicted)), np.sort(abs(exact[0])), atol=1e-5)


def test_one_mode_curvilinear_fundamental_and_overtone_reductions() -> None:
    w, f, g, h, j = 3.0, 0.1, 0.03, 0.05, 0.02
    mu1, mu2, mu3 = 0.5, 0.2, 0.1
    first = np.array(((mu1,), (0.0,), (0.0,)))
    second = np.array((((mu2,),), ((0.0,),), ((0.0,),)))
    third = np.array(((((mu3,),),), (((0.0,),),), (((0.0,),),)))
    result = solve_local_algebraic_ir(
        np.array((w,)), np.zeros((1, 1)), np.zeros((1, 1)),
        np.array([[[f]]]), np.array([[[[h]]]]),
        np.array([[[g]]]), np.array([[[[j]]]]),
        first, second, third, ((1,), (2,)),
    )
    fundamental_second = (
        (11 * f * f - 24 * f * g - 27 * g * g - 9 * h * w) * mu1
        - (60 * f + 36 * g) * w * mu2 + 36 * w * w * mu3
    ) / (144 * sqrt(2) * w * w)
    overtone_first = (mu2 + mu1 * (f / 3 + g) / w) / (2 * sqrt(2))
    np.testing.assert_allclose(result.moment_orders_au[2, 0, 0], fundamental_second)
    np.testing.assert_allclose(result.moment_orders_au[1, 1, 0], overtone_first)
