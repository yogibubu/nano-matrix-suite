#!/usr/bin/env python3
"""Check Aliev (1986), Eqs. (2), (5), (11), (12), for a CO Morse model."""
from __future__ import annotations

import json
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
from matrix_rovib.centrifugal_algebra import centrifugal_coefficients_from_ladders
from matrix_trinity.occupation_operators import ladder_polynomial_from_qp


def contractions(omega, potential, rotation, metric, scalar, coordinate):
    vertices = []
    q = ("q", 0)
    p = ("p", 0)
    for degree in range(1, 7):
        bare = [
            (potential.coef[degree + 2], (q,) * (degree + 2)),
            (metric[degree] / 2, (p, *((q,) * degree), p)),
        ]
        if degree >= 2:
            bare.append((scalar[degree - 2], (q,) * (degree - 2)))
        vertices.extend(
            (degree, word, ladder_polynomial_from_qp(1, terms, coordinate_id=coordinate))
            for word, terms in (((), bare), ((0, 0), [(rotation[degree], (q,) * degree)]))
        )
    ground, stretch = (
        centrifugal_coefficients_from_ladders(
            [omega], [v], vertices, taylor_order=6, angular_order=8,
            maximum_contractions=15_000_000,
        ) for v in (0, 1)
    )
    return np.array([
        -ground[(2, (0,) * 4)].real,
        (stretch[(4, (0,) * 4)] - ground[(4, (0,) * 4)]).real,
        ground[(6, (0,) * 8)].real,
    ])


def main(output):
    # 12C16O X 1Sigma+ constants from the NIST Huber–Herzberg compilation.
    b, omega, wx = 1.93128087, 2169.81358, 13.28831
    alpha, displacement = sqrt(2 * wx / omega), sqrt(2 * b / omega)
    de = omega**2 / (4 * wx)
    e = Polynomial([0.] + [(-alpha)**k / factorial(k) for k in range(1, 9)])
    v = (de * e**2).truncate(9)
    f3, f4 = v.deriv(3)(0), v.deriv(4)(0)
    c = 2 * b * displacement / omega
    d = omega * c**2 / 2
    r = 4 * omega * c * (d / b - b**2 / omega**2) + f3 * c**2 / 2
    r_nn = 3 * omega**2 * c**2 / (4 * b) + f3 * c / 2
    beta = (4 * omega**2 * c**2 * (b / omega**2 - d / b**2)
            + f4 * c**2 / 4 - f3 * r / (2 * omega) - r_nn**2 / (2 * omega))
    octic = (-8 * d**3 / b**2 + f4 * c**4 / 24
             + 8 * b * d * c**2 / omega - r**2 / (2 * omega))
    reference = np.array([d, beta, octic])
    rectilinear = contractions(
        omega, v, [b * (-displacement)**k * (k + 1) for k in range(7)],
        [omega, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0], "co-displacement",
    )
    # Q=((r/r_e)^2-1)/(2*displacement), so q(Q) is a square root.
    inverse_coefficients = [0., 1.]
    for k in range(2, 9):
        inverse_coefficients.append(inverse_coefficients[-1] * (3 - 2*k) * displacement / k)
    inverse = Polynomial(inverse_coefficients)
    curved = contractions(
        omega, v(inverse).truncate(9), [b * (-2 * displacement)**k for k in range(7)],
        [omega, 2 * omega * displacement, 0, 0, 0, 0, 0],
        [omega * displacement**2 / 8 * (-2 * displacement)**k for k in range(5)],
        "co-squared-bond",
    )
    details = {
        "species": "12C16O", "potential": "Morse", "columns": ["D_J", "beta_stretch", "L"],
        "units": "cm^-1", "aliev": reference.tolist(), "rectilinear": rectilinear.tolist(),
        "curvilinear": curved.tolist(), "rectilinear_minus_aliev": (rectilinear-reference).tolist(),
        "curvilinear_minus_aliev": (curved-reference).tolist(),
    }
    output.write_text(json.dumps(details, indent=2) + "\n")
    np.testing.assert_allclose(rectilinear, reference, rtol=1e-10, atol=1e-23)
    np.testing.assert_allclose(curved, reference, rtol=1e-10, atol=1e-23)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
