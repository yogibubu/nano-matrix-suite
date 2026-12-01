"""Smooth symmetry connection of the two primitive-LAM malonaldehyde wells."""

from __future__ import annotations

import numpy as np

from fit_esalci_polynomial import evaluate_field


def joined_field(coordinate, minimum_coordinate, parity, local, gradient0,
                 powers, coefficients, scales, seam_width=0.05):
    """Return energy, gradient and Hessian in the shared TS-centred chart.

    The right-well polynomial is reflected through the exact well-exchange
    operation. A compact C2 blending interval connects the two fitted jets.
    All fourteen SAM coordinates remain in both wells.
    """
    y = np.asarray(coordinate, dtype=float)
    origin = np.asarray(minimum_coordinate, dtype=float)
    parity = np.asarray(parity, dtype=float)
    if y.shape != origin.shape or y.shape != parity.shape or parity[0] != -1:
        raise ValueError("incompatible LAM/SAM coordinates or parity")
    if seam_width <= 0 or not np.all(np.isin(parity, (-1, 1))):
        raise ValueError("invalid seam width or coordinate parity")

    right = evaluate_field(y - origin, local, gradient0, powers,
                           coefficients, scales)
    reflected = parity * y
    left_raw = evaluate_field(reflected - origin, local, gradient0, powers,
                              coefficients, scales)
    left = (left_raw[0], parity * left_raw[1],
            parity[:, None] * left_raw[2] * parity[None, :])

    t = float(np.clip(y[0] / seam_width, -1, 1))
    weight = (1 + (15 * t - 10 * t**3 + 3 * t**5) / 8) / 2
    if abs(y[0]) < seam_width:
        first = 15 * (1 - t*t)**2 / (16 * seam_width)
        second = 15 * (t**3 - t) / (4 * seam_width**2)
    else:
        first = second = 0.0
    de = right[0] - left[0]
    dg = right[1] - left[1]
    axis = np.zeros_like(y)
    axis[0] = 1
    energy = weight * right[0] + (1 - weight) * left[0]
    gradient = weight * right[1] + (1 - weight) * left[1] + first * de * axis
    hessian = (weight * right[2] + (1 - weight) * left[2]
               + first * (np.outer(axis, dg) + np.outer(dg, axis))
               + second * de * np.outer(axis, axis))
    return float(energy), gradient, hessian
