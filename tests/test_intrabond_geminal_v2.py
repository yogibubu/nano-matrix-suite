from __future__ import annotations

import numpy as np

from matrix_fragment_ndo import IntrabondChannel
from matrix_fragment_ndo.intrabond_v2 import (
    IntrabondClassParametersV2,
    IntrabondGeminalModelV2,
    evaluate_intrabond_correction_v2,
)


def test_quadratic_coupling_analytic_gradient_and_hessian() -> None:
    model = IntrabondGeminalModelV2(
        beta_per_bohr2=2.3,
        classes={
            "HO1": IntrabondClassParametersV2(0.1, -0.02, 0.015, 0.75, 1.82, -0.8),
        },
    )
    channels = (
        IntrabondChannel(0, 1, "HO1"),
        IntrabondChannel(1, 2, "HO1"),
    )
    geometry = np.asarray(((0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (2.5, 1.6, 0.0)))
    central = evaluate_intrabond_correction_v2(geometry, channels, model)
    step = 1.0e-5
    for index in (0, 3, 7):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_intrabond_correction_v2(plus.reshape(-1, 3), channels, model)
        backward = evaluate_intrabond_correction_v2(minus.reshape(-1, 3), channels, model)
        numerical_gradient = (
            forward.energy_hartree - backward.energy_hartree
        ) / (2.0 * step)
        numerical_hessian_column = (
            forward.gradient_hartree_per_bohr.ravel()
            - backward.gradient_hartree_per_bohr.ravel()
        ) / (2.0 * step)
        np.testing.assert_allclose(
            central.gradient_hartree_per_bohr.ravel()[index],
            numerical_gradient, atol=2.0e-10,
        )
        np.testing.assert_allclose(
            central.hessian_hartree_per_bohr2[:, index],
            numerical_hessian_column, atol=2.0e-9,
        )
