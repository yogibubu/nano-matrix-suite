from __future__ import annotations

import numpy as np

from matrix_fragment_ndo import (
    IntrabondChannel,
    IntrabondClassParameters,
    IntrabondGeminalModel,
    evaluate_intrabond_correction,
)


def test_intrabond_energy_gradient_and_hessian_match_finite_differences() -> None:
    model = IntrabondGeminalModel(
        beta_per_bohr2=1.13,
        classes={
            "HO1": IntrabondClassParameters(0.013, 1.72, 0.75, 1.82, 0.17),
        },
    )
    channels = (
        IntrabondChannel(0, 1, "HO1"),
        IntrabondChannel(1, 2, "HO1"),
    )
    geometry = np.asarray(((0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (2.5, 1.6, 0.0)))
    central = evaluate_intrabond_correction(geometry, channels, model)
    step = 1.0e-5
    for index in (0, 3, 7):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_intrabond_correction(plus.reshape(-1, 3), channels, model)
        backward = evaluate_intrabond_correction(minus.reshape(-1, 3), channels, model)
        numerical_gradient = (forward.energy_hartree - backward.energy_hartree) / (2 * step)
        numerical_hessian_column = (
            forward.gradient_hartree_per_bohr.ravel()
            - backward.gradient_hartree_per_bohr.ravel()
        ) / (2 * step)
        np.testing.assert_allclose(central.gradient_hartree_per_bohr.ravel()[index],
                                   numerical_gradient, atol=2.0e-10)
        np.testing.assert_allclose(central.hessian_hartree_per_bohr2[:, index],
                                   numerical_hessian_column, atol=2.0e-9)
    assert central.active_channels == 2
    assert central.unsupported_channels == 0
