from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo.intrabond_v3 import (
    IntrabondChannelV3,
    IntrabondClassParametersV3,
    IntrabondGeminalModelV3,
    evaluate_intrabond_correction_v3,
)
from matrix_fragment_ndo.model import FragmentNDOError


def test_bond_order_and_polarization_gradient_hessian_match_finite_differences() -> None:
    model = IntrabondGeminalModelV3(
        beta_per_bohr2=0.8,
        d_order_hartree=0.047,
        d_electronegativity_hartree=-0.035,
        d_orbital_polarization_hartree=0.098,
        classes={
            "CO1": IntrabondClassParametersV3(
                0.2, -0.1, 0.25, 0.7, 2.65, -1.4, 1.05, 0.13,
            ),
        },
    )
    channels = (IntrabondChannelV3(0, 1, "CO1", 1.05, 2.7, 0.18),)
    geometry = np.asarray(((0.0, 0.0, 0.0), (2.7, 0.2, 0.0)))
    central = evaluate_intrabond_correction_v3(
        geometry, channels, model, compute_hessian=True
    )
    assert central.hessian_hartree_per_bohr2 is not None
    step = 1.0e-5
    for index in (0, 1, 3):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_intrabond_correction_v3(
            plus.reshape(-1, 3), channels, model
        )
        backward = evaluate_intrabond_correction_v3(
            minus.reshape(-1, 3), channels, model
        )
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


def test_interfragment_channel_is_rejected() -> None:
    model = IntrabondGeminalModelV3(
        beta_per_bohr2=0.8,
        d_order_hartree=0.0,
        d_electronegativity_hartree=0.0,
        d_orbital_polarization_hartree=0.0,
        classes={
            "CO1": IntrabondClassParametersV3(
                0.2, 0.0, 0.0, 0.7, 2.65, -1.4, 1.05, 0.13,
            ),
        },
    )
    channel = IntrabondChannelV3(0, 1, "CO1", 1.05, 2.7, 0.18)
    geometry = np.asarray(((0.0, 0.0, 0.0), (2.7, 0.2, 0.0)))
    with pytest.raises(FragmentNDOError, match="interfragment"):
        evaluate_intrabond_correction_v3(
            geometry, (channel,), model, fragment_ids=(0, 1)
        )
