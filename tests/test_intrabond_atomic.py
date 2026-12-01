from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo.intrabond_atomic import (
    AtomicBondChannel,
    AtomicIntrabondModel,
    AtomicMorseIntrabondModel,
    evaluate_atomic_intrabond_correction,
)
from matrix_fragment_ndo.model import FragmentNDOError


def test_atomic_combination_energy_gradient_hessian_match_finite_differences() -> None:
    model = AtomicIntrabondModel(
        (0.14, 0.20, 0.18, 0.24), (-0.8, -1.0, -1.1, -1.2),
        0.3, -0.2, 0.5, 0.7,
    )
    channel = AtomicBondChannel(
        0, 1, "C", "O", 0.2, 0.3, 1.4, 1.8, 1.3, 2.6, 0.9, 2.65,
    )
    geometry = np.asarray(((0.0, 0.0, 0.0), (2.6, 0.2, 0.0)))
    central = evaluate_atomic_intrabond_correction(
        geometry, (channel,), model, compute_hessian=True)
    assert central.hessian_hartree_per_bohr2 is not None
    step = 1e-5
    for index in (0, 1, 3):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_atomic_intrabond_correction(
            plus.reshape(-1, 3), (channel,), model)
        backward = evaluate_atomic_intrabond_correction(
            minus.reshape(-1, 3), (channel,), model)
        numerical_gradient = (forward.energy_hartree-backward.energy_hartree)/(2*step)
        numerical_hessian = (forward.gradient_hartree_per_bohr.ravel()
                             - backward.gradient_hartree_per_bohr.ravel())/(2*step)
        np.testing.assert_allclose(central.gradient_hartree_per_bohr.ravel()[index],
                                   numerical_gradient, atol=2e-10)
        np.testing.assert_allclose(central.hessian_hartree_per_bohr2[:, index],
                                   numerical_hessian, atol=2e-9)


def test_interfragment_atomic_channel_is_rejected() -> None:
    model = AtomicIntrabondModel((0.2,)*4, (-1.0,)*4, 0.0, 0.0, 1.0, 1.0)
    channel = AtomicBondChannel(0, 1, "C", "O", 0.1, 0.2, 1.0, 1.0,
                                1.0, 2.6, 0.9, 2.65)
    with pytest.raises(FragmentNDOError, match="interfragment"):
        evaluate_atomic_intrabond_correction(
            np.asarray(((0.0, 0.0, 0.0), (2.6, 0.0, 0.0))),
            (channel,), model, fragment_ids=(0, 1))


def test_morse_like_coupling_derivatives_match_finite_differences() -> None:
    model = AtomicMorseIntrabondModel(
        (0.14, 0.20, 0.18, 0.24), (0.8, 1.0, 1.1, 1.2),
        0.3, -0.2, 0.5, 0.4,
    )
    channel = AtomicBondChannel(
        0, 1, "C", "O", 0.2, 0.3, 1.4, 1.8, 1.3, 2.6, 0.9, 2.65,
    )
    geometry = np.asarray(((0.0, 0.0, 0.0), (2.6, 0.2, 0.0)))
    central = evaluate_atomic_intrabond_correction(
        geometry, (channel,), model, compute_hessian=True)
    assert central.hessian_hartree_per_bohr2 is not None
    step = 1e-5
    for index in (0, 1, 3):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_atomic_intrabond_correction(
            plus.reshape(-1, 3), (channel,), model)
        backward = evaluate_atomic_intrabond_correction(
            minus.reshape(-1, 3), (channel,), model)
        numerical_gradient = (forward.energy_hartree-backward.energy_hartree)/(2*step)
        numerical_hessian = (forward.gradient_hartree_per_bohr.ravel()
                             - backward.gradient_hartree_per_bohr.ravel())/(2*step)
        np.testing.assert_allclose(central.gradient_hartree_per_bohr.ravel()[index],
                                   numerical_gradient, atol=2e-10)
        np.testing.assert_allclose(central.hessian_hartree_per_bohr2[:, index],
                                   numerical_hessian, atol=2e-9)
