from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo.intrabond_prototypes import (
    PrototypeBondChannel,
    PrototypeIntrabondModel,
    evaluate_prototype_intrabond_correction,
    interpolate_prototypes,
)
from matrix_fragment_ndo.model import FragmentNDOError


def test_interpolation_is_continuous_and_normalized() -> None:
    prototypes = ((0.0, 0.0), (1.0, 0.5), (2.0, 1.0))
    left = interpolate_prototypes((0.6, 0.3), prototypes, (0.5, 0.5))
    right = interpolate_prototypes((0.600001, 0.3), prototypes, (0.5, 0.5))
    assert sum(left) == pytest.approx(1.0)
    assert max(abs(a-b) for a, b in zip(left, right, strict=True)) < 1e-5
    for index, prototype in enumerate(prototypes):
        expected = np.eye(len(prototypes))[index]
        np.testing.assert_allclose(
            interpolate_prototypes(prototype, prototypes, (0.5, 0.5)),
            expected, atol=1e-12)


def test_prototype_energy_gradient_hessian_match_finite_differences() -> None:
    model = PrototypeIntrabondModel((0.2, 0.35), (-0.05, 0.08),
                                     0.03, 0.7, -1.2)
    channel = PrototypeBondChannel(0, 1, 2.7, 0.9, 2.65, (0.4, 0.6))
    geometry = np.asarray(((0.0, 0.0, 0.0), (2.7, 0.2, 0.0)))
    central = evaluate_prototype_intrabond_correction(
        geometry, (channel,), model, compute_hessian=True)
    assert central.hessian_hartree_per_bohr2 is not None
    step = 1e-5
    for index in (0, 1, 3):
        plus = geometry.copy().reshape(-1)
        minus = geometry.copy().reshape(-1)
        plus[index] += step
        minus[index] -= step
        forward = evaluate_prototype_intrabond_correction(
            plus.reshape(-1, 3), (channel,), model)
        backward = evaluate_prototype_intrabond_correction(
            minus.reshape(-1, 3), (channel,), model)
        numerical_gradient = (forward.energy_hartree - backward.energy_hartree) / (2*step)
        numerical_hessian = (forward.gradient_hartree_per_bohr.ravel()
                             - backward.gradient_hartree_per_bohr.ravel()) / (2*step)
        np.testing.assert_allclose(central.gradient_hartree_per_bohr.ravel()[index],
                                   numerical_gradient, atol=2e-10)
        np.testing.assert_allclose(central.hessian_hartree_per_bohr2[:, index],
                                   numerical_hessian, atol=2e-9)


def test_interfragment_channel_is_rejected() -> None:
    model = PrototypeIntrabondModel((0.2,), (0.01,), 0.0, 1.0, -1.0)
    channel = PrototypeBondChannel(0, 1, 2.7, 0.9, 2.65, (1.0,))
    with pytest.raises(FragmentNDOError, match="interfragment"):
        evaluate_prototype_intrabond_correction(
            np.asarray(((0.0, 0.0, 0.0), (2.7, 0.0, 0.0))),
            (channel,), model, fragment_ids=(0, 1))
