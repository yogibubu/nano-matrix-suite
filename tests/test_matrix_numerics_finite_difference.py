from __future__ import annotations

import numpy as np
import pytest

from matrix_numerics import fit_taylor_derivatives, scalar_finite_difference


def test_taylor_fit_recovers_scalar_derivatives() -> None:
    displacements = np.linspace(-0.2, 0.2, 5)
    values = 2.0 + 3.0 * displacements + 2.5 * displacements**2

    fit = fit_taylor_derivatives(displacements, values, max_order=2)

    assert tuple(float(value) for value in fit.derivatives) == pytest.approx((3.0, 5.0))
    assert fit.rank == 3
    assert fit.residual_norm == pytest.approx(0.0, abs=1.0e-12)


def test_taylor_fit_preserves_array_shape() -> None:
    displacements = np.array([-1.0, 0.0, 1.0])
    slope = np.array([[1.0, 2.0], [3.0, 4.0]])
    values = np.stack([5.0 + displacement * slope for displacement in displacements])

    fit = fit_taylor_derivatives(displacements, values, max_order=1)

    assert len(fit.derivatives) == 1
    assert fit.derivatives[0].shape == slope.shape
    assert fit.derivatives[0] == pytest.approx(slope)


def test_taylor_fit_rejects_duplicate_displacements() -> None:
    with pytest.raises(ValueError, match="unique"):
        fit_taylor_derivatives((0.0, 0.0), (1.0, 2.0))


def test_scalar_two_sided_uses_realized_unequal_steps() -> None:
    # E(q) = 2 + 3q + 4q^2; unequal +/- displacements are intentional.
    e = lambda q: 2.0 + 3.0 * q + 4.0 * q * q
    result = scalar_finite_difference(
        e(0.0), e(0.07), 0.07, minus_energy=e(-0.05), minus_step=0.05
    )
    assert result.gradient == pytest.approx(3.0)
    assert result.curvature == pytest.approx(8.0)


def test_scalar_forward_does_not_invent_curvature() -> None:
    result = scalar_finite_difference(1.0, 1.2, 0.1)
    assert result.gradient == pytest.approx(2.0)
    assert result.curvature is None
