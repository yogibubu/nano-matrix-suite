"""Exact reparameterization, not a replacement or refit of the ZAFF potential."""

import numpy as np
import pytest

from matrix_zaff.sonic_variables import NaturalSonicVariable, SonicVariableMap


@pytest.mark.parametrize("kind,reference,point", [
    ("linear", 0.2, 0.4), ("inverse_distance", 1.4, 1.8),
    ("cosine_angle", 1.9, 2.1), ("periodic", 3.1, -3.0),
])
def test_chart_roundtrip_and_inverse_derivatives(kind, reference, point):
    chart = NaturalSonicVariable(kind, reference, scale=0.7)
    u = chart.forward(point)
    q, first, second = chart.inverse(u)
    assert chart.forward(q) == pytest.approx(u, abs=1e-14)
    assert np.cos(q) == pytest.approx(np.cos(point))
    step = 1e-5
    plus, minus = chart.inverse(u + step), chart.inverse(u - step)
    assert first == pytest.approx((plus[0] - minus[0]) / (2 * step), rel=1e-8)
    assert second == pytest.approx((plus[1] - minus[1]) / (2 * step), abs=1e-8)


def test_nonstationary_gradient_and_hvp_include_chart_curvature():
    mapping = SonicVariableMap([
        NaturalSonicVariable("inverse_distance", 1.4),
        NaturalSonicVariable("cosine_angle", 1.9),
        NaturalSonicVariable("linear", 0.2),
    ])
    u = np.array([-.08, .03, .2])
    direction = np.array([.3, -.4, .7])
    q, first, _second = mapping.inverse(u)
    # Independent coupled quadratic reference; dense only in this tiny test.
    hessian = np.array([[.3, .02, .04], [.02, .2, -.03], [.04, -.03, .4]])
    gq = hessian @ q
    gradient, product = mapping.pullback(u, gq, lambda v: hessian @ v, direction)
    step = 1e-5
    def energy_and_gradient(point):
        q, first, _second = mapping.inverse(point)
        return .5 * q @ hessian @ q, first * (hessian @ q)
    ep, gp = energy_and_gradient(u + step * direction)
    em, gm = energy_and_gradient(u - step * direction)
    assert gradient @ direction == pytest.approx((ep - em) / (2 * step), rel=1e-8)
    np.testing.assert_allclose(product, (gp - gm) / (2 * step), rtol=1e-8, atol=1e-9)
    assert np.linalg.norm(product - first * (hessian @ (first * direction))) > .01


@pytest.mark.parametrize("angle", [0., np.pi, 1e-10, np.pi - 1e-10])
def test_linear_angles_are_not_silently_mapped_to_cosine(angle):
    with pytest.raises(ValueError, match="transverse linear bends"):
        NaturalSonicVariable("cosine_angle", angle)


def test_chart_boundaries_and_invalid_vectors_fail_closed():
    with pytest.raises(ValueError, match="positive distances"):
        NaturalSonicVariable("inverse_distance", 0.)
    with pytest.raises(ValueError, match="dissociation boundary"):
        NaturalSonicVariable("inverse_distance", 1.).inverse(-1.)
    with pytest.raises(ValueError, match="chart boundary"):
        NaturalSonicVariable("cosine_angle", np.pi / 2).inverse(1.1)
    with pytest.raises(ValueError, match="recentering"):
        NaturalSonicVariable("periodic", 0.).forward(np.pi)
    with pytest.raises(ValueError, match="recentering"):
        NaturalSonicVariable("periodic", 0.).inverse(np.pi)
    with pytest.raises(ValueError, match="match"):
        SonicVariableMap([NaturalSonicVariable("linear", 0.)]).forward([0., 1.])


def test_empty_map_and_custom_family_extension():
    assert all(part.shape == (0,) for part in SonicVariableMap([]).inverse([]))
    class CustomChart:
        def forward(self, q):
            return 2 * q
        def inverse(self, u):
            return u / 2, .5, 0.
    mapping = SonicVariableMap([CustomChart()])
    np.testing.assert_allclose(mapping.forward([3.]), [6.])
    np.testing.assert_allclose(mapping.inverse([6.])[0], [3.])
