"""Requested derivative orders must not change retained molecular observables."""
import numpy as np
import pytest

from matrix_zaff.sonic_runtime import evaluate_zaff_sonic_polynomial


@pytest.mark.parametrize('count', [3, 12])
def test_polynomial_orders_match_full_and_finite_differences(count):
    rng = np.random.default_rng(count)
    q = rng.normal(size=count)*.1
    force = rng.normal(size=(count, count))
    cubic = rng.normal(size=(count, count))
    quartic = rng.normal(size=count)
    full = evaluate_zaff_sonic_polynomial(q, force, cubic, quartic)
    energy = evaluate_zaff_sonic_polynomial(q, force, cubic, quartic, derivative_order=0)
    gradient = evaluate_zaff_sonic_polynomial(q, force, cubic, quartic, derivative_order=1)
    assert energy.energy_hartree == full.energy_hartree == gradient.energy_hartree
    assert energy.gradient_internal is None and energy.hessian_internal is None
    assert gradient.hessian_internal is None
    np.testing.assert_array_equal(gradient.gradient_internal, full.gradient_internal)
    for i in range(count):
        step = np.eye(count)[i]*1e-5
        plus = evaluate_zaff_sonic_polynomial(q+step, force, cubic, quartic, derivative_order=1)
        minus = evaluate_zaff_sonic_polynomial(q-step, force, cubic, quartic, derivative_order=1)
        assert (plus.energy_hartree-minus.energy_hartree)/2e-5 == pytest.approx(full.gradient_internal[i], abs=1e-8)
        np.testing.assert_allclose((plus.gradient_internal-minus.gradient_internal)/2e-5,
                                   full.hessian_internal[:, i], atol=1e-8)


def test_invalid_order_rejected():
    with pytest.raises(ValueError, match='derivative_order'):
        evaluate_zaff_sonic_polynomial(np.zeros(1), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1), derivative_order=3)


def test_radial_correction_requests_only_needed_derivatives():
    from matrix_zaff.sonic_runtime import ZaffPhysicalDiagonalTerm

    class RecordedPotential:
        def __init__(self):
            self.orders = []

        def jet(self, value, order):
            self.orders.append(order)
            return (value**2, 2*value, 2.)[:order+1]

    potential = RecordedPotential()
    term = ZaffPhysicalDiagonalTerm(0, 'test', 1., 2., 0., 0., potential, 0., 1., 2.)
    for order in range(3):
        correction = term.correction(1.2, derivative_order=order)
        assert correction.value == pytest.approx(0., abs=1e-15)
        assert correction.first == pytest.approx(0., abs=1e-15)
        assert correction.second == 0.
    assert potential.orders == [0, 1, 2]
