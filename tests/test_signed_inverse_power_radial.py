"""Small algebraic checks of the signed radial coefficient representation."""

import numpy as np
import pytest

from matrix_zaff.radial import (
    AnchoredSignedInversePowerPotential,
    InversePowerStretchPotential,
    SPFStretchPotential,
    SignedInversePowerPotential,
    signed_inverse_power_derivative_matrix,
)


def test_anchored_evaluator_preserves_jet_with_large_high_order_coefficients():
    parent = InversePowerStretchPotential(.2,1.4,2.3).as_signed_inverse_power()
    anchored = AnchoredSignedInversePowerPotential(parent,2.3,(0.,0.,0.,0.,0.,1e12,-2e12))
    for order in range(5):
        assert anchored.derivative(1.4,order) == parent.derivative(1.4,order)
    # An ordinary small correction also agrees away from its reference.
    small = AnchoredSignedInversePowerPotential(parent,2.3,(0.,0.,0.,-.005,.002))
    expanded = small.as_signed_inverse_power()
    for r in (.9,1.4,2.0):
        for order in range(5):
            assert small.derivative(r,order) == pytest.approx(expanded.derivative(r,order),abs=1e-10)


@pytest.mark.parametrize("exponent", [0.8, 1.0, 2.3])
def test_factored_parent_and_signed_view_agree(exponent):
    parent = InversePowerStretchPotential(0.2, 1.7, exponent)
    signed = parent.as_signed_inverse_power()
    for distance in [1.2, 1.7, 2.1, 5.0]:
        expected = parent.derivatives(distance)
        actual = signed.derivatives(distance)
        for name in ["energy", "first", "second", "third"]:
            assert getattr(actual, name) == pytest.approx(getattr(expected, name), abs=1e-12)
        # Fourth derivative from the independent factored parent product rule.
        x = (parent.r0 / distance)**exponent
        s0 = 1-x
        s1 = exponent*x/distance
        s2 = -exponent*(exponent+1)*x/distance**2
        s3 = exponent*(exponent+1)*(exponent+2)*x/distance**3
        s4 = -exponent*(exponent+1)*(exponent+2)*(exponent+3)*x/distance**4
        fourth = parent.depth*(6*s2*s2 + 8*s1*s3 + 2*s0*s4)
        assert signed.derivative(distance, 4) == pytest.approx(fourth, abs=1e-11)


def test_nonstationary_reference_constraints_and_fourth_derivative():
    # Five distinct powers independently resolve V, g, H, F3 and F4.
    reference = 1.3
    powers = (1.0, 2.0, 3.0, 5.0, 8.0)
    target = np.array([0.08, 0.03, 0.4, -0.7, 1.6])
    matrix = signed_inverse_power_derivative_matrix(reference, powers)
    coefficients = np.linalg.solve(matrix, target - np.array([0.2, 0, 0, 0, 0]))
    field = SignedInversePowerPotential(reference, 0.2, powers, tuple(coefficients))
    assert [field.derivative(reference, k) for k in range(5)] == pytest.approx(target)
    # Independent fourth derivative of r^-nu at a displaced point.
    r = 2.4
    fourth = sum(a * (reference / r)**p * p*(p+1)*(p+2)*(p+3)/r**4
                 for p, a in zip(powers, coefficients))
    assert field.derivative(r, 4) == pytest.approx(fourth)
    assert field.energy(1e12) == pytest.approx(0.2, abs=1e-10)


def test_anchored_corrections_preserve_parent_rows():
    base = InversePowerStretchPotential(0.2, 1.4, 2.1).as_signed_inverse_power()
    for order in (3, 4):
        field = base.with_anchored_correction(order, 2.0, 0.07)
        for lower in range(order):
            assert field.derivative(base.reference, lower) == pytest.approx(
                base.derivative(base.reference, lower), abs=1e-12)
        for r in [0.9, 1.4, 2.0, 4.0]:
            expected = base.energy(r) + 0.07*(1-base.reference/r)**order*(base.reference/r)**2
            assert field.energy(r) == pytest.approx(expected, abs=1e-12)
        assert field.asymptote == base.asymptote


def test_spf_coefficient_conversion():
    parent = SPFStretchPotential(1.5, (0.2, -0.07, 0.1))
    field = parent.as_signed_inverse_power()
    for r in (1.0, 1.5, 2.0, 6.0):
        expected = parent.derivatives(r)
        actual = field.derivatives(r)
        for name in ("energy", "first", "second", "third"):
            assert getattr(actual, name) == pytest.approx(getattr(expected, name), abs=1e-12)


@pytest.mark.parametrize("powers,coefficients", [((0.,), (1.,)), ((-1.,), (1.,)),
                                                ((1.,), ()), ((1.,), (float('nan'),))])
def test_invalid_radial_records_are_rejected(powers, coefficients):
    with pytest.raises(ValueError):
        SignedInversePowerPotential(1.0, 0.2, powers, coefficients)


def test_fused_anchored_jet_against_high_precision_product_rule():
    import mpmath
    mp = mpmath.mp.clone()
    mp.dps = 70
    parent = SignedInversePowerPotential(1.2,.25,(1.7,3.4),(-.5,.25))
    amplitudes = (0.,0.,0.,-.04,.015,1e6,-3e6,2e6)
    potential = AnchoredSignedInversePowerPotential(parent,1.7,amplitudes)
    from dataclasses import asdict
    assert set(asdict(potential)) == {"parent", "decay", "amplitudes"}
    def energy(r):
        x = mp.mpf(parent.reference)/r
        return mp.mpf(parent.asymptote)+sum(mp.mpf(c)*x**mp.mpf(p)
            for p,c in zip(parent.powers,parent.coefficients))+x**mp.mpf(potential.decay)*sum(
                mp.mpf(c)*(1-x)**n for n,c in enumerate(amplitudes))
    for r in (.7,1.2,1.200000001,1.6,3.,20.):
        jet = potential.jet(r,6)
        for order,value in enumerate(jet):
            assert value == pytest.approx(float(mp.diff(energy,mp.mpf(r),order)),rel=2e-10,abs=1e-8)
        assert potential.derivatives(r).second == jet[2]
    with pytest.raises(ValueError):
        potential.jet(1.,True)
