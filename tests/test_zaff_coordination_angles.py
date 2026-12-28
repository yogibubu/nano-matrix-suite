"""Coordination-angle regressions, prepared for later remote execution."""
import math
import pytest
from matrix_zaff.coordination_angles import (
    COORDINATION_ANGLE_FORM, RationalAngleRadialFactor,
    compile_donor_coordination_angle, python_angle_records, seed_angle_potential,
)
from matrix_zaff.seed_runtime import _seed_local_valence_arrays


def donor(metal=57, pi=0.):
    return compile_donor_coordination_angle(
        (metal, 8, 1, 1), (0, 1, 2), (0, 2, 3), donor_pi_occupancy=pi,
    )


def test_donor_classes_are_element_general_and_not_pair_average_angles():
    for z in (57, 64, 71):
        record = donor(z)
        assert record["functional_form"] == COORDINATION_ANGLE_FORM
        assert record["theta0_radian"] == pytest.approx(math.acos(-1./3.))
        assert record["transfer"]["bonded_polarity_correction"] == "NEUTRAL_WITH_CM5"
    assert donor(pi=1.)["theta0_radian"] == pytest.approx(2.*math.pi/3.)
    assert donor(pi=2.) is None  # linear donors require a separate rule


def test_rational_factor_is_bounded_and_has_consistent_derivatives():
    factor = RationalAngleRadialFactor(2.)
    assert factor.value(2.) == .5
    assert 0. < factor.value(.1) < 1.
    assert factor.value(20.) < factor.value(2.)
    r, h = 2.3, 1.e-5
    d = factor.derivatives(r)
    assert d.first == pytest.approx((factor.value(r+h)-factor.value(r-h))/(2*h), rel=1.e-8)
    assert d.second == pytest.approx(
        (factor.derivatives(r+h).first-factor.derivatives(r-h).first)/(2*h), rel=1.e-7)


def test_rational_angles_are_evaluated_exactly_once_with_either_backend():
    rational = donor()
    legacy = {"atoms": [2, 1, 3], "theta0_radian": 1.8,
              "k_hartree_per_radian2": .1, "radial_factors": [
                  {"reference_distance_angstrom": 1., "covalent_radius_sum_angstrom": .9},
                  {"reference_distance_angstrom": 1., "covalent_radius_sum_angstrom": .9}]}
    model = {"angles": [rational, legacy], "torsions": []}
    assert python_angle_records(model, True) == (rational,)
    assert python_angle_records(model, False) == (rational, legacy)
    assert _seed_local_valence_arrays(model)[0].tolist() == [[2, 1, 3]]


def test_coordination_energy_has_no_geometry_reference_normalization():
    record = donor()
    assert all("reference_distance_angstrom" not in r for r in record["radial_factors"])
    potential = seed_angle_potential(record)
    theta0 = record["theta0_radian"]
    assert potential.energy(2.4, .97, theta0) == 0.
    theta = 2.2
    assert potential.energy(2.2, .97, theta) > potential.energy(2.8, .97, theta) > 0.
    for r in (2.2, 2.8):
        h = 1.e-5
        jet = potential.derivatives(r, .97, theta)
        fd = (potential.energy(r+h,.97,theta)-potential.energy(r-h,.97,theta))/(2*h)
        assert jet.gradient[0] == pytest.approx(fd, rel=1.e-7)
