from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gf import (
    BOHR_TO_ANGSTROM,
    cartesian_normal_modes_from_hessian,
    validate_hessian_ped_invariants,
)


def _equivalent_h2_contract():
    coordinates_bohr = np.asarray(((-1.3, 0.0, 0.0), (1.3, 0.0, 0.0)))
    masses = np.asarray((1.0, 1.0))
    b_matrix = np.asarray(((-1.0, 0.0, 0.0, 1.0, 0.0, 0.0),))
    sonic_hessian = np.asarray(((2.0,),))
    cartesian_hessian = b_matrix.T @ sonic_hessian @ b_matrix * BOHR_TO_ANGSTROM**2
    cartesian = cartesian_normal_modes_from_hessian(
        cartesian_hessian, masses, coordinates_bohr
    )
    sonic = SimpleNamespace(
        frequencies_cm=cartesian.frequencies_cm.copy(),
        modes_internal=np.ones((1, 1)),
        ped=SimpleNamespace(values=np.asarray([[100.0]]), labels=("R(H,H)",)),
    )
    return cartesian_hessian, masses, coordinates_bohr, sonic


def _complete_contract(coordinates_bohr: np.ndarray, masses_amu=None):
    masses = (
        np.ones(len(coordinates_bohr), dtype=float)
        if masses_amu is None
        else np.asarray(masses_amu, dtype=float)
    )
    dimension = 3 * len(masses)
    seed = np.arange(1, dimension * dimension + 1, dtype=float).reshape(dimension, dimension)
    hessian = seed.T @ seed * 1.0e-5
    cartesian = cartesian_normal_modes_from_hessian(hessian, masses, coordinates_bohr)
    count = cartesian.frequencies_cm.size
    sonic = SimpleNamespace(
        frequencies_cm=cartesian.frequencies_cm.copy(),
        modes_internal=np.eye(count),
        ped=SimpleNamespace(values=np.eye(count) * 100.0, labels=tuple(f"Q{i}" for i in range(count))),
    )
    return hessian, masses, coordinates_bohr, sonic


def test_hessian_ped_invariants_accept_complete_equivalent_representations():
    hessian, masses, coordinates, sonic = _equivalent_h2_contract()

    report = validate_hessian_ped_invariants(
        hessian, masses, coordinates, sonic, expected_mode_count=1
    )

    assert report.mode_count == 1
    assert report.cartesian_external_rank == 5
    assert report.ped_shape == (1, 1)
    assert report.maximum_frequency_difference_cm == pytest.approx(0.0)
    assert report.maximum_ped_sum_error_percent == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("coordinates", "masses", "mode_count", "external_rank"),
    (
        (
            np.asarray(((-0.7, 0.0, 0.0), (0.7, 0.0, 0.0))),
            np.asarray((1.0079, 1.0079)),
            1,
            5,
        ),
        (
            np.asarray(((-1.1, 0.0, 0.0), (1.1, 0.0, 0.0))),
            np.asarray((12.011, 15.9994)),
            1,
            5,
        ),
        (
            np.asarray(((-1.2, 0.0, 0.0), (0.0, 0.0, 0.0), (1.2, 0.0, 0.0))),
            np.asarray((15.9994, 12.011, 15.9994)),
            4,
            5,
        ),
        (
            np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.2, 0.9, 0.0))),
            np.asarray((15.9994, 1.0079, 1.0079)),
            3,
            6,
        ),
    ),
)
def test_hessian_ped_invariants_derive_linear_and_nonlinear_mode_counts(
    coordinates, masses, mode_count, external_rank
):
    hessian, masses, coordinates, sonic = _complete_contract(coordinates, masses)

    report = validate_hessian_ped_invariants(
        hessian,
        masses,
        coordinates,
        sonic,
        reported_cartesian_frequencies_cm=sonic.frequencies_cm,
    )

    assert report.mode_count == mode_count
    assert report.cartesian_external_rank == external_rank
    assert report.ped_shape == (mode_count, mode_count)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda sonic: setattr(sonic, "frequencies_cm", np.asarray([])), "incomplete"),
        (
            lambda sonic: setattr(sonic, "modes_internal", np.ones((1, 2))),
            "complete column",
        ),
        (
            lambda sonic: setattr(sonic, "modes_internal", np.zeros((1, 1))),
            "does not span",
        ),
        (
            lambda sonic: setattr(sonic.ped, "values", np.asarray([[np.nan]])),
            "NaN",
        ),
        (
            lambda sonic: setattr(sonic.ped, "values", np.asarray([[90.0]])),
            "PED is incomplete",
        ),
        (
            lambda sonic: setattr(sonic.ped, "values", np.asarray([[-100.0]])),
            "negative contribution",
        ),
    ),
)
def test_hessian_ped_invariants_reject_incomplete_or_nonfinite_data(mutation, message):
    hessian, masses, coordinates, sonic = _equivalent_h2_contract()
    mutation(sonic)

    with pytest.raises(ValueError, match=message):
        validate_hessian_ped_invariants(
            hessian, masses, coordinates, sonic, expected_mode_count=1
        )


def test_hessian_ped_invariants_reject_asymmetry_and_wrong_geometry_count():
    hessian, masses, coordinates, sonic = _equivalent_h2_contract()
    asymmetric = hessian.copy()
    asymmetric[0, 1] += 0.1

    with pytest.raises(ValueError, match="must be symmetric"):
        validate_hessian_ped_invariants(asymmetric, masses, coordinates, sonic)
    with pytest.raises(ValueError, match="declared vibrational mode count disagrees"):
        validate_hessian_ped_invariants(
            hessian, masses, coordinates, sonic, expected_mode_count=2
        )


@pytest.mark.parametrize(
    ("reported", "message"),
    (
        (np.asarray([1.0, 2.0]), "incomplete"),
        (np.asarray([123.0]), "disagree"),
        (np.asarray([np.nan]), "NaN"),
    ),
)
def test_hessian_ped_invariants_validate_reported_cartesian_frequencies(
    reported, message
):
    hessian, masses, coordinates, sonic = _equivalent_h2_contract()

    with pytest.raises(ValueError, match=message):
        validate_hessian_ped_invariants(
            hessian,
            masses,
            coordinates,
            sonic,
            reported_cartesian_frequencies_cm=reported,
        )
