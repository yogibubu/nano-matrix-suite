from __future__ import annotations

import numpy as np
import pytest

from matrix_chem import MolecularGeometry
from matrix_link import (
    assign_mode_irreps_by_overlap,
    distort_index_two_transition_state,
    fit_pure_mode_displacement,
)


GEOMETRY = MolecularGeometry(
    atoms=("O", "H", "H"),
    coordinates_angstrom=np.asarray(
        ((0.0, 0.0, 0.0), (0.8, 0.6, 0.0), (-0.8, 0.6, 0.0))
    ),
)
FREQUENCIES = np.asarray((-900.0, -40.0, 1200.0))
MODES = np.asarray(
    (
        (0.0, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, -0.1, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.5),
        (0.0, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0),
    )
)
IRREPS = ("A'", "A''", "A'")


def test_exact_mode_irreps_are_assigned_globally_by_overlap() -> None:
    exact = np.asarray(((0.0, 1.0), (1.0, 0.0)))
    printed = np.asarray(((1.0, 0.01), (0.01, 1.0)))

    labels, overlaps = assign_mode_irreps_by_overlap(
        exact,
        printed,
        ("A'", "A''"),
    )

    assert labels == ("A''", "A'")
    assert np.all(overlaps > 0.999)


def test_exact_mode_irrep_assignment_rejects_ambiguous_vectors() -> None:
    with pytest.raises(ValueError, match="below the required"):
        assign_mode_irreps_by_overlap(
            np.eye(2),
            np.asarray(((1.0, 1.0), (1.0, -1.0))),
            ("A'", "A''"),
        )


def test_ts_symmetry_lowering_requires_explicit_consent() -> None:
    with pytest.raises(PermissionError, match="explicit request"):
        distort_index_two_transition_state(
            GEOMETRY,
            frequencies_cm=FREQUENCIES,
            normal_modes=MODES,
            irreps=IRREPS,
            point_group="Cs",
            maximum_atom_displacement_angstrom=0.05,
        )


def test_ts_symmetry_lowering_selects_only_non_total_imaginary_mode() -> None:
    original = GEOMETRY.coordinates_angstrom.copy()
    result = distort_index_two_transition_state(
        GEOMETRY,
        frequencies_cm=FREQUENCIES,
        normal_modes=MODES,
        irreps=IRREPS,
        point_group="Cs",
        maximum_atom_displacement_angstrom=0.05,
        direction=-1,
        allow_symmetry_lowering=True,
    )

    assert result.mode_index == 2
    assert result.irrep == "A''"
    assert result.frequency_cm == -40.0
    assert result.direction == -1
    assert np.array_equal(GEOMETRY.coordinates_angstrom, original)
    displacement = result.geometry.coordinates_angstrom - original
    assert np.max(np.linalg.norm(displacement, axis=1)) == pytest.approx(0.05)
    assert np.max(np.abs(displacement[:, :2])) == pytest.approx(0.0)


def test_ts_symmetry_lowering_rejects_non_index_two_stationary_point() -> None:
    with pytest.raises(ValueError, match="exactly two imaginary modes"):
        distort_index_two_transition_state(
            GEOMETRY,
            frequencies_cm=(-900.0, 40.0, 1200.0),
            normal_modes=MODES,
            irreps=IRREPS,
            point_group="Cs",
            maximum_atom_displacement_angstrom=0.05,
            allow_symmetry_lowering=True,
        )


def test_pure_mode_fit_is_invariant_to_rigid_reorientation() -> None:
    source = GEOMETRY.coordinates_angstrom
    mode = MODES[1].reshape((-1, 3))
    angle = 0.37
    rotation = np.asarray(
        ((np.cos(angle), -np.sin(angle), 0.0),
         (np.sin(angle), np.cos(angle), 0.0),
         (0.0, 0.0, 1.0))
    )
    target = (source - 0.05 * mode) @ rotation + np.asarray((2.0, -1.0, 0.3))

    fit = fit_pure_mode_displacement(source, target, mode)

    assert fit.success
    assert abs(fit.amplitude) == pytest.approx(0.05, abs=1.0e-9)
    assert fit.rms_residual_angstrom < 1.0e-10
    assert fit.relative_residual < 1.0e-8


def test_pure_mode_fit_reports_an_orthogonal_distortion() -> None:
    source = GEOMETRY.coordinates_angstrom
    mode = MODES[1].reshape((-1, 3))
    target = source - 0.05 * mode
    target[1, 0] += 0.01

    fit = fit_pure_mode_displacement(source, target, mode)

    assert fit.rms_residual_angstrom > 1.0e-4
    assert fit.relative_residual > 1.0e-2
