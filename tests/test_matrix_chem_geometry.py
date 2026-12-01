from __future__ import annotations

import numpy as np
import pytest

from matrix_chem import (
    GEOMETRY_ATOM_ORDER_CHANGE,
    GEOMETRY_IDENTICAL,
    GEOMETRY_REFLECTION,
    GEOMETRY_RIGID_FRAME_ONLY,
    GEOMETRY_TRUE_CHANGE,
    build_geometry_identity_certificate,
    isotropic_cartesian_limits,
    perceive_aromatic_ring_atoms,
    rigid_geometry_max_error,
    validate_rigid_geometry,
)


_ASYMMETRIC_3D = np.asarray(
    (
        (0.0, 0.0, 0.0),
        (1.2, 0.1, -0.2),
        (-0.3, 1.4, 0.2),
        (0.2, -0.4, 1.7),
    )
)


def test_geometry_identity_classifies_exact_and_proper_rigid_frames() -> None:
    atoms = ("C", "N", "O", "H")
    exact = build_geometry_identity_certificate(
        atoms, _ASYMMETRIC_3D, atoms, _ASYMMETRIC_3D.copy()
    )
    rotation = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    moved = _ASYMMETRIC_3D @ rotation + np.asarray((4.0, -2.0, 0.7))
    rigid = build_geometry_identity_certificate(atoms, _ASYMMETRIC_3D, atoms, moved)

    assert exact.relation == GEOMETRY_IDENTICAL
    assert rigid.relation == GEOMETRY_RIGID_FRAME_ONLY
    assert rigid.pair_distance_max_error_angstrom < 1.0e-12
    assert rigid.proper_alignment_max_error_angstrom < 1.0e-12


def test_geometry_identity_rejects_order_reflection_and_deformation() -> None:
    atoms = ("C", "N", "O", "H")
    reordered = build_geometry_identity_certificate(
        atoms,
        _ASYMMETRIC_3D,
        ("N", "C", "O", "H"),
        _ASYMMETRIC_3D[[1, 0, 2, 3]],
    )
    reflected_coordinates = _ASYMMETRIC_3D.copy()
    reflected_coordinates[:, 0] *= -1.0
    reflected = build_geometry_identity_certificate(
        atoms, _ASYMMETRIC_3D, atoms, reflected_coordinates
    )
    distorted_coordinates = _ASYMMETRIC_3D.copy()
    distorted_coordinates[3, 2] += 0.02
    distorted = build_geometry_identity_certificate(
        atoms, _ASYMMETRIC_3D, atoms, distorted_coordinates
    )

    assert reordered.relation == GEOMETRY_ATOM_ORDER_CHANGE
    assert reflected.relation == GEOMETRY_REFLECTION
    assert reflected.orthogonal_determinant < 0.0
    assert distorted.relation == GEOMETRY_TRUE_CHANGE


def test_rigid_geometry_validation_is_batch_rotation_translation_invariant() -> None:
    reference = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.9572, 0.0, 0.0),
            (-0.2399872, 0.9266272, 0.0),
        )
    )
    rotation = np.asarray(
        (
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    copies = np.stack((reference, reference @ rotation.T + (3.0, -2.0, 0.5)))

    assert validate_rigid_geometry(reference, copies) < 1.0e-12
    assert rigid_geometry_max_error(reference, copies) < 1.0e-12


def test_rigid_geometry_validation_rejects_distorted_copy() -> None:
    reference = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    distorted = np.asarray(((0.0, 0.0, 0.0), (1.1, 0.0, 0.0)))

    with pytest.raises(ValueError, match="rigid-geometry contract violated"):
        validate_rigid_geometry(reference, distorted, tolerance_angstrom=0.01)


def test_isotropic_cartesian_limits_have_equal_physical_spans() -> None:
    coordinates = np.asarray(((0.0, -1.0, 3.0), (8.0, 1.0, 4.0)))

    limits = isotropic_cartesian_limits(coordinates)
    spans = [upper - lower for lower, upper in limits]

    assert spans == pytest.approx((8.8, 8.8, 8.8))
    assert [0.5 * (lower + upper) for lower, upper in limits] == pytest.approx(
        (4.0, 0.0, 3.5)
    )


def test_geometry_first_aromatic_ring_perception_returns_atom_tuples() -> None:
    angles = np.arange(6, dtype=float) * np.pi / 3.0
    carbon = np.column_stack(
        (1.40 * np.cos(angles), 1.40 * np.sin(angles), np.zeros(6))
    )
    hydrogen = np.column_stack(
        (2.48 * np.cos(angles), 2.48 * np.sin(angles), np.zeros(6))
    )

    rings = perceive_aromatic_ring_atoms(
        np.vstack((carbon, hydrogen)),
        (6,) * 6 + (1,) * 6,
    )

    assert {frozenset(ring) for ring in rings} == {frozenset(range(6))}
