from __future__ import annotations

import numpy as np

from matrix_trinity import primitive_b_matrix_from_manifest, transform_cartesian_hessian


def test_trinity_owns_cartesian_to_primitive_harmonic_transform() -> None:
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.80, 0.0, 0.0], [-0.45, 1.74, 0.0]], dtype=float
    )
    masses = np.asarray([15.9949, 1.0078, 1.0078])
    hessian = np.eye(9) * 0.2
    manifest = {
        "coordinates": {
            "R": [[1, 2], [1, 3]],
            "A": [[2, 1, 3]],
            "SOOP": [],
            "D_exocyclic": [],
        }
    }
    result = transform_cartesian_hessian(hessian, coordinates, masses, manifest)
    assert result.b_matrix.shape == (3, 9)
    assert result.primitive_labels == ("R(1,2)", "R(1,3)", "A(2,1,3)")
    assert result.redundant_hessian.primitive_rank == 3
    assert np.allclose(
        result.redundant_hessian.force_constants,
        result.redundant_hessian.force_constants.T,
    )


def test_linear_molecule_uses_two_component_bends_and_rank_3n_minus_5() -> None:
    coordinates = np.asarray(
        [[-2.0, 0.0, 0.0], [-0.7, 0.0, 0.0], [0.7, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    manifest = {"coordinates": {
        "R": [[1, 2], [2, 3], [3, 4]], "A": [],
        "L": [{"atoms": [1, 2, 3]}, {"atoms": [2, 3, 4]}],
        "SOOP": [], "D": [],
    }}
    result = transform_cartesian_hessian(
        np.eye(12), coordinates, np.asarray([1.0, 12.0, 12.0, 1.0]), manifest
    )
    assert result.b_matrix.shape == (7, 12)
    assert result.redundant_hessian.primitive_rank == 7
    assert result.primitive_labels[-4:] == (
        "Lx(1,2,3)", "Ly(1,2,3)", "Lx(2,3,4)", "Ly(2,3,4)"
    )


def test_proper_dihedral_row_is_finite_and_translation_free() -> None:
    coordinates = np.asarray(
        [[0.0, 1.0, 0.2], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.4, 0.8, 0.7]]
    )
    matrix, labels = primitive_b_matrix_from_manifest(
        coordinates, {"coordinates": {"R": [], "A": [], "L": [], "SOOP": [], "D": [[1, 2, 3, 4]]}}
    )
    assert labels == ("D(1,2,3,4)",)
    assert np.all(np.isfinite(matrix))
    assert np.linalg.norm(matrix) > 0.0
    assert np.max(np.abs(matrix.reshape(4, 3).sum(axis=0))) < 1.0e-9


def test_soop_manifest_uses_the_frozen_smith_covector_contract() -> None:
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.4]]
    )
    matrix, labels = primitive_b_matrix_from_manifest(
        coordinates,
        {"coordinates": {
            "R": [], "A": [], "L": [], "D": [],
            "SOOP": [{"center": 1, "moving": 4, "plane": [1, 2, 3]}],
        }},
    )
    expected = np.zeros((4, 3))
    expected[3, 2] = 1.0
    assert labels == ("SOOP(1;4|2,3)",)
    assert np.array_equal(matrix.reshape(4, 3), expected)
