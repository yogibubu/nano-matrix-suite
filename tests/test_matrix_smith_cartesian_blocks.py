from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest

from matrix_chem import (
    MolecularGeometry,
    MolecularSymmetry,
    SymmetryOperation,
    analyze_molecular_symmetry,
)
from matrix_smith import (
    build_symmetry_adapted_cartesian_block,
    symmetry_adapted_cartesian_basis,
)


def _c1_symmetry(natoms: int) -> MolecularSymmetry:
    return MolecularSymmetry(
        point_group="C1",
        operations=(
            SymmetryOperation(
                label="E",
                rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                permutation=tuple(range(1, natoms + 1)),
                max_deviation=0.0,
            ),
        ),
        atom_classes=tuple((atom,) for atom in range(1, natoms + 1)),
        max_deviation=0.0,
        mean_deviation=0.0,
    )


def _coordinate_permutation_matrix(permutation: tuple[int, ...]) -> np.ndarray:
    matrix = np.zeros((3, 3), dtype=float)
    for row, column in enumerate(permutation):
        matrix[row, column] = 1.0
    return matrix


def _operation_mapping(coordinates: np.ndarray, rotation: np.ndarray) -> tuple[int, ...]:
    mapping: list[int] = []
    for coordinate in coordinates:
        residuals = np.linalg.norm(coordinate - coordinates @ rotation.T, axis=1)
        target = int(np.argmin(residuals))
        assert residuals[target] < 1.0e-12
        mapping.append(target + 1)
    return tuple(mapping)


def _cuboctahedral_c3v_fixture() -> tuple[tuple[str, ...], np.ndarray, MolecularSymmetry, tuple[int, ...]]:
    coordinates: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for zero_axis in range(3):
        for signs in product((-1.0, 1.0), repeat=2):
            coordinate: list[float] = []
            sign_index = 0
            for axis in range(3):
                if axis == zero_axis:
                    coordinate.append(0.0)
                else:
                    coordinate.append(signs[sign_index])
                    sign_index += 1
            coordinates.append(tuple(coordinate))
    array = np.asarray(coordinates, dtype=float)
    records: list[tuple[str, np.ndarray, tuple[int, ...]]] = []
    rotation_count = 0
    reflection_count = 0
    for coordinate_permutation in permutations(range(3)):
        rotation = _coordinate_permutation_matrix(coordinate_permutation)
        inversion_count = sum(
            coordinate_permutation[left] > coordinate_permutation[right]
            for left in range(3)
            for right in range(left + 1, 3)
        )
        if coordinate_permutation == (0, 1, 2):
            label = "E"
        elif inversion_count % 2 == 0:
            rotation_count += 1
            label = f"C3z^{rotation_count}"
        else:
            reflection_count += 1
            label = f"sigma_v_3_{reflection_count}"
        records.append((label, rotation, _operation_mapping(array, rotation)))
    records.sort(key=lambda item: (item[0] != "E", item[0]))
    operations = tuple(
        SymmetryOperation(
            label=label,
            rotation=tuple(tuple(float(value) for value in row) for row in rotation),
            permutation=mapping,
            max_deviation=0.0,
        )
        for label, rotation, mapping in records
    )
    symmetry = MolecularSymmetry(
        point_group="C3v",
        operations=operations,
        atom_classes=(),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    anchors = tuple(
        index + 1
        for index, coordinate in enumerate(array)
        if np.all(coordinate >= 0.0) and np.count_nonzero(coordinate) == 2
    )
    return ("Fe",) + ("C",) * 12, array, symmetry, anchors


@pytest.mark.parametrize(
    ("atoms", "coordinates", "expected_external", "expected_linearity", "expected_rank"),
    (
        (("He",), ((0.0, 0.0, 0.0),), 3, "MONATOMIC", 0),
        (("H", "H"), ((0.0, 0.0, -0.4), (0.0, 0.0, 0.4)), 5, "LINEAR", 1),
        (
            ("O", "H", "H"),
            ((0.0, 0.0, 0.0), (0.75, 0.0, 0.5), (-0.75, 0.0, 0.5)),
            6,
            "NONLINEAR",
            3,
        ),
    ),
)
def test_cartesian_kernel_removes_external_modes_exactly_once(
    atoms,
    coordinates,
    expected_external,
    expected_linearity,
    expected_rank,
) -> None:
    basis = symmetry_adapted_cartesian_basis(
        atoms,
        np.asarray(coordinates),
        symmetry=_c1_symmetry(len(atoms)),
    )

    assert basis.external_mode_count == expected_external
    assert basis.linearity == expected_linearity
    assert basis.target_rank == expected_rank
    assert basis.cartesian_from_q.shape == (3 * len(atoms), expected_rank)


def test_c3_real_e_isotypic_projector_is_normalized_once() -> None:
    """C3's real E irrep is a conjugate pair, not a complex 2-D irrep."""

    root_three_over_two = np.sqrt(3.0) / 2.0
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.30),
            (1.0, 0.0, -0.10),
            (-0.5, root_three_over_two, -0.10),
            (-0.5, -root_three_over_two, -0.10),
        )
    )
    operations = []
    for power, angle in enumerate((0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)):
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.asarray(
            ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0))
        )
        operations.append(
            SymmetryOperation(
                label="E" if power == 0 else f"C3z^{power}",
                rotation=tuple(tuple(float(value) for value in row) for row in rotation),
                permutation=_operation_mapping(coordinates, rotation),
                max_deviation=0.0,
            )
        )
    symmetry = MolecularSymmetry(
        point_group="C3",
        operations=tuple(operations),
        atom_classes=(),
        max_deviation=0.0,
        mean_deviation=0.0,
    )

    basis = symmetry_adapted_cartesian_basis(
        ("N", "H", "H", "H"),
        coordinates,
        symmetry=symmetry,
    )

    assert basis.target_rank == 6
    assert tuple(
        (item.irrep, item.dimension, item.multiplicity)
        for item in basis.irrep_subspaces
    ) == (("A", 1, 2), ("E", 2, 2))
    for subspace in basis.irrep_subspaces:
        np.testing.assert_allclose(
            subspace.projector @ subspace.projector,
            subspace.projector,
            atol=5.0e-10,
            rtol=0.0,
        )
    assert basis.projector_residual < 5.0e-10


@pytest.mark.parametrize(
    ("atoms", "expected_physical", "expected_computational", "expected_irrep"),
    (
        (("H", "H"), "Dinfh", "D6h", "A1g"),
        (("H", "Cl"), "Cinfv", "C6v", "A1"),
    ),
)
def test_linear_infinite_groups_use_a_closed_finite_computational_subgroup(
    atoms,
    expected_physical,
    expected_computational,
    expected_irrep,
) -> None:
    coordinates = np.asarray(((0.0, 0.0, -0.5), (0.0, 0.0, 0.5)))
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=atoms,
            coordinates_angstrom=coordinates,
            comment="linear computational subgroup",
        ),
        distance_tolerance=1.0e-6,
        inertia_tolerance=1.0e-6,
        max_rotation_order=6,
    )

    basis = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
    )

    assert symmetry.point_group == expected_physical
    assert basis.physical_point_group == expected_physical
    assert basis.point_group == expected_computational
    assert basis.target_rank == 1
    assert basis.irreps == (expected_irrep,)
    assert len(basis.operation_labels) == (24 if expected_physical == "Dinfh" else 12)
    assert basis.covariance_residual < 5.0e-8


def test_cuboctahedral_site_block_keeps_complete_c3v_isotypic_subspaces() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    basis = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )

    assert basis.target_rank == 33
    assert {irrep: basis.irreps.count(irrep) for irrep in set(basis.irreps)} == {
        "A1": 7,
        "A2": 4,
        "E": 22,
    }
    assert tuple(
        (subspace.irrep, subspace.dimension, subspace.multiplicity)
        for subspace in basis.irrep_subspaces
    ) == (("A1", 1, 7), ("A2", 1, 4), ("E", 2, 11))
    assert basis.projector_residual < 5.0e-8
    assert basis.covariance_residual < 5.0e-8
    e_subspace = next(item for item in basis.irrep_subspaces if item.irrep == "E")
    assert len(e_subspace.column_indices) % e_subspace.dimension == 0
    for representation in e_subspace.representation_matrices:
        assert np.allclose(
            representation @ representation.T,
            np.eye(len(e_subspace.column_indices)),
            atol=5.0e-8,
        )

    block = build_symmetry_adapted_cartesian_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    assert block.target_rank == 33
    assert block.site_frame is not None
    assert block.site_frame.anchor_atom_indices_one_based == anchors
    assert block.second_derivative_status == "GENERAL_SPARSE_B_PRIME"
    assert {group.irrep for group in block.degeneracy_groups} == {"A1", "A2", "E"}


def test_near_degenerate_projector_is_stable_across_rank_tolerances() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    references = []
    signatures = []
    for absolute, relative in (
        (1.0e-12, 1.0e-10),
        (1.0e-10, 1.0e-8),
        (1.0e-8, 1.0e-6),
    ):
        basis = symmetry_adapted_cartesian_basis(
            atoms,
            coordinates,
            symmetry=symmetry,
            site_anchor_atom_indices_one_based=anchors,
            require_site_anchor=True,
            rank_absolute_tolerance=absolute,
            rank_relative_tolerance=relative,
        )
        references.append(basis.cartesian_from_q @ basis.cartesian_from_q.T)
        signatures.append(
            tuple(
                (item.irrep, item.dimension, item.multiplicity)
                for item in basis.irrep_subspaces
            )
        )
    assert signatures[0] == signatures[1] == signatures[2]
    for projector in references[1:]:
        np.testing.assert_allclose(projector, references[0], atol=2.0e-10, rtol=0.0)

    nearly_symmetric = coordinates.copy()
    nearly_symmetric[0] += np.asarray((2.0e-10, -3.0e-10, 1.0e-10))
    perturbed = symmetry_adapted_cartesian_basis(
        atoms,
        nearly_symmetric,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    perturbed_projector = perturbed.cartesian_from_q @ perturbed.cartesian_from_q.T
    assert perturbed.target_rank == 33
    assert tuple(
        (item.irrep, item.dimension, item.multiplicity)
        for item in perturbed.irrep_subspaces
    ) == signatures[0]
    np.testing.assert_allclose(
        perturbed_projector, references[0], atol=2.0e-9, rtol=0.0
    )


def test_cartesian_subset_must_be_closed_under_every_retained_operation() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    with pytest.raises(ValueError, match="not closed"):
        symmetry_adapted_cartesian_basis(
            atoms,
            coordinates,
            symmetry=symmetry,
            atom_indices_one_based=(1, anchors[0], anchors[1]),
            site_anchor_atom_indices_one_based=(1, anchors[0], anchors[1]),
            require_site_anchor=True,
        )


def test_cartesian_linear_coordinate_map_has_exact_constant_first_derivative() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    basis = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    b_matrix = basis.cartesian_from_q.T
    trial_q = np.linspace(-0.02, 0.03, basis.target_rank)
    displacement = basis.cartesian_from_q @ trial_q

    assert np.allclose(b_matrix @ displacement, trial_q, atol=1.0e-12)
    step = 1.0e-6
    coordinate_index = 7
    cartesian_index = 11
    plus = b_matrix @ (displacement + step * np.eye(len(displacement))[cartesian_index])
    minus = b_matrix @ (displacement - step * np.eye(len(displacement))[cartesian_index])
    numerical_derivative = (plus[coordinate_index] - minus[coordinate_index]) / (2.0 * step)
    assert numerical_derivative == pytest.approx(b_matrix[coordinate_index, cartesian_index])


def test_cartesian_internal_projector_is_covariant_under_global_rotation() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    original = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    angle = 0.419
    axis = np.asarray((1.0, -2.0, 0.7), dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    cosine, sine = np.cos(angle), np.sin(angle)
    one_minus_cosine = 1.0 - cosine
    rotation = np.asarray(
        (
            (cosine + x * x * one_minus_cosine, x * y * one_minus_cosine - z * sine, x * z * one_minus_cosine + y * sine),
            (y * x * one_minus_cosine + z * sine, cosine + y * y * one_minus_cosine, y * z * one_minus_cosine - x * sine),
            (z * x * one_minus_cosine - y * sine, z * y * one_minus_cosine + x * sine, cosine + z * z * one_minus_cosine),
        )
    )
    rotated_coordinates = coordinates @ rotation.T
    rotated_operations = tuple(
        SymmetryOperation(
            label=operation.label,
            rotation=tuple(
                tuple(float(value) for value in row)
                for row in rotation @ np.asarray(operation.rotation) @ rotation.T
            ),
            permutation=operation.permutation,
            max_deviation=0.0,
        )
        for operation in symmetry.operations
    )
    rotated = symmetry_adapted_cartesian_basis(
        atoms,
        rotated_coordinates,
        symmetry=MolecularSymmetry("C3v", rotated_operations, (), 0.0, 0.0),
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    cartesian_rotation = np.kron(np.eye(len(atoms)), rotation)
    original_projector = original.cartesian_from_q @ original.cartesian_from_q.T
    rotated_projector = rotated.cartesian_from_q @ rotated.cartesian_from_q.T

    assert np.allclose(
        rotated_projector,
        cartesian_rotation @ original_projector @ cartesian_rotation.T,
        atol=5.0e-8,
    )


def test_cartesian_site_gauge_is_deterministic_and_atom_relabelling_covariant() -> None:
    atoms, coordinates, symmetry, anchors = _cuboctahedral_c3v_fixture()
    original = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    repeated_block = build_symmetry_adapted_cartesian_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    assert repeated_block == build_symmetry_adapted_cartesian_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )

    new_to_old = np.asarray((0, 5, 9, 2, 11, 7, 1, 12, 4, 8, 3, 10, 6), dtype=int)
    old_to_new = np.empty_like(new_to_old)
    old_to_new[new_to_old] = np.arange(len(new_to_old))
    relabelled_operations = tuple(
        SymmetryOperation(
            label=operation.label,
            rotation=operation.rotation,
            permutation=tuple(
                int(old_to_new[operation.permutation[old_index] - 1]) + 1
                for old_index in new_to_old
            ),
            max_deviation=operation.max_deviation,
        )
        for operation in symmetry.operations
    )
    relabelled = symmetry_adapted_cartesian_basis(
        tuple(atoms[index] for index in new_to_old),
        coordinates[new_to_old],
        symmetry=MolecularSymmetry("C3v", relabelled_operations, (), 0.0, 0.0),
        site_anchor_atom_indices_one_based=tuple(
            int(old_to_new[anchor - 1]) + 1 for anchor in anchors
        ),
        require_site_anchor=True,
    )
    relabelling = np.zeros((3 * len(atoms), 3 * len(atoms)), dtype=float)
    for new_index, old_index in enumerate(new_to_old):
        relabelling[
            3 * new_index : 3 * new_index + 3,
            3 * old_index : 3 * old_index + 3,
        ] = np.eye(3)
    original_projector = original.cartesian_from_q @ original.cartesian_from_q.T
    relabelled_projector = relabelled.cartesian_from_q @ relabelled.cartesian_from_q.T
    assert np.allclose(
        relabelled_projector,
        relabelling @ original_projector @ relabelling.T,
        atol=5.0e-8,
    )
