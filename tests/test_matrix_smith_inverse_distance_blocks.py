from __future__ import annotations

from itertools import combinations, permutations, product

import numpy as np
import pytest

from matrix_chem import MolecularSymmetry, SymmetryOperation
from matrix_smith import (
    CompositeOnicDefinition,
    OnicGlobalAudit,
    build_inverse_distance_projector_block,
    composite_onic_definition_from_dict,
    composite_onic_definition_to_dict,
    evaluate_inverse_distance_projector_block,
    explicit_inverse_distance_projector_audit,
    inverse_distance_source_state,
    onic_reference_fingerprint,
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


def _m13_c3v_fixture(
) -> tuple[tuple[str, ...], np.ndarray, MolecularSymmetry, tuple[int, ...]]:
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
        inversions = sum(
            coordinate_permutation[left] > coordinate_permutation[right]
            for left in range(3)
            for right in range(left + 1, 3)
        )
        if coordinate_permutation == (0, 1, 2):
            label = "E"
        elif inversions % 2 == 0:
            rotation_count += 1
            label = f"C3z^{rotation_count}"
        else:
            reflection_count += 1
            label = f"sigma_v_3_{reflection_count}"
        records.append((label, rotation, _operation_mapping(array, rotation)))
    records.sort(key=lambda item: (item[0] != "E", item[0]))
    symmetry = MolecularSymmetry(
        point_group="C3v",
        operations=tuple(
            SymmetryOperation(
                label=label,
                rotation=tuple(tuple(float(value) for value in row) for row in rotation),
                permutation=mapping,
                max_deviation=0.0,
            )
            for label, rotation, mapping in records
        ),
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


@pytest.fixture(scope="module")
def m13_block_fixture():
    atoms, coordinates, symmetry, anchors = _m13_c3v_fixture()
    basis = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    block = build_inverse_distance_projector_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    return atoms, coordinates, symmetry, anchors, basis, block


def test_inverse_distance_source_rows_are_sparse_analytic_pair_derivatives() -> None:
    coordinates = np.asarray(
        ((0.1, -0.2, 0.3), (1.4, 0.5, -0.1), (-0.3, 1.1, 0.7), (0.4, -0.8, 1.6))
    )
    pairs = ((1, 4), (2, 3))
    state = inverse_distance_source_state(coordinates, pairs)
    dense_b = state.b_matrix.toarray()

    assert state.pairs_one_based == pairs
    assert state.b_matrix.shape == (2, 12)
    for row, pair in enumerate(pairs):
        supported_atoms = set(np.flatnonzero(np.any(dense_b[row].reshape(-1, 3), axis=1)) + 1)
        assert supported_atoms == set(pair)

    step = 1.0e-6
    for row in range(len(pairs)):
        for column in range(coordinates.size):
            plus = coordinates.copy().reshape(-1)
            minus = coordinates.copy().reshape(-1)
            plus[column] += step
            minus[column] -= step
            plus_value = inverse_distance_source_state(plus.reshape(-1, 3), pairs).values_inverse_angstrom[row]
            minus_value = inverse_distance_source_state(minus.reshape(-1, 3), pairs).values_inverse_angstrom[row]
            numerical = (plus_value - minus_value) / (2.0 * step)
            assert numerical == pytest.approx(dense_b[row, column], abs=2.0e-10)


def test_m13_inverse_distance_gate_has_exact_rank_nullity_and_c3v_content(
    m13_block_fixture,
) -> None:
    _atoms, coordinates, _symmetry, _anchors, basis, block = m13_block_fixture
    evaluation = evaluate_inverse_distance_projector_block(block, coordinates)

    assert block.source_count == 78
    assert block.target_rank == 33
    assert block.nullity == 45
    assert block.coefficient_operator.rows == 33
    assert block.coefficient_operator.columns == 78
    assert block.unit == "ANGSTROM"
    assert {irrep: block.irrep_labels.count(irrep) for irrep in set(block.irrep_labels)} == {
        "A1": 7,
        "A2": 4,
        "E": 22,
    }
    assert all(group.projector.storage == "IMPLICIT_FROM_COEFFICIENTS" for group in block.degeneracy_groups)
    assert evaluation.b_matrix.to_dense().shape == (33, 39)
    assert np.allclose(evaluation.coordinate_values_angstrom, 0.0, atol=1.0e-14)
    assert np.allclose(
        evaluation.b_matrix.to_dense(),
        basis.cartesian_from_q.T,
        atol=1.0e-12,
    )


def test_m13_small_explicit_projector_audit_agrees_with_cartesian_gram_route(
    m13_block_fixture,
) -> None:
    _atoms, coordinates, _symmetry, _anchors, basis, block = m13_block_fixture
    pairs = tuple(
        tuple(int(value) for value in source.rsplit("Pair", 1)[1].split("_"))
        for source in block.source_order
    )
    audit = explicit_inverse_distance_projector_audit(
        coordinates,
        pairs,
        expected_cartesian_projector=basis.cartesian_from_q @ basis.cartesian_from_q.T,
    )

    assert audit.source_count == 78
    assert audit.rank == 33
    assert sum(value > 0.5 for value in audit.eigenvalues) == 33
    assert sum(value < 0.5 for value in audit.eigenvalues) == 45
    assert audit.symmetry_residual < 1.0e-12
    assert audit.idempotency_residual < 1.0e-12
    assert audit.row_space_residual is not None and audit.row_space_residual < 1.0e-12


def test_frozen_inverse_distance_combinations_have_the_current_analytic_b_matrix(
    m13_block_fixture,
) -> None:
    _atoms, coordinates, _symmetry, _anchors, _basis, block = m13_block_fixture
    current = coordinates.copy()
    current[4] += (0.002, -0.001, 0.003)
    evaluation = evaluate_inverse_distance_projector_block(block, current)
    analytic = evaluation.b_matrix.to_dense()
    step = 2.0e-6

    for column in (0, 7, 14, 23, 38):
        plus = current.copy().reshape(-1)
        minus = current.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        plus_q = evaluate_inverse_distance_projector_block(
            block, plus.reshape(-1, 3)
        ).coordinate_values_angstrom
        minus_q = evaluate_inverse_distance_projector_block(
            block, minus.reshape(-1, 3)
        ).coordinate_values_angstrom
        numerical = (plus_q - minus_q) / (2.0 * step)
        assert np.allclose(numerical, analytic[:, column], atol=2.0e-9)


def test_inverse_distance_values_are_rigid_motion_invariant_and_b_is_covariant(
    m13_block_fixture,
) -> None:
    _atoms, coordinates, _symmetry, _anchors, _basis, block = m13_block_fixture
    angle = 0.37
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=float,
    )
    transformed = coordinates @ rotation.T + np.asarray((2.1, -0.7, 1.3))
    original = evaluate_inverse_distance_projector_block(block, coordinates)
    moved = evaluate_inverse_distance_projector_block(block, transformed)
    cartesian_rotation = np.kron(np.eye(len(coordinates)), rotation)

    assert np.allclose(moved.coordinate_values_angstrom, 0.0, atol=1.0e-12)
    assert np.allclose(
        moved.b_matrix.to_dense(),
        original.b_matrix.to_dense() @ cartesian_rotation.T,
        atol=1.0e-12,
    )


def test_inverse_distance_site_gauge_is_deterministic_and_relabelling_covariant(
    m13_block_fixture,
) -> None:
    atoms, coordinates, symmetry, anchors, _basis, block = m13_block_fixture
    repeated = build_inverse_distance_projector_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    assert repeated == block

    new_to_old = np.asarray((0, 5, 9, 2, 11, 7, 1, 12, 4, 8, 3, 10, 6), dtype=int)
    old_to_new = np.empty_like(new_to_old)
    old_to_new[new_to_old] = np.arange(len(new_to_old))
    relabelled_symmetry = MolecularSymmetry(
        point_group="C3v",
        operations=tuple(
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
        ),
        atom_classes=(),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    relabelled_block = build_inverse_distance_projector_block(
        tuple(atoms[index] for index in new_to_old),
        coordinates[new_to_old],
        symmetry=relabelled_symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=tuple(
            int(old_to_new[anchor - 1]) + 1 for anchor in anchors
        ),
    )
    original_b = evaluate_inverse_distance_projector_block(
        block, coordinates
    ).b_matrix.to_dense()
    relabelled_b = evaluate_inverse_distance_projector_block(
        relabelled_block, coordinates[new_to_old]
    ).b_matrix.to_dense()
    relabelling = np.zeros((39, 39), dtype=float)
    for new_index, old_index in enumerate(new_to_old):
        relabelling[
            3 * new_index : 3 * new_index + 3,
            3 * old_index : 3 * old_index + 3,
        ] = np.eye(3)

    assert relabelled_block.coordinate_identifiers == block.coordinate_identifiers
    assert np.allclose(relabelled_b, original_b @ relabelling.T, atol=1.0e-12)


def test_noncontiguous_substrate_has_no_derivative_support_outside_its_owned_block() -> None:
    atoms = ("H", "C", "Ne", "N", "O")
    coordinates = np.asarray(
        (
            (0.2, -0.1, 0.3),
            (1.5, 0.4, -0.2),
            (4.0, 4.0, 4.0),
            (-0.4, 1.3, 0.8),
            (0.6, -0.7, 1.7),
        )
    )
    subset = (5, 2, 4, 1)
    block = build_inverse_distance_projector_block(
        atoms,
        coordinates,
        symmetry=_c1_symmetry(len(atoms)),
        atom_indices_one_based=subset,
        site_anchor_atom_indices_one_based=(5, 2, 4),
    )
    evaluation = evaluate_inverse_distance_projector_block(block, coordinates)
    outside_columns = slice(6, 9)

    assert block.source_order == (
        "SUB1.Pair0001_0002",
        "SUB1.Pair0001_0004",
        "SUB1.Pair0001_0005",
        "SUB1.Pair0002_0004",
        "SUB1.Pair0002_0005",
        "SUB1.Pair0004_0005",
    )
    assert np.allclose(evaluation.b_matrix.to_dense()[:, outside_columns], 0.0)
    moved_outside = coordinates.copy()
    moved_outside[2] += (0.5, -0.4, 0.3)
    assert np.allclose(
        evaluate_inverse_distance_projector_block(
            block, moved_outside
        ).coordinate_values_angstrom,
        0.0,
        atol=1.0e-14,
    )


def test_production_builder_never_calls_dense_source_projector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    atoms, coordinates, symmetry, anchors = _m13_c3v_fixture()

    def forbidden_pinv(*_args, **_kwargs):
        raise AssertionError("production inverse-distance construction called pinv")

    monkeypatch.setattr(np.linalg, "pinv", forbidden_pinv)
    block = build_inverse_distance_projector_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )

    assert block.source_count == 78
    assert not any(
        group.projector.storage == "DENSE" for group in block.degeneracy_groups
    )


def test_explicit_projector_audit_is_bounded_and_incomplete_sources_fail(
    m13_block_fixture,
) -> None:
    atoms, coordinates, symmetry, anchors, _basis, block = m13_block_fixture
    pairs = tuple(combinations(range(1, 14), 2))
    with pytest.raises(ValueError, match="limited to 50 pairs"):
        explicit_inverse_distance_projector_audit(
            coordinates,
            pairs,
            maximum_source_count=50,
        )
    with pytest.raises(ValueError, match="not a complete internal chart"):
        build_inverse_distance_projector_block(
            atoms,
            coordinates,
            symmetry=symmetry,
            atom_indices_one_based=tuple(range(1, 14)),
            site_anchor_atom_indices_one_based=anchors,
            pairs_one_based=tuple(
                tuple(int(value) for value in source.rsplit("Pair", 1)[1].split("_"))
                for source in block.source_order[:20]
            ),
        )


def test_inverse_distance_block_round_trips_in_a_passing_composite_contract(
    m13_block_fixture,
) -> None:
    _atoms, coordinates, _symmetry, _anchors, _basis, block = m13_block_fixture
    reference = tuple(tuple(float(value) for value in row) for row in coordinates)
    definition = CompositeOnicDefinition(
        orientation="SONIC",
        atom_indices_one_based=tuple(range(1, 14)),
        reference_coordinates_angstrom=reference,
        reference_fingerprint_sha256=onic_reference_fingerprint(range(1, 14), reference),
        blocks=(block,),
        global_audit=OnicGlobalAudit(
            status="PASS",
            cartesian_dimension=39,
            external_mode_count=6,
            target_rank=33,
            evaluated_rank=33,
            nullity=6,
            covariance_residual=block.diagnostics.covariance_residual,
            condition_number=block.diagnostics.condition_number,
        ),
        provenance=("M13_INVERSE_DISTANCE_TEST",),
    )

    restored = composite_onic_definition_from_dict(
        composite_onic_definition_to_dict(definition)
    )
    assert restored == definition
