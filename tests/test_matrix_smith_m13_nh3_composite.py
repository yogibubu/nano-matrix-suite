from __future__ import annotations

from itertools import permutations, product
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import MolecularSymmetry, SymmetryOperation
from matrix_smith import (
    CompositeOnicDefinition,
    FrozenGIC,
    GICDefinition,
    GICPointGroupOperation,
    GICPrimitive,
    SparseBMatrix,
    audit_composite_onic_jacobian,
    build_audited_composite_onic_definition,
    build_exponential_map_relative_pose_block,
    build_inverse_distance_projector_block,
    build_natural_internal_block,
    build_symmetry_adapted_cartesian_block,
    composite_onic_definition_from_dict,
    composite_onic_definition_to_dict,
    evaluate_exponential_map_relative_pose_block,
    evaluate_inverse_distance_projector_block,
    evaluate_natural_internal_block,
    evaluate_symmetry_adapted_cartesian_block,
    explicit_inverse_distance_projector_audit,
    read_onic_block_contract_from_xyzin,
    symmetrize_gic_definition,
    symmetry_adapted_cartesian_basis,
    write_onic_block_contract,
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


def _m13_nh3_fixture() -> tuple[
    tuple[str, ...],
    np.ndarray,
    MolecularSymmetry,
    tuple[GICPointGroupOperation, ...],
    tuple[int, ...],
]:
    substrate: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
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
            substrate.append(tuple(coordinate))
    substrate_array = np.asarray(substrate, dtype=float)
    face = np.asarray(((1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)))
    face_center = np.mean(face, axis=0)
    normal = np.ones(3, dtype=float) / np.sqrt(3.0)
    nitrogen = face_center + 1.8 * normal
    hydrogen_directions = np.asarray(
        ((2.0, -1.0, -1.0), (-1.0, 2.0, -1.0), (-1.0, -1.0, 2.0))
    ) / np.sqrt(6.0)
    hydrogens = nitrogen + 0.38 * normal + 0.90 * hydrogen_directions
    coordinates = np.vstack((substrate_array, nitrogen, hydrogens))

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
        records.append((label, rotation, _operation_mapping(coordinates, rotation)))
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
    gic_operations = tuple(
        GICPointGroupOperation(
            label=operation.label,
            rotation=operation.rotation,
            permutation=operation.permutation,
        )
        for operation in operations
    )
    symmetry = MolecularSymmetry("C3v", operations, (), 0.0, 0.0)
    anchors = tuple(
        index + 1
        for index, coordinate in enumerate(substrate_array)
        if np.all(coordinate >= 0.0) and np.count_nonzero(coordinate) == 2
    )
    atoms = ("Fe",) + ("C",) * 12 + ("N", "H", "H", "H")
    return atoms, coordinates, symmetry, gic_operations, anchors


def _unsymmetrized_definition(
    coordinates: np.ndarray,
    primitives: tuple[GICPrimitive, ...],
    *,
    point_group: str,
) -> GICDefinition:
    return GICDefinition(
        backend="m13-nh3-reference-fixture.v1",
        point_group=point_group,
        symmetrize=False,
        target_rank=len(primitives),
        rank=len(primitives),
        candidate_count=len(primitives),
        reference_coordinates_angstrom=tuple(
            tuple(float(value) for value in row) for row in coordinates
        ),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{index:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for index, primitive in enumerate(primitives, start=1)
        ),
    )


def _nh3_natural_definition(
    coordinates: np.ndarray,
    operations: tuple[GICPointGroupOperation, ...],
) -> GICDefinition:
    local_coordinates = coordinates[13:]
    local_operations = tuple(
        GICPointGroupOperation(
            label=operation.label,
            rotation=operation.rotation,
            permutation=tuple(atom - 13 for atom in operation.permutation[13:]),
        )
        for operation in operations
    )
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index:03d}",
            name=f"Str{index:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, hydrogen),
        )
        for index, hydrogen in enumerate((2, 3, 4), start=1)
    ) + tuple(
        GICPrimitive(
            identifier=f"P{index:03d}",
            name=f"Bend{index - 3:04d}",
            family="BEND",
            function="A",
            atoms=(left, 1, right),
        )
        for index, (left, right) in enumerate(((2, 3), (3, 4), (4, 2)), start=4)
    )
    return symmetrize_gic_definition(
        _unsymmetrized_definition(local_coordinates, primitives, point_group="C3v"),
        atom_symbols=("N", "H", "H", "H"),
        symmetry_operations=local_operations,
    )


def _relative_pose_definition(
    coordinates: np.ndarray,
    anchors: tuple[int, ...],
) -> GICDefinition:
    reference_atoms = tuple(range(1, 14))
    moving_atoms = (14, 15, 16, 17)
    irreps = ("A1", "E", "E", "A2", "E", "E")
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"{'FTrn' if index < 3 else 'FRot'}{index % 3 + 1:04d}",
            family="FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION",
            function="FTRANS" if index < 3 else "FROT",
            atoms=moving_atoms,
            mode=index % 3,
            ref_atoms=reference_atoms,
            refs=("MOL1", "SUB1"),
            frame_atoms=(15, 16) if index >= 3 else (),
            ref_frame_atoms=(anchors[0], anchors[1]),
        )
        for index in range(6)
    )
    unsymmetrized = _unsymmetrized_definition(coordinates, primitives, point_group="C3v")
    return GICDefinition(
        backend=unsymmetrized.backend,
        point_group=unsymmetrized.point_group,
        symmetrize=True,
        target_rank=6,
        rank=6,
        candidate_count=6,
        reference_coordinates_angstrom=unsymmetrized.reference_coordinates_angstrom,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{index + 1:03d}",
                name=f"{irreps[index]}{'FTrn' if index < 3 else 'FRot'}{index % 3 + 1:04d}",
                family=primitive.family,
                irrep=irreps[index],
                primitive_id=primitive.identifier,
                gaussian_expression="NONE",
                coefficients=((primitive.identifier, 1.0),),
            )
            for index, primitive in enumerate(primitives)
        ),
    )


@pytest.fixture(scope="module")
def m13_nh3_composites():
    atoms, coordinates, symmetry, operations, anchors = _m13_nh3_fixture()
    natural_definition = _nh3_natural_definition(coordinates, operations)
    molecule = build_natural_internal_block(
        natural_definition,
        atom_indices_one_based=(14, 15, 16, 17),
    )
    cartesian = build_symmetry_adapted_cartesian_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    inverse_distance = build_inverse_distance_projector_block(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
    )
    pose_definition = _relative_pose_definition(coordinates, anchors)
    definitions: list[CompositeOnicDefinition] = []
    audits = []
    for substrate in (cartesian, inverse_distance):
        pose = build_exponential_map_relative_pose_block(
            pose_definition,
            reference_block=substrate,
            moving_block=molecule,
        )
        substrate_b = (
            evaluate_symmetry_adapted_cartesian_block(substrate, coordinates).b_matrix
            if substrate.representation == "SYMMETRY_ADAPTED_CARTESIAN"
            else evaluate_inverse_distance_projector_block(substrate, coordinates).b_matrix
        )
        molecule_b = evaluate_natural_internal_block(
            molecule,
            natural_definition,
            coordinates,
        ).b_matrix
        pose_b = evaluate_exponential_map_relative_pose_block(
            pose,
            pose_definition,
            coordinates,
            reference_block=substrate,
            moving_block=molecule,
        ).b_matrix
        blocks = (substrate, molecule, pose)
        matrices = (substrate_b, molecule_b, pose_b)
        audits.append(
            audit_composite_onic_jacobian(
                atoms,
                coordinates,
                blocks=blocks,
                block_b_matrices=matrices,
                symmetry=symmetry,
                site_anchor_atom_indices_one_based=anchors,
            )
        )
        definitions.append(
            build_audited_composite_onic_definition(
                atoms,
                coordinates,
                blocks=blocks,
                block_b_matrices=matrices,
                symmetry=symmetry,
                site_anchor_atom_indices_one_based=anchors,
                provenance=("M13_NH3_C3V_REFERENCE_FIXTURE",),
            )
        )
    return atoms, coordinates, symmetry, anchors, tuple(definitions), tuple(audits)


def test_m13_nh3_both_substrate_charts_pass_the_exact_rank_45_audit(
    m13_nh3_composites,
) -> None:
    _atoms, _coordinates, _symmetry, _anchors, definitions, audits = m13_nh3_composites

    assert tuple(item.blocks[0].representation for item in definitions) == (
        "SYMMETRY_ADAPTED_CARTESIAN",
        "INVERSE_DISTANCE_PROJECTOR",
    )
    for definition, audit in zip(definitions, audits, strict=True):
        assert definition.global_audit.status == "PASS"
        assert definition.global_audit.cartesian_dimension == 51
        assert definition.global_audit.external_mode_count == 6
        assert definition.global_audit.target_rank == 45
        assert definition.global_audit.evaluated_rank == 45
        assert definition.global_audit.nullity == 6
        assert tuple(block.target_rank for block in definition.blocks) == (33, 6, 6)
        assert audit.row_space_residual < 5.0e-8
        assert audit.rigid_mode_residual < 5.0e-8
        assert audit.covariance_residual < 5.0e-8


def test_m13_nh3_has_the_required_c3v_block_and_total_content(m13_nh3_composites) -> None:
    _atoms, _coordinates, _symmetry, _anchors, definitions, _audits = m13_nh3_composites

    for definition in definitions:
        substrate, molecule, pose = definition.blocks
        assert {irrep: substrate.irrep_labels.count(irrep) for irrep in ("A1", "A2", "E")} == {
            "A1": 7,
            "A2": 4,
            "E": 22,
        }
        assert {irrep: molecule.irrep_labels.count(irrep) for irrep in ("A1", "A2", "E")} == {
            "A1": 2,
            "A2": 0,
            "E": 4,
        }
        assert {irrep: pose.irrep_labels.count(irrep) for irrep in ("A1", "A2", "E")} == {
            "A1": 1,
            "A2": 1,
            "E": 4,
        }
        total_components = {
            irrep: sum(block.irrep_labels.count(irrep) for block in definition.blocks)
            for irrep in ("A1", "A2", "E")
        }
        assert total_components == {"A1": 10, "A2": 5, "E": 30}


def test_m13_inverse_distance_fixture_retains_the_cartesian_subspace(
    m13_nh3_composites,
) -> None:
    atoms, coordinates, symmetry, anchors, definitions, _audits = m13_nh3_composites
    inverse_distance = definitions[1].blocks[0]
    substrate_coordinates = coordinates[:13]
    cartesian_basis = symmetry_adapted_cartesian_basis(
        atoms,
        coordinates,
        symmetry=symmetry,
        atom_indices_one_based=tuple(range(1, 14)),
        site_anchor_atom_indices_one_based=anchors,
        require_site_anchor=True,
    )
    pairs = tuple(
        tuple(int(value) for value in source.rsplit("Pair", 1)[1].split("_"))
        for source in inverse_distance.source_order
    )
    audit = explicit_inverse_distance_projector_audit(
        substrate_coordinates,
        pairs,
        expected_cartesian_projector=(
            cartesian_basis.cartesian_from_q @ cartesian_basis.cartesian_from_q.T
        ),
    )

    assert inverse_distance.source_count == 78
    assert inverse_distance.target_rank == 33
    assert inverse_distance.nullity == 45
    assert audit.rank == 33
    assert sum(value > 0.5 for value in audit.eigenvalues) == 33
    assert sum(value < 0.5 for value in audit.eigenvalues) == 45
    assert audit.row_space_residual is not None and audit.row_space_residual < 1.0e-10


def test_m13_nh3_contracts_round_trip_byte_stably(
    m13_nh3_composites,
    tmp_path: Path,
) -> None:
    _atoms, _coordinates, _symmetry, _anchors, definitions, _audits = m13_nh3_composites

    for definition in definitions:
        assert (
            composite_onic_definition_from_dict(composite_onic_definition_to_dict(definition))
            == definition
        )
        target = tmp_path / f"{definition.blocks[0].representation.lower()}.xyzin"
        target.write_text("17\nM13--NH3 typed ONIC fixture\n", encoding="utf-8")
        write_onic_block_contract(target, definition)
        first = target.read_bytes()
        assert read_onic_block_contract_from_xyzin(target) == definition
        write_onic_block_contract(target, definition)
        assert target.read_bytes() == first


def test_global_audit_rejects_an_incomplete_direct_sum(m13_nh3_composites) -> None:
    atoms, coordinates, symmetry, anchors, definitions, _audits = m13_nh3_composites
    substrate, molecule, pose = definitions[0].blocks
    substrate_b = evaluate_symmetry_adapted_cartesian_block(substrate, coordinates).b_matrix
    natural_definition = _nh3_natural_definition(
        coordinates,
        tuple(
            GICPointGroupOperation(item.label, item.rotation, item.permutation)
            for item in symmetry.operations
        ),
    )
    molecule_b = evaluate_natural_internal_block(
        molecule,
        natural_definition,
        coordinates,
    ).b_matrix
    incomplete_pose_b = SparseBMatrix(
        rows=tuple(),
        column_count=coordinates.size,
        row_labels=tuple(),
        backend="test-incomplete.v1",
    )

    with pytest.raises(ValueError, match="has 0 rows; expected 6"):
        audit_composite_onic_jacobian(
            atoms,
            coordinates,
            blocks=(substrate, molecule, pose),
            block_b_matrices=(substrate_b, molecule_b, incomplete_pose_b),
            symmetry=symmetry,
            site_anchor_atom_indices_one_based=anchors,
        )
