from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from matrix_chem import rotation_matrix_from_vector
from matrix_smith import (
    CompositeOnicDefinition,
    FrozenGIC,
    GICDefinition,
    GICPrimitive,
    OnicBlockDiagnostics,
    OnicCoordinateBlock,
    OnicDegeneracyGroup,
    OnicGlobalAudit,
    OnicMatrixRecord,
    build_exponential_map_relative_pose_block,
    composite_onic_definition_from_dict,
    composite_onic_definition_to_dict,
    evaluate_exponential_map_relative_pose_block,
    onic_reference_fingerprint,
)


_REFERENCE = (
    (0.00, 0.00, 0.00),
    (0.96, 0.00, 0.00),
    (-0.24, 0.93, 0.00),
    (0.15, -0.10, 3.20),
    (1.11, -0.10, 3.20),
    (-0.09, 0.83, 3.20),
)


def _owned_block(
    identifier: str,
    kind: str,
    atoms: tuple[int, ...],
    coordinates: tuple[tuple[float, float, float], ...],
) -> OnicCoordinateBlock:
    coordinate_ids = tuple(f"{identifier}.q{index}" for index in range(1, 4))
    return OnicCoordinateBlock(
        identifier=identifier,
        kind=kind,
        representation="NATURAL_INTERNAL",
        atom_indices_one_based=atoms,
        atom_indices_zero_based=tuple(atom - 1 for atom in atoms),
        reference_coordinates_angstrom=coordinates,
        reference_fingerprint_sha256=onic_reference_fingerprint(atoms, coordinates),
        source_family_identifiers=(f"{identifier}.Natural",),
        source_order=tuple(f"{identifier}.s{index}" for index in range(1, 4)),
        coordinate_identifiers=coordinate_ids,
        target_rank=3,
        source_count=3,
        nullity=0,
        linearity="NONLINEAR",
        rank_method="TEST_FROZEN_NATURAL",
        rank_absolute_tolerance=1.0e-10,
        rank_relative_tolerance=1.0e-8,
        coefficient_operator=OnicMatrixRecord(rows=3, columns=3, storage="IDENTITY"),
        local_symmetry_provenance="TEST",
        exact_retained_group="C1",
        irrep_labels=("A", "A", "A"),
        degeneracy_groups=(
            OnicDegeneracyGroup(
                identifier=f"{identifier}.AIso001",
                irrep="A",
                coordinate_identifiers=coordinate_ids,
                component_gauge="TEST_FROZEN_GAUGE",
                projector=OnicMatrixRecord(
                    rows=3,
                    columns=3,
                    storage="IMPLICIT_FROM_COEFFICIENTS",
                    reference=f"{identifier}.natural-subspace",
                ),
            ),
        ),
        component_gauge="TEST_FROZEN_GAUGE",
        unit="MIXED",
        scaling_policy="TEST_NATIVE_UNITS",
        scale_factors=(1.0, 1.0, 1.0),
        protected=True,
        active=True,
        observable=False,
        analytic_derivative_status="ANALYTIC_FIRST_ORDER",
        second_derivative_status="DEFERRED_B_PRIME",
        diagnostics=OnicBlockDiagnostics(spectrum=(1.0, 1.0, 1.0)),
        payload_schema="oracle.xyz.gic.v1",
        payload_identity_sha256="a" * 64,
        provenance=("TEST_DEPENDENCY",),
    )


def _pose_definition(
    *,
    reference_coordinates: tuple[tuple[float, float, float], ...] = _REFERENCE,
) -> GICDefinition:
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"{'FTrn' if index < 3 else 'FRot'}{index % 3 + 1:04d}",
            family="FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION",
            function="FTRANS" if index < 3 else "FROT",
            atoms=(4, 5, 6),
            mode=index % 3,
            ref_atoms=(1, 2, 3),
            refs=("F002", "F001"),
            frame_atoms=(6, 4),
            ref_frame_atoms=(3, 1),
        )
        for index in range(6)
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index + 1:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives)
    )
    return GICDefinition(
        backend="oracle-native-primitive.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=6,
        rank=6,
        candidate_count=6,
        reference_coordinates_angstrom=reference_coordinates,
        primitives=primitives,
        gics=gics,
    )


def _dependencies(
    *,
    reference_atoms: tuple[int, ...] = (1, 2, 3),
    moving_atoms: tuple[int, ...] = (4, 5, 6),
) -> tuple[OnicCoordinateBlock, OnicCoordinateBlock]:
    reference = _owned_block(
        "SUB1",
        "SUBSTRATE",
        reference_atoms,
        tuple(_REFERENCE[index] for index in range(3)),
    )
    moving = _owned_block(
        "MOL1",
        "MOLECULE_INTERNAL",
        moving_atoms,
        tuple(_REFERENCE[index] for index in range(3, 6)),
    )
    return reference, moving


def test_exponential_map_pose_block_reuses_complete_frozen_sextet() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    block = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    evaluation = evaluate_exponential_map_relative_pose_block(
        block,
        definition,
        np.asarray(_REFERENCE),
        reference_block=reference,
        moving_block=moving,
    )

    dense_b = np.asarray([row.to_dense() for row in evaluation.b_matrix.rows])
    assert block.kind == "RELATIVE_POSE"
    assert block.representation == "EXPONENTIAL_MAP"
    assert block.target_rank == block.source_count == 6
    assert block.reference_block_id == "SUB1"
    assert block.moving_block_id == "MOL1"
    assert block.source_family_identifiers == (
        "POSE1.FRAG_TRANSLATION",
        "POSE1.FRAG_ORIENTATION",
    )
    assert evaluation.translation_coordinate_indices == (0, 1, 2)
    assert evaluation.rotation_coordinate_indices == (3, 4, 5)
    assert np.linalg.matrix_rank(dense_b, tol=1.0e-9) == 6
    assert any(
        message == "ROTATION_CHART_REBASE=FRAGMENT_ROTATION_ATLAS"
        for message in block.diagnostics.messages
    )


def test_exponential_map_pose_values_and_sparse_b_are_rigid_invariant() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    block = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    coordinates = np.asarray(_REFERENCE, dtype=float)
    baseline = evaluate_exponential_map_relative_pose_block(
        block,
        definition,
        coordinates,
        reference_block=reference,
        moving_block=moving,
    )
    rotation = rotation_matrix_from_vector(np.asarray([0.23, -0.31, 0.17]))
    transformed_coordinates = coordinates @ rotation + np.asarray([2.4, -1.3, 0.8])
    transformed = evaluate_exponential_map_relative_pose_block(
        block,
        definition,
        transformed_coordinates,
        reference_block=reference,
        moving_block=moving,
    )
    transformed_b = np.asarray([row.to_dense() for row in transformed.b_matrix.rows])
    baseline_b = np.asarray([row.to_dense() for row in baseline.b_matrix.rows])

    assert transformed.coordinate_values == pytest.approx(
        baseline.coordinate_values,
        abs=2.0e-12,
    )
    assert transformed_b @ np.kron(np.eye(6), rotation.T) == pytest.approx(
        baseline_b,
        abs=2.0e-10,
    )


def test_exponential_map_pose_analytic_b_matches_central_differences() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    block = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    coordinates = np.asarray(_REFERENCE, dtype=float)
    moving_center = np.mean(coordinates[3:], axis=0)
    rotation = rotation_matrix_from_vector(np.asarray([0.11, -0.08, 0.06]))
    coordinates[3:] = (
        (coordinates[3:] - moving_center) @ rotation
        + moving_center
        + np.asarray([0.12, -0.07, 0.09])
    )
    evaluation = evaluate_exponential_map_relative_pose_block(
        block,
        definition,
        coordinates,
        reference_block=reference,
        moving_block=moving,
    )
    analytic = np.asarray([row.to_dense() for row in evaluation.b_matrix.rows])
    finite_difference = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.copy().reshape(-1)
        minus = coordinates.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        plus_values = evaluate_exponential_map_relative_pose_block(
            block,
            definition,
            plus.reshape(coordinates.shape),
            reference_block=reference,
            moving_block=moving,
        ).coordinate_values
        minus_values = evaluate_exponential_map_relative_pose_block(
            block,
            definition,
            minus.reshape(coordinates.shape),
            reference_block=reference,
            moving_block=moving,
        ).coordinate_values
        finite_difference[:, column] = (plus_values - minus_values) / (2.0 * step)

    assert np.max(np.abs(analytic - finite_difference)) < 2.0e-6


def test_block_local_pose_payload_maps_to_arbitrary_global_atom_ids() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies(
        reference_atoms=(2, 4, 6),
        moving_atoms=(8, 10, 12),
    )
    block = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    complete = np.zeros((12, 3), dtype=float)
    for atom, row in zip(block.atom_indices_one_based, _REFERENCE, strict=True):
        complete[atom - 1] = row
    evaluation = evaluate_exponential_map_relative_pose_block(
        block,
        definition,
        complete,
        reference_block=reference,
        moving_block=moving,
    )
    occupied_columns = {
        column for row in evaluation.b_matrix.rows for column, _value in row.entries
    }
    allowed_columns = {
        3 * (atom - 1) + axis for atom in block.atom_indices_one_based for axis in range(3)
    }

    assert block.atom_indices_one_based == (2, 4, 6, 8, 10, 12)
    assert occupied_columns.issubset(allowed_columns)
    assert "PAYLOAD_ATOM_FRAME=LOCAL" in block.diagnostics.messages


def test_pose_block_round_trips_inside_composite_contract() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    pose = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    composite = CompositeOnicDefinition(
        orientation="SONIC",
        atom_indices_one_based=tuple(range(1, 7)),
        reference_coordinates_angstrom=_REFERENCE,
        reference_fingerprint_sha256=onic_reference_fingerprint(range(1, 7), _REFERENCE),
        blocks=(reference, moving, pose),
        global_audit=OnicGlobalAudit(
            status="PENDING",
            cartesian_dimension=18,
            external_mode_count=6,
            target_rank=12,
            messages=("FINAL_GLOBAL_JACOBIAN_AUDIT_REQUIRED",),
        ),
        provenance=("TEST_DIRECT_SUM",),
    )

    assert (
        composite_onic_definition_from_dict(composite_onic_definition_to_dict(composite))
        == composite
    )


def test_pose_block_rejects_incomplete_sextet_and_inconsistent_frames() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    incomplete = replace(
        definition,
        target_rank=5,
        rank=5,
        candidate_count=5,
        primitives=definition.primitives[:-1],
        gics=definition.gics[:-1],
    )
    with pytest.raises(ValueError, match="complete translation/rotation sextet"):
        build_exponential_map_relative_pose_block(
            incomplete,
            reference_block=reference,
            moving_block=moving,
        )

    changed_primitives = list(definition.primitives)
    changed_primitives[0] = replace(changed_primitives[0], ref_frame_atoms=(2, 1))
    inconsistent = replace(definition, primitives=tuple(changed_primitives))
    with pytest.raises(ValueError, match="one frozen body-frame gauge"):
        build_exponential_map_relative_pose_block(
            inconsistent,
            reference_block=reference,
            moving_block=moving,
        )


def test_pose_evaluator_rejects_payload_identity_drift() -> None:
    definition = _pose_definition()
    reference, moving = _dependencies()
    block = build_exponential_map_relative_pose_block(
        definition,
        reference_block=reference,
        moving_block=moving,
    )
    changed_reference = np.asarray(_REFERENCE, dtype=float)
    changed_reference[5, 2] += 1.0e-4
    changed = replace(
        definition,
        reference_coordinates_angstrom=tuple(
            tuple(float(value) for value in row) for row in changed_reference
        ),
    )

    with pytest.raises(ValueError, match="checksum"):
        evaluate_exponential_map_relative_pose_block(
            block,
            changed,
            np.asarray(_REFERENCE),
            reference_block=reference,
            moving_block=moving,
        )
