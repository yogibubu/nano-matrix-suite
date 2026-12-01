from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from matrix_smith import (
    ONIC_TYPED_BLOCKS_SCHEMA,
    CompositeOnicDefinition,
    OnicBlockContractError,
    OnicBlockDiagnostics,
    OnicBlockRequest,
    OnicCoordinateBlock,
    OnicDegeneracyGroup,
    OnicGlobalAudit,
    OnicMatrixRecord,
    OnicSiteFrame,
    OnicSparseMatrixEntry,
    OnicSymmetryOperation,
    composite_onic_definition_from_dict,
    composite_onic_definition_identity_sha256,
    composite_onic_definition_to_dict,
    onic_block_contract_section_lines,
    onic_block_plan_section_lines,
    onic_reference_fingerprint,
    onic_typed_blocks_schema_path,
    read_onic_block_contract_from_xyzin,
    read_onic_block_requests_from_xyzin,
    write_onic_block_contract,
    write_onic_block_plan,
)


_REFERENCE = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 3.0),
    (1.0, 0.0, 3.0),
    (0.0, 1.0, 3.0),
)


def _coefficient_operator(
    identifier: str,
    *,
    rank: int,
    source_count: int,
    dense: bool,
) -> OnicMatrixRecord:
    if dense:
        rows = tuple(
            tuple(1.0 if column == row else 0.0 for column in range(source_count))
            for row in range(rank)
        )
        return OnicMatrixRecord(
            rows=rank,
            columns=source_count,
            storage="DENSE",
            dense_rows=rows,
        )
    return OnicMatrixRecord(
        rows=rank,
        columns=source_count,
        storage="DELEGATED",
        reference=f"{identifier}.payload",
    )


def _block(
    identifier: str,
    *,
    kind: str,
    representation: str,
    atoms: tuple[int, ...],
    rank: int,
    source_count: int,
    reference_block_id: str = "",
    moving_block_id: str = "",
) -> OnicCoordinateBlock:
    reference = tuple(_REFERENCE[index - 1] for index in atoms)
    coordinate_ids = tuple(f"{identifier}.q{index}" for index in range(1, rank + 1))
    degeneracy_groups = tuple(
        OnicDegeneracyGroup(
            identifier=f"{identifier}.group{index}",
            irrep="A",
            coordinate_identifiers=(coordinate_id,),
            component_gauge="SITE_ANCHORED_CANONICAL_SIGN",
            projector=OnicMatrixRecord(
                rows=source_count,
                columns=source_count,
                storage="IMPLICIT_FROM_COEFFICIENTS",
                reference=f"{coordinate_id}.projector",
            ),
            representation_matrices=(
                OnicSymmetryOperation(
                    label="E",
                    matrix=OnicMatrixRecord(rows=1, columns=1, storage="IDENTITY"),
                ),
            ),
        )
        for index, coordinate_id in enumerate(coordinate_ids, start=1)
    )
    return OnicCoordinateBlock(
        identifier=identifier,
        kind=kind,
        representation=representation,
        atom_indices_one_based=atoms,
        atom_indices_zero_based=tuple(index - 1 for index in atoms),
        reference_coordinates_angstrom=reference,
        reference_fingerprint_sha256=onic_reference_fingerprint(atoms, reference),
        source_family_identifiers=(f"{identifier}.source_family",),
        source_order=tuple(f"{identifier}.s{index}" for index in range(1, source_count + 1)),
        coordinate_identifiers=coordinate_ids,
        target_rank=rank,
        source_count=source_count,
        nullity=source_count - rank,
        linearity="NOT_APPLICABLE" if kind == "RELATIVE_POSE" else "NONLINEAR",
        rank_method="SHARED_RANK_REVEALING_MGS",
        rank_absolute_tolerance=1.0e-10,
        rank_relative_tolerance=1.0e-8,
        coefficient_operator=_coefficient_operator(
            identifier,
            rank=rank,
            source_count=source_count,
            dense=representation == "SYMMETRY_ADAPTED_CARTESIAN",
        ),
        local_symmetry_provenance="ORACLE_SITE_CONTRACT",
        exact_retained_group="C1",
        irrep_labels=("A",) * rank,
        degeneracy_groups=degeneracy_groups,
        component_gauge="SITE_ANCHORED_CANONICAL_SIGN",
        unit="ANGSTROM" if representation == "SYMMETRY_ADAPTED_CARTESIAN" else "MIXED",
        scaling_policy="EXPLICIT_FIXED_SCALE",
        scale_factors=(1.0,) * rank,
        protected=True,
        active=True,
        observable=False,
        analytic_derivative_status="ANALYTIC_FIRST_ORDER",
        second_derivative_status="DEFERRED_B_PRIME",
        diagnostics=OnicBlockDiagnostics(
            spectrum=tuple(float(rank - index) for index in range(rank)),
            condition_number=2.0,
            covariance_residual=0.0,
        ),
        site_frame=(
            OnicSiteFrame(
                anchor_atom_indices_one_based=atoms,
                origin_angstrom=reference[0],
                axes_global=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                policy="DECLARED_SITE_ANCHOR",
                orientation_sign_policy="ORDERED_ANCHOR_RIGHT_HANDED",
                provenance=("TEST_FIXTURE",),
            )
            if representation == "SYMMETRY_ADAPTED_CARTESIAN"
            else None
        ),
        payload_schema=(
            "oracle.xyz.gic.v1" if representation in {"NATURAL_INTERNAL", "EXPONENTIAL_MAP"} else ""
        ),
        payload_identity_sha256=(
            "a" * 64 if representation in {"NATURAL_INTERNAL", "EXPONENTIAL_MAP"} else ""
        ),
        reference_block_id=reference_block_id,
        moving_block_id=moving_block_id,
        provenance=("TEST_FIXTURE",),
    )


def _composite_definition() -> CompositeOnicDefinition:
    substrate = _block(
        "SUB1",
        kind="SUBSTRATE",
        representation="SYMMETRY_ADAPTED_CARTESIAN",
        atoms=(1, 2, 3),
        rank=3,
        source_count=9,
    )
    molecule = _block(
        "MOL1",
        kind="MOLECULE_INTERNAL",
        representation="NATURAL_INTERNAL",
        atoms=(4, 5, 6),
        rank=3,
        source_count=3,
    )
    pose = _block(
        "POSE1",
        kind="RELATIVE_POSE",
        representation="EXPONENTIAL_MAP",
        atoms=(1, 2, 3, 4, 5, 6),
        rank=6,
        source_count=6,
        reference_block_id="SUB1",
        moving_block_id="MOL1",
    )
    return CompositeOnicDefinition(
        orientation="SONIC",
        atom_indices_one_based=(1, 2, 3, 4, 5, 6),
        reference_coordinates_angstrom=_REFERENCE,
        reference_fingerprint_sha256=onic_reference_fingerprint(range(1, 7), _REFERENCE),
        blocks=(substrate, molecule, pose),
        global_audit=OnicGlobalAudit(
            status="PENDING",
            cartesian_dimension=18,
            external_mode_count=6,
            target_rank=12,
            messages=("FINAL_GLOBAL_JACOBIAN_AUDIT_REQUIRED",),
        ),
        provenance=("SMITH_TYPED_DIRECT_SUM",),
    )


def test_composite_onic_contract_round_trip_is_byte_stable(tmp_path: Path) -> None:
    definition = _composite_definition()
    payload = composite_onic_definition_to_dict(definition)
    restored = composite_onic_definition_from_dict(payload)

    assert restored == definition
    assert composite_onic_definition_identity_sha256(restored) == (
        composite_onic_definition_identity_sha256(definition)
    )

    target = tmp_path / "composite.xyzin"
    target.write_text("0\ntyped ONIC contract\n", encoding="utf-8")
    write_onic_block_contract(target, definition)
    first = target.read_bytes()
    assert read_onic_block_contract_from_xyzin(target) == definition
    write_onic_block_contract(target, definition)
    assert target.read_bytes() == first
    section_lines = onic_block_contract_section_lines(definition)
    assert section_lines[0] == f"SCHEMA {ONIC_TYPED_BLOCKS_SCHEMA}"
    assert max(len(line) for line in section_lines[5:]) <= 120


def test_typed_onic_contract_matches_its_packaged_json_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = onic_typed_blocks_schema_path()
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert schema_path.is_file()
    jsonschema.validate(composite_onic_definition_to_dict(_composite_definition()), schema)


def test_onic_block_plan_round_trip_preserves_explicit_ownership(tmp_path: Path) -> None:
    requests = (
        OnicBlockRequest(
            identifier="SUB1",
            kind="SUBSTRATE",
            representation="SYMMETRY_ADAPTED_CARTESIAN",
            atom_indices_one_based=tuple(range(1, 14)),
            site_anchor_atom_indices_one_based=(1, 2, 3),
        ),
        OnicBlockRequest(
            identifier="MOL1",
            kind="MOLECULE_INTERNAL",
            representation="NATURAL_INTERNAL",
            atom_indices_one_based=(14, 15, 16, 17),
        ),
        OnicBlockRequest(
            identifier="POSE1",
            kind="RELATIVE_POSE",
            representation="EXPONENTIAL_MAP",
            reference_block_id="SUB1",
            moving_block_id="MOL1",
        ),
    )
    target = tmp_path / "plan.xyzin"
    target.write_text("0\ntyped ONIC plan\n", encoding="utf-8")

    write_onic_block_plan(target, requests, orientation="SONIC")
    orientation, restored = read_onic_block_requests_from_xyzin(target)

    assert orientation == "SONIC"
    assert restored == requests
    text = target.read_text(encoding="utf-8")
    assert "BLOCK SUBSTRATE ID=SUB1 ATOMS=1-13" in text
    assert "SITE_ANCHORS=1-3" in text
    assert "INTERFACE_POSE ID=POSE1 REFERENCE=SUB1 MOVING=MOL1" in text


def test_inverse_distance_plan_requires_and_round_trips_site_anchors(tmp_path: Path) -> None:
    with pytest.raises(OnicBlockContractError, match="at least three site anchors"):
        OnicBlockRequest(
            identifier="SUB1",
            kind="SUBSTRATE",
            representation="INVERSE_DISTANCE_PROJECTOR",
            atom_indices_one_based=(1, 2, 3, 4),
        )
    request = OnicBlockRequest(
        identifier="SUB1",
        kind="SUBSTRATE",
        representation="INVERSE_DISTANCE_PROJECTOR",
        atom_indices_one_based=(1, 2, 3, 4),
        site_anchor_atom_indices_one_based=(1, 2, 3),
    )
    target = tmp_path / "inverse-distance-plan.xyzin"
    target.write_text("0\ntyped inverse-distance plan\n", encoding="utf-8")

    write_onic_block_plan(target, (request,), orientation="SONIC")
    orientation, restored = read_onic_block_requests_from_xyzin(target)

    assert orientation == "SONIC"
    assert restored == (request,)
    assert "REPRESENTATION=INVERSE_DISTANCE_PROJECTOR" in target.read_text(encoding="utf-8")


def test_onic_block_plan_rejects_dangling_pose_and_owned_overlap() -> None:
    substrate = OnicBlockRequest(
        identifier="SUB1",
        kind="SUBSTRATE",
        representation="NATURAL_INTERNAL",
        atom_indices_one_based=(1, 2, 3),
    )
    overlapping = OnicBlockRequest(
        identifier="MOL1",
        kind="MOLECULE_INTERNAL",
        representation="NATURAL_INTERNAL",
        atom_indices_one_based=(3, 4),
    )
    dangling_pose = OnicBlockRequest(
        identifier="POSE1",
        kind="RELATIVE_POSE",
        representation="EXPONENTIAL_MAP",
        reference_block_id="SUB1",
        moving_block_id="MISSING",
    )

    with pytest.raises(OnicBlockContractError, match="overlap on atoms"):
        onic_block_plan_section_lines((substrate, overlapping))
    with pytest.raises(OnicBlockContractError, match="references unknown blocks"):
        onic_block_plan_section_lines((substrate, dangling_pose))


def test_missing_typed_section_is_backward_compatible(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.xyzin"
    legacy.write_text("1\nlegacy GIC-only input\nH 0 0 0\n", encoding="utf-8")

    assert read_onic_block_contract_from_xyzin(legacy, required=False) is None
    with pytest.raises(OnicBlockContractError, match="missing #ONIC_BLOCKS"):
        read_onic_block_contract_from_xyzin(legacy)


def test_composite_contract_rejects_overlapping_owned_blocks() -> None:
    definition = _composite_definition()
    molecule = definition.blocks[1]
    overlapping = replace(
        molecule,
        atom_indices_one_based=(3, 5, 6),
        atom_indices_zero_based=(2, 4, 5),
        reference_coordinates_angstrom=(_REFERENCE[2], _REFERENCE[4], _REFERENCE[5]),
        reference_fingerprint_sha256="",
    )

    with pytest.raises(OnicBlockContractError, match=r"overlap on atoms \[3\]"):
        replace(definition, blocks=(definition.blocks[0], overlapping, definition.blocks[2]))


def test_composite_contract_rejects_block_reference_in_a_different_frame() -> None:
    definition = _composite_definition()
    substrate = definition.blocks[0]
    shifted = tuple((x + 0.1, y, z) for x, y, z in substrate.reference_coordinates_angstrom)
    inconsistent = replace(
        substrate,
        reference_coordinates_angstrom=shifted,
        reference_fingerprint_sha256="",
    )

    with pytest.raises(OnicBlockContractError, match="not in the composite frame"):
        replace(definition, blocks=(inconsistent, *definition.blocks[1:]))


def test_malformed_json_payload_fails_with_the_typed_contract_error() -> None:
    payload = composite_onic_definition_to_dict(_composite_definition())
    del payload["blocks"][0]["coefficient_operator"]

    with pytest.raises(OnicBlockContractError, match="incomplete or malformed"):
        composite_onic_definition_from_dict(payload)


def test_block_contract_rejects_inconsistent_indexing_and_b_prime_claims() -> None:
    substrate = _composite_definition().blocks[0]
    with pytest.raises(OnicBlockContractError, match="zero-based atom indexes"):
        replace(substrate, atom_indices_zero_based=(0, 1, 3))
    assert replace(
        substrate,
        second_derivative_status="GENERAL_SPARSE_B_PRIME",
    ).second_derivative_status == "GENERAL_SPARSE_B_PRIME"
    with pytest.raises(OnicBlockContractError, match="unsupported second derivative status"):
        replace(substrate, second_derivative_status="MOLECULE_SPECIFIC_B_PRIME")


def test_inverse_distance_contract_requires_local_chart_guards() -> None:
    substrate = _composite_definition().blocks[0]
    with pytest.raises(OnicBlockContractError, match="validity, singularity and chirality"):
        replace(substrate, representation="INVERSE_DISTANCE_PROJECTOR")

    guarded = replace(
        substrate,
        representation="INVERSE_DISTANCE_PROJECTOR",
        diagnostics=replace(
            substrate.diagnostics,
            validity_radius=0.25,
            singularity_threshold=1.0e-6,
            chirality_policy="REFERENCE_ORIENTATION_GUARD",
        ),
    )
    assert guarded.diagnostics.validity_radius == pytest.approx(0.25)
    with pytest.raises(OnicBlockContractError, match="three-anchor subset site frame"):
        replace(guarded, site_frame=None)


def test_natural_internal_contract_requires_its_frozen_gic_payload() -> None:
    molecule = _composite_definition().blocks[1]
    with pytest.raises(OnicBlockContractError, match="checksummed frozen GIC payload"):
        replace(
            molecule,
            coefficient_operator=OnicMatrixRecord(
                rows=molecule.target_rank,
                columns=molecule.source_count,
                storage="IDENTITY",
            ),
            payload_schema="",
            payload_identity_sha256="",
        )


def test_exponential_map_contract_requires_its_frozen_gic_payload() -> None:
    pose = _composite_definition().blocks[2]
    with pytest.raises(OnicBlockContractError, match="checksummed frozen GIC payload"):
        replace(
            pose,
            coefficient_operator=OnicMatrixRecord(
                rows=pose.target_rank,
                columns=pose.source_count,
                storage="IDENTITY",
            ),
            payload_schema="",
            payload_identity_sha256="",
        )


def test_sparse_operator_rejects_duplicate_and_nonfinite_entries() -> None:
    entry = OnicSparseMatrixEntry(row=0, column=1, value=2.0)
    with pytest.raises(OnicBlockContractError, match="unique indexes"):
        OnicMatrixRecord(
            rows=2,
            columns=2,
            storage="SPARSE_COO",
            sparse_entries=(entry, entry),
        )
    with pytest.raises(OnicBlockContractError, match="must be finite"):
        OnicSparseMatrixEntry(row=0, column=0, value=float("nan"))


def test_explicit_matrix_records_materialize_without_reinterpreting_storage() -> None:
    dense = OnicMatrixRecord(
        rows=2,
        columns=2,
        storage="DENSE",
        dense_rows=((1.0, 2.0), (3.0, 4.0)),
    )
    sparse = OnicMatrixRecord(
        rows=2,
        columns=3,
        storage="SPARSE_COO",
        sparse_entries=(OnicSparseMatrixEntry(row=1, column=2, value=5.0),),
    )
    identity = OnicMatrixRecord(rows=2, columns=2, storage="IDENTITY")

    assert dense.to_dense().tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert sparse.to_dense().tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]
    assert identity.to_dense().tolist() == [[1.0, 0.0], [0.0, 1.0]]

    with pytest.raises(OnicBlockContractError, match="no explicit materializable payload"):
        OnicMatrixRecord(
            rows=1,
            columns=1,
            storage="DELEGATED",
            reference="TEST.payload",
        ).to_dense()


def test_multidimensional_irrep_contract_retains_the_full_subspace() -> None:
    group = OnicDegeneracyGroup(
        identifier="E.copy1",
        irrep="E",
        coordinate_identifiers=("SUB1.q1", "SUB1.q2"),
        component_gauge="SITE_FRAME_PROCRUSTES",
        projector=OnicMatrixRecord(
            rows=9,
            columns=9,
            storage="IMPLICIT_FROM_COEFFICIENTS",
            reference="SUB1.coefficients",
        ),
        representation_matrices=(
            OnicSymmetryOperation(
                label="C3",
                matrix=OnicMatrixRecord(
                    rows=2,
                    columns=2,
                    storage="DENSE",
                    dense_rows=((-0.5, -0.8660254037844386), (0.8660254037844386, -0.5)),
                ),
            ),
        ),
    )
    substrate = _composite_definition().blocks[0]
    contracted = replace(
        substrate,
        irrep_labels=("E", "E", "A"),
        degeneracy_groups=(group, substrate.degeneracy_groups[2]),
    )

    assert contracted.degeneracy_groups[0].coordinate_identifiers == ("SUB1.q1", "SUB1.q2")
    assert contracted.degeneracy_groups[0].representation_matrices[0].matrix.rows == 2
