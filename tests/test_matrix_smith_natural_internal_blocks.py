from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_smith import (
    CompositeOnicDefinition,
    FrozenGIC,
    GICPrimitive,
    OnicGlobalAudit,
    build_gic_b_matrix,
    build_natural_internal_block,
    composite_onic_definition_from_dict,
    composite_onic_definition_to_dict,
    evaluate_natural_internal_block,
    onic_reference_fingerprint,
    irrep_dimension,
    write_gicforge_build_sections,
)


@pytest.fixture(scope="module")
def nh3_definition(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("natural-internal-nh3")
    source = root / "nh3.xyz"
    target = root / "nh3.xyzin"
    source.write_text(
        "\n".join(
            (
                "4",
                "ideal C3v NH3",
                "N  0.000000000000  0.000000000000  0.250000000000",
                "H  0.940000000000  0.000000000000 -0.250000000000",
                "H -0.470000000000  0.814063879557 -0.250000000000",
                "H -0.470000000000 -0.814063879557 -0.250000000000",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(source, target)
    write_validation_section(target)
    return write_gicforge_build_sections(
        target,
        symmetrize=True,
        symmetry_group="C3v",
    )


@pytest.fixture(scope="module")
def nh3_global_block(nh3_definition):
    return build_natural_internal_block(
        nh3_definition,
        atom_indices_one_based=(14, 15, 16, 17),
    )


def _global_geometry(definition) -> np.ndarray:
    coordinates = np.zeros((17, 3), dtype=float)
    coordinates[:13] = np.arange(39, dtype=float).reshape(13, 3) * 0.01
    coordinates[13:] = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    return coordinates


def test_natural_block_reuses_the_frozen_c3v_nh3_chart(
    nh3_definition,
    nh3_global_block,
) -> None:
    block = nh3_global_block
    coordinates = _global_geometry(nh3_definition)
    evaluation = evaluate_natural_internal_block(block, nh3_definition, coordinates)
    canonical_b = np.asarray(build_gic_b_matrix(nh3_definition).rows, dtype=float)

    assert block.atom_indices_one_based == (14, 15, 16, 17)
    assert block.target_rank == 6
    assert block.source_count == 6
    assert block.nullity == 0
    assert block.linearity == "NONLINEAR"
    assert block.coefficient_operator.storage == "IDENTITY"
    assert block.irrep_labels.count("A1") == 2
    assert block.irrep_labels.count("E") == 4
    assert {group.irrep for group in block.degeneracy_groups} == {"A1", "E"}
    e_group = next(group for group in block.degeneracy_groups if group.irrep == "E")
    assert len(e_group.coordinate_identifiers) == 4
    assert evaluation.b_matrix.to_dense().shape == (6, 51)
    assert np.allclose(evaluation.b_matrix.to_dense()[:, :39], 0.0)
    assert np.allclose(evaluation.b_matrix.to_dense()[:, 39:], canonical_b)


def test_natural_block_values_are_rigid_invariant_and_b_rows_are_covariant(
    nh3_definition,
    nh3_global_block,
) -> None:
    coordinates = _global_geometry(nh3_definition)
    original = evaluate_natural_internal_block(
        nh3_global_block,
        nh3_definition,
        coordinates,
    )
    angle = 0.43
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        ((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine)),
        dtype=float,
    )
    moved = coordinates.copy()
    moved[13:] = coordinates[13:] @ rotation.T + (2.0, -0.5, 1.2)
    transformed = evaluate_natural_internal_block(
        nh3_global_block,
        nh3_definition,
        moved,
    )
    local_rotation = np.kron(np.eye(4), rotation)

    assert np.allclose(transformed.coordinate_values, original.coordinate_values, atol=1.0e-11)
    assert np.allclose(
        transformed.b_matrix.to_dense()[:, 39:],
        original.b_matrix.to_dense()[:, 39:] @ local_rotation.T,
        atol=1.0e-10,
    )


def test_natural_block_accepts_a_full_system_payload_and_filters_outside_gics(
    nh3_definition,
) -> None:
    outside_primitive = GICPrimitive(
        identifier="PX001",
        name="PX001",
        family="STRETCH",
        function="R",
        atoms=(5, 6),
    )
    outside_gic = FrozenGIC(
        identifier="GIC999",
        name="A1Outside999",
        family="STRETCH",
        irrep="A1",
        primitive_id="PX001",
        gaussian_expression="R(5,6)",
    )
    full_definition = replace(
        nh3_definition,
        reference_coordinates_angstrom=(
            *nh3_definition.reference_coordinates_angstrom,
            (4.0, 0.0, 0.0),
            (5.0, 0.0, 0.0),
        ),
        primitives=(*nh3_definition.primitives, outside_primitive),
        gics=(*nh3_definition.gics, outside_gic),
    )
    block = build_natural_internal_block(
        full_definition,
        atom_indices_one_based=(1, 2, 3, 4),
    )

    assert block.target_rank == 6
    assert all("GIC999" not in source for source in block.source_order)
    assert "PAYLOAD_ATOM_FRAME=FULL_SYSTEM" in block.diagnostics.messages


def test_natural_block_rejects_mixed_ownership_and_incomplete_rank(
    nh3_definition,
) -> None:
    boundary_primitive = GICPrimitive(
        identifier="PX001",
        name="PX001",
        family="CONTACT",
        function="R",
        atoms=(4, 5),
    )
    mixed_gic = FrozenGIC(
        identifier="GIC999",
        name="A1Mixed999",
        family="MIXED",
        irrep="A1",
        primitive_id="P001",
        gaussian_expression="LINEAR_COMBINATION",
        coefficients=(("P001", 1.0), ("PX001", 1.0)),
    )
    mixed_definition = replace(
        nh3_definition,
        reference_coordinates_angstrom=(
            *nh3_definition.reference_coordinates_angstrom,
            (4.0, 0.0, 0.0),
        ),
        primitives=(*nh3_definition.primitives, boundary_primitive),
        gics=(*nh3_definition.gics, mixed_gic),
    )
    with pytest.raises(ValueError, match="mixes molecular-internal and external ownership"):
        build_natural_internal_block(
            mixed_definition,
            atom_indices_one_based=(1, 2, 3, 4),
        )

    incomplete = replace(
        nh3_definition,
        gics=nh3_definition.gics[:-1],
        rank=5,
        target_rank=5,
    )
    with pytest.raises(ValueError, match="does not match the owned molecular rank"):
        build_natural_internal_block(
            incomplete,
            atom_indices_one_based=(1, 2, 3, 4),
        )


def test_natural_block_rejects_a_split_multidimensional_irrep(
    nh3_definition,
) -> None:
    relabelled = list(nh3_definition.gics)
    relabelled[1] = replace(relabelled[1], irrep="A1")
    split = replace(nh3_definition, gics=tuple(relabelled))

    assert irrep_dimension("A1") == 1
    assert irrep_dimension("E") == 2
    assert irrep_dimension("T2g") == 3
    with pytest.raises(ValueError, match="splits a multidimensional irrep"):
        build_natural_internal_block(
            split,
            atom_indices_one_based=(1, 2, 3, 4),
        )


def test_natural_block_rejects_a_different_payload_identity(
    nh3_definition,
    nh3_global_block,
) -> None:
    reordered = replace(nh3_definition, gics=tuple(reversed(nh3_definition.gics)))
    with pytest.raises(ValueError, match="payload checksum"):
        evaluate_natural_internal_block(
            nh3_global_block,
            reordered,
            _global_geometry(nh3_definition),
        )
    shifted_reference = replace(
        nh3_definition,
        reference_coordinates_angstrom=tuple(
            (x + 0.01, y, z)
            for x, y, z in nh3_definition.reference_coordinates_angstrom
        ),
    )
    with pytest.raises(ValueError, match="payload reference"):
        evaluate_natural_internal_block(
            nh3_global_block,
            shifted_reference,
            _global_geometry(nh3_definition),
        )


def test_natural_block_round_trips_inside_the_typed_composite_contract(
    nh3_global_block,
) -> None:
    block = nh3_global_block
    definition = CompositeOnicDefinition(
        orientation="SONIC",
        atom_indices_one_based=block.atom_indices_one_based,
        reference_coordinates_angstrom=block.reference_coordinates_angstrom,
        reference_fingerprint_sha256=onic_reference_fingerprint(
            block.atom_indices_one_based,
            block.reference_coordinates_angstrom,
        ),
        blocks=(block,),
        global_audit=OnicGlobalAudit(
            status="PASS",
            cartesian_dimension=12,
            external_mode_count=6,
            target_rank=6,
            evaluated_rank=6,
            nullity=6,
            condition_number=block.diagnostics.condition_number,
            covariance_residual=0.0,
        ),
        provenance=("NH3_NATURAL_INTERNAL_TEST",),
    )

    restored = composite_onic_definition_from_dict(
        composite_onic_definition_to_dict(definition)
    )
    assert restored == definition
