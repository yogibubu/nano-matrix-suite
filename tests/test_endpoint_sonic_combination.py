from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from matrix_chem import atomic_mass, read_xyz, write_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import (
    analyze_structure,
    write_exploration_coordinate_atlas_contract,
    write_oracle_sonic_contract_from_xyzin,
)
from matrix_link import hessian_adapt_reactive_sonic_pool
from matrix_smith import (
    FrozenGIC,
    GICForgeContractError,
    GICDefinition,
    GICPrimitive,
    build_gic_b_matrix,
    build_gic_definition_from_xyzin,
    combine_endpoint_connectivity_sonic_definitions,
    combine_endpoint_sonic_definitions,
    combine_multitopology_reactive_sonic_pool_definitions,
    gic_definition_from_dict,
    gic_definition_json,
    materialize_hessian_adapted_reactive_sonic_definition,
    select_endpoint_connectivity_ts_definition,
    read_reactive_sonic_pool_artifact,
    write_reactive_sonic_pool_artifact,
)


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data" / "lcb26" / "l1_geometries" / "records"
PYRIDONE = RECORDS / "00490_2_tautomers_91bdfbe3c5.xyz"
HYDROXYPYRIDINE = RECORDS / "00515_2hyp_88a81b6313.xyz"
END_MAPPING = np.asarray((0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10), dtype=int)


def _endpoint_definition(source: Path, target: Path):
    result = analyze_structure(source, target, source_kind="xyz")
    assert result.status == "PASS"
    write_oracle_sonic_contract_from_xyzin(target)
    write_exploration_coordinate_atlas_contract(target)
    return build_gic_definition_from_xyzin(
        target,
        symmetrize=False,
        fragment_context="exploration",
        separate_exocyclic_torsions=True,
    )


def _three_atom_ts_definitions():
    coordinates = ((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    primitives = (
        GICPrimitive("P1", "R12", "STRETCH", "R", (1, 2)),
        GICPrimitive("P2", "R23", "STRETCH", "R", (2, 3)),
        GICPrimitive("P3", "A123", "BEND", "A", (1, 2, 3)),
    )
    endpoint_gics = (
        FrozenGIC("Q1", "Reaction", "TS_REACTION_DISTANCE", "A", "P1", "R(1,2)", (("P1", 1.0),)),
        FrozenGIC("Q2", "Stretch", "STRETCH", "A", "P2", "R(2,3)", (("P2", 1.0),)),
        FrozenGIC("Q3", "Bend", "BEND", "A", "P3", "A(1,2,3)", (("P3", 1.0),)),
    )
    scale = float(1.0 / np.sqrt(2.0))
    standard_gics = (
        FrozenGIC(
            "Q1",
            "MixedPlus",
            "STRETCH",
            "A",
            "P1",
            "LINEAR_COMBINATION",
            (("P1", scale), ("P2", scale)),
        ),
        FrozenGIC(
            "Q2",
            "MixedMinus",
            "STRETCH",
            "A",
            "P1",
            "LINEAR_COMBINATION",
            (("P1", scale), ("P2", -scale)),
        ),
        endpoint_gics[2],
    )
    base = GICDefinition(
        backend="gaussian-generalized-internal.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=coordinates,
        primitives=primitives,
        gics=endpoint_gics,
    )
    return replace(base, gics=standard_gics), base


def test_two_minimum_sonic_sets_form_one_full_rank_atom_transfer_chart(tmp_path):
    start = read_xyz(PYRIDONE)
    native_end = read_xyz(HYDROXYPYRIDINE)
    canonical_end_xyz = tmp_path / "hydroxypyridine-canonical.xyz"
    write_xyz(
        canonical_end_xyz,
        tuple(native_end.atoms[index] for index in END_MAPPING),
        native_end.coordinates_angstrom[END_MAPPING],
    )
    start_definition = _endpoint_definition(PYRIDONE, tmp_path / "start.xyzin")
    end_definition = _endpoint_definition(canonical_end_xyz, tmp_path / "end.xyzin")

    combined = combine_endpoint_sonic_definitions(
        start_definition,
        end_definition,
        start.atoms,
        reaction_class_id="ATOM_TRANSFER",
    )

    assert combined.common_count == 27
    assert len(combined.start_reactive_gics) == 3
    assert len(combined.end_reactive_gics) == 3
    assert len(combined.source_labels) == 6
    assert combined.rank_start == combined.rank_end == 30
    assert len(combined.definition.gics) == 30
    assert combined.definition.point_group == "C1"
    assert not combined.definition.symmetrize
    assert {gic.irrep for gic in combined.definition.gics} == {"A"}
    transformation = np.asarray(combined.transformation)
    assert transformation.shape == (3, 6)
    assert np.linalg.matrix_rank(transformation) == 3
    assert combined.minimum_singular_value_start > 0.0
    assert combined.minimum_singular_value_end > 0.0
    payload = gic_definition_json(combined.definition)
    restored = gic_definition_from_dict(json.loads(payload))
    assert restored.primitive_source == "ENDPOINT_SONIC_COMBINATION"
    assert restored.wilson_tangent_rank == 30

    multi = combine_multitopology_reactive_sonic_pool_definitions(
        (start_definition, end_definition, start_definition),
        start.atoms,
        0.5 * (start.coordinates_angstrom + native_end.coordinates_angstrom[END_MAPPING]),
        topology_ids=("minimum-a", "minimum-b", "minimum-a-replica"),
    )
    assert multi.projected_source_rank == multi.reactive_rank
    assert multi.definition.primitive_source == "MULTITOPOLOGY_REACTIVE_POOL"
    assert multi.topology_ids == ("minimum-a", "minimum-b", "minimum-a-replica")
    assert len(multi.reactive_source_topology_memberships) == len(
        multi.reactive_source_labels
    )
    multi_artifact = write_reactive_sonic_pool_artifact(
        tmp_path / "multi-reactive-sonic-pool.json",
        multi.definition,
        common_count=multi.common_count,
        source_topology_ids=multi.topology_ids,
        reactive_source_topology_memberships=(
            multi.reactive_source_topology_memberships
        ),
    )
    assert len(multi_artifact.source_topology_ids) == 3


def test_endpoint_connectivities_are_ranked_only_at_the_ts_reference(tmp_path):
    start = read_xyz(PYRIDONE)
    native_end = read_xyz(HYDROXYPYRIDINE)
    end_coordinates = native_end.coordinates_angstrom[END_MAPPING]
    canonical_end_xyz = tmp_path / "hydroxypyridine-canonical.xyz"
    write_xyz(
        canonical_end_xyz,
        tuple(native_end.atoms[index] for index in END_MAPPING),
        end_coordinates,
    )
    start_definition = _endpoint_definition(PYRIDONE, tmp_path / "start.xyzin")
    end_definition = _endpoint_definition(canonical_end_xyz, tmp_path / "end.xyzin")
    placeholder = tuple((0.0, 0.0, 0.0) for _atom in start.atoms)

    combined = combine_endpoint_connectivity_sonic_definitions(
        replace(start_definition, reference_coordinates_angstrom=placeholder),
        replace(end_definition, reference_coordinates_angstrom=placeholder),
        start.atoms,
        0.5 * (start.coordinates_angstrom + end_coordinates),
        reaction_class_id="ATOM_TRANSFER",
    )

    # Coordinates shared by both endpoints are still reactive when their
    # primitive support touches an atom of a forming or breaking bond.
    assert combined.common_count == 14
    assert len(combined.reactive_source_labels) == 20
    assert len(combined.definition.gics) == combined.definition.target_rank == 30
    assert combined.definition.primitive_source == ("ENDPOINT_CONNECTIVITY_SONIC_COMBINATION")
    assert combined.definition.wilson_tangent_rank == 30
    assert combined.minimum_singular_value > 0.0
    assert all(gic.family != "REACTION_COORDINATE" for gic in combined.definition.gics)
    transformation = np.asarray(combined.transformation)
    assert transformation.shape == (16, 20)
    np.testing.assert_allclose(np.sum(transformation, axis=1), 1.0)
    assert np.count_nonzero(transformation) == 16
    endpoint_distance_sets = []
    for definition in (start_definition, end_definition):
        referenced = {
            primitive_id
            for gic in definition.gics
            for primitive_id, _coefficient in gic.coefficients
        }
        endpoint_distance_sets.append(
            {
                tuple(sorted(primitive.atoms))
                for primitive in definition.primitives
                if primitive.identifier in referenced and primitive.function == "R"
            }
        )
    changing_distances = endpoint_distance_sets[0] ^ endpoint_distance_sets[1]
    combined_primitives = {
        primitive.identifier: primitive for primitive in combined.definition.primitives
    }
    selected_distances = {
        tuple(sorted(combined_primitives[primitive_id].atoms))
        for gic in combined.definition.gics
        for primitive_id, _coefficient in gic.coefficients
        if combined_primitives[primitive_id].function == "R"
    }
    assert changing_distances <= selected_distances
    reaction_gics = [
        gic for gic in combined.definition.gics if gic.family == "TS_REACTION_DISTANCE"
    ]
    assert len(reaction_gics) == 1
    assert len(reaction_gics[0].coefficients) == len(changing_distances)
    artifact_path = tmp_path / "reactive-sonic-pool.json"
    written = write_reactive_sonic_pool_artifact(
        artifact_path,
        combined.reactive_pool_definition,
        common_count=combined.common_count,
        source_topology_ids=("minimum-a", "minimum-b"),
    )
    restored = read_reactive_sonic_pool_artifact(artifact_path)
    assert restored == written
    assert restored.common_count == 14
    assert restored.source_topology_ids == ("minimum-a", "minimum-b")
    assert len(restored.definition.gics) == 34
    assert restored.reactive_coordinate_class == "TS_REACTIVE_MODE"
    assert restored.family_mixing_policy == (
        "ALL_PRIMITIVE_FAMILIES_WITHIN_REACTIVE_COMPLEMENT_ONLY"
    )
    assert restored.reactive_primitive_ids
    assert restored.reactive_primitive_families
    tampered = json.loads(artifact_path.read_text(encoding="utf-8"))
    tampered["common_count"] -= 1
    artifact_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        read_reactive_sonic_pool_artifact(artifact_path)


def test_hessian_aware_endpoint_selector_requires_alignment_gain_and_stable_curvature():
    standard, endpoint = _three_atom_ts_definitions()
    coordinates = np.asarray(endpoint.reference_coordinates_angstrom, dtype=float)
    symbols = ("H", "H", "H")
    masses = np.repeat(
        [atomic_mass(atomic_number(symbol)) for symbol in symbols],
        3,
    )
    endpoint_rows = (
        np.asarray(
            build_gic_b_matrix(endpoint, coordinates_angstrom=coordinates).rows,
            dtype=float,
        )
        / np.sqrt(masses)[None, :]
    )
    mode = endpoint_rows[0] / np.linalg.norm(endpoint_rows[0])
    weighted_hessian = np.eye(coordinates.size) - 2.0 * np.outer(mode, mode)
    cartesian_hessian = weighted_hessian * np.sqrt(masses)[:, None] * np.sqrt(masses)[None, :]

    selected = select_endpoint_connectivity_ts_definition(
        standard,
        endpoint,
        symbols,
        coordinates,
        cartesian_hessian,
    )
    retained = select_endpoint_connectivity_ts_definition(
        endpoint,
        endpoint,
        symbols,
        coordinates,
        cartesian_hessian,
    )

    assert selected.selected_chart == "ENDPOINT_CONNECTIVITY_SONIC"
    assert selected.definition is endpoint
    assert selected.endpoint_reaction_mode_alignment == 1.0
    assert selected.standard_best_mode_alignment < 0.8
    assert selected.endpoint_reaction_mode_curvature == 0.0
    assert retained.selected_chart == "STANDARD_TS_SONIC"
    assert retained.reason == "NO_MATERIAL_STABILITY_ADJUSTED_ALIGNMENT_GAIN"


def test_unchanged_connectivity_keeps_minimum_family_rules(tmp_path):
    standard, endpoint = _three_atom_ts_definitions()
    coordinates = np.asarray(endpoint.reference_coordinates_angstrom, dtype=float)

    partition = combine_endpoint_connectivity_sonic_definitions(
        standard,
        endpoint,
        ("H", "H", "H"),
        coordinates,
        reaction_class_id="CONFORMATIONAL",
    )

    assert not partition.connectivity_change
    assert not partition.reactive_family_mixing_allowed
    assert all(gic.family != "TS_REACTIVE_MODE" for gic in partition.definition.gics)
    with pytest.raises(ValueError, match="connectivity change"):
        write_reactive_sonic_pool_artifact(
            tmp_path / "forbidden-cross-family-pool.json",
            partition.reactive_pool_definition,
            common_count=partition.common_count,
            source_topology_ids=("conformer-a", "conformer-b"),
        )
    with pytest.raises(GICForgeContractError, match="family-preserving minimum SONIC"):
        combine_multitopology_reactive_sonic_pool_definitions(
            (standard, endpoint, standard),
            ("H", "H", "H"),
            coordinates,
        )


def test_multitopology_fragment_labels_follow_atom_membership():
    from matrix_smith.gaussian_export import _gaussian_fragment_atoms
    from matrix_smith.reaction_coordinates import _unified_exploration_primitives

    standard, _endpoint = _three_atom_ts_definitions()
    first_primitive = GICPrimitive(
        "P1",
        "TranslateFirst",
        "FRAG_TRANSLATION",
        "FTRANS",
        (3,),
        mode=0,
        ref_atoms=(1, 2),
        refs=("F002", "F001"),
    )
    second_primitive = replace(
        first_primitive,
        atoms=(2,),
        ref_atoms=(1, 3),
        name="TranslateSecond",
    )
    first_gic = FrozenGIC(
        "Q1", "TranslateFirst", "FRAG_TRANSLATION", "A", "P1", "NONE", (("P1", 1.0),)
    )
    second_gic = replace(first_gic, name="TranslateSecond")
    first = replace(standard, primitives=(first_primitive,), gics=(first_gic,))
    second = replace(standard, primitives=(second_primitive,), gics=(second_gic,))

    unified, _identifiers = _unified_exploration_primitives(
        ((first, first_gic), (second, second_gic))
    )
    fragments = _gaussian_fragment_atoms(unified)

    assert len(unified) == 2
    assert len(fragments) == 4
    assert len(set(fragments)) == 4
    assert {frozenset(atoms) for atoms in fragments.values()} == {
        frozenset((3,)),
        frozenset((1, 2)),
        frozenset((2,)),
        frozenset((1, 3)),
    }


def test_hessian_adapted_reactive_pool_is_exact_and_metric_orthogonal():
    standard, endpoint = _three_atom_ts_definitions()
    common = replace(endpoint.gics[2], identifier="C1", name="ConservedBend")
    sources = (
        replace(endpoint.gics[0], identifier="S1", name="SourceR12"),
        replace(endpoint.gics[1], identifier="S2", name="SourceR23"),
        replace(standard.gics[0], identifier="S3", name="SourceMixed"),
    )
    pool = replace(
        endpoint,
        gics=(common, *sources),
        primitive_source="TEST_REACTIVE_POOL",
    )
    coordinates = np.asarray(pool.reference_coordinates_angstrom, dtype=float)
    symbols = ("H", "H", "H")
    masses = np.repeat(
        [atomic_mass(atomic_number(symbol)) for symbol in symbols],
        3,
    )
    weighted_pool = (
        np.asarray(
            build_gic_b_matrix(pool, coordinates_angstrom=coordinates).rows,
            dtype=float,
        )
        / np.sqrt(masses)[None, :]
    )
    conserved = weighted_pool[:1]
    seed = (
        weighted_pool[1]
        - (weighted_pool[1] @ conserved.T @ np.linalg.inv(conserved @ conserved.T)) @ conserved
    )
    seed /= np.linalg.norm(seed)
    weighted_hessian = np.eye(coordinates.size) - 2.0 * np.outer(seed, seed)
    cartesian_hessian = weighted_hessian * np.sqrt(masses)[:, None] * np.sqrt(masses)[None, :]

    result = hessian_adapt_reactive_sonic_pool(
        pool,
        1,
        symbols,
        coordinates,
        cartesian_hessian,
        connectivity_change=True,
    )
    zero_gradient_result = hessian_adapt_reactive_sonic_pool(
        pool,
        1,
        symbols,
        coordinates,
        cartesian_hessian,
        cartesian_gradient_hartree_per_bohr=np.zeros(coordinates.size),
        connectivity_change=True,
    )

    assert result.source_pool_rank == result.reactive_rank == 2
    assert len(result.definition.gics) == result.definition.target_rank == 3
    assert result.definition.gics[0].coefficients == common.coefficients
    assert result.definition.gics[0].family == common.family
    assert {gic.family for gic in result.definition.gics[1:]} == {"TS_REACTIVE_MODE"}
    primitive_function = {
        primitive.identifier: primitive.function for primitive in result.definition.primitives
    }
    assert any(
        {
            primitive_function[primitive_id]
            for primitive_id, _coefficient in gic.coefficients
        }
        == {"R", "A"}
        for gic in result.definition.gics[1:]
    )
    assert result.definition.wilson_tangent_rank == 3
    assert result.common_reactive_metric_orthogonality_residual < 1.0e-12
    assert result.metric_orthogonality_residual < 1.0e-12
    assert result.reactive_off_diagonal_norm_after < 1.0e-12
    assert result.full_spectrum_residual < 1.0e-10
    assert result.reactive_instability_captured
    assert tuple(sorted(result.prioritized_mode_order)) == (0, 1)
    assert not zero_gradient_result.curvature_correction_used
    np.testing.assert_allclose(
        zero_gradient_result.pool_to_reactive_modes,
        result.pool_to_reactive_modes,
        atol=1.0e-12,
    )

    nonstationary_result = hessian_adapt_reactive_sonic_pool(
        pool,
        1,
        symbols,
        coordinates,
        cartesian_hessian,
        cartesian_gradient_hartree_per_bohr=np.linspace(
            -1.0e-5,
            1.0e-5,
            coordinates.size,
        ),
        connectivity_change=True,
    )
    assert nonstationary_result.curvature_correction_used
    assert np.all(np.isfinite(nonstationary_result.pool_to_reactive_modes))

    with pytest.raises(ValueError, match="projected reactive source pool"):
        hessian_adapt_reactive_sonic_pool(
            pool,
            1,
            symbols,
            coordinates,
            cartesian_hessian,
            maximum_numerical_condition=1.1,
            connectivity_change=True,
        )

    contaminated = np.asarray(result.pool_to_reactive_modes, dtype=float).copy()
    contaminated[0, 0] += 0.25
    with pytest.raises(GICForgeContractError, match="reactive complement"):
        materialize_hessian_adapted_reactive_sonic_definition(
            pool,
            1,
            contaminated,
            symbols,
            coordinates,
            allow_reactive_family_mixing=True,
        )
