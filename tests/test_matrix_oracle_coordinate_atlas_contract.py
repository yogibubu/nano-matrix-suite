from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from matrix_chem.coordinate_atlas_contract import (
    ATLAS_FALLBACK_ORDER,
    ATLAS_TASK_EXPLORATION,
    ATLAS_TASK_MINIMUM,
    AtlasBodyPrescription,
    AtlasCandidatePrescription,
    AtlasFamilyCompatibility,
    AtlasInteractionDecision,
    AtlasLocalDomainPrescription,
    AtlasReactiveZonePrescription,
    ORACLE_COORDINATE_ATLAS_OWNER,
    ORACLE_COORDINATE_ATLAS_SCHEMA,
    OracleCoordinateAtlasContract,
    OracleCoordinateAtlasError,
    read_oracle_coordinate_atlas_contract,
    validate_oracle_coordinate_atlas_contract,
    write_oracle_coordinate_atlas_contract,
)
from matrix_chem import (
    COMPLETION_EXACT_RANK,
    COORDINATE_LIBRARY_SCHEMA,
    CoordinateComponent,
    FragmentMembership,
    SALC_LIBRARY_SCHEMA,
    SALC_POINT_GROUP_PROJECTOR,
    coordinate_library_manifest,
    coordinate_selection_units,
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_oracle_sonic_contract,
    salc_library_manifest,
    write_validation_section,
    validate_coordinate_component_transform,
)
from matrix_fragments import write_fragment_build_section
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_oracle.coordinate_atlas import (
    _body_prescriptions,
    build_exploration_coordinate_atlas_contract,
    build_minimum_coordinate_atlas_contract,
)


ROOT = Path(__file__).resolve().parents[1]


def test_linear_bend_components_form_one_indivisible_selection_unit():
    components = (
        CoordinateComponent("R", (1, 2)),
        CoordinateComponent("L", (1, 2, 3), mode=-1, ref_atoms=(4,)),
        CoordinateComponent("L", (3, 2, 1), mode=-2, ref_atoms=(4,)),
    )

    assert coordinate_selection_units(components) == ((0,), (1, 2))
    validate_coordinate_component_transform(components, np.eye(3))


def test_incomplete_or_partially_selected_linear_bend_is_rejected():
    incomplete = (CoordinateComponent("L", (1, 2, 3), mode=-1),)
    with pytest.raises(ValueError, match="indivisible"):
        coordinate_selection_units(incomplete)

    complete = (
        CoordinateComponent("L", (1, 2, 3), mode=-1),
        CoordinateComponent("L", (1, 2, 3), mode=-2),
    )
    with pytest.raises(ValueError, match="indivisible"):
        validate_coordinate_component_transform(
            complete,
            np.asarray(((1.0,), (0.0,))),
        )


def _minimum_contract() -> OracleCoordinateAtlasContract:
    block = AtlasFamilyCompatibility(
        block_id="MINIMUM_CONTACT",
        task_regimes=("MINIMUM",),
        families=("HYDROGEN_BOND_DISTANCE",),
        salc_algorithm_id=SALC_POINT_GROUP_PROJECTOR,
        completion_algorithm_id=COMPLETION_EXACT_RANK,
        substitutions=False,
        require_same_domain=True,
        require_same_irrep=True,
        condition_trigger=None,
        minimum_relative_gain=None,
        rule_id="FAMILY.MINIMUM_CONTACT",
    )
    interaction = AtlasInteractionDecision(
        decision_id="D0001",
        interaction_id="C0001",
        semantic_kind="HYDROGEN_BOND",
        endpoint_a=("ATOM", "2"),
        endpoint_b=("ATOM", "4"),
        fragment_ids=("F001", "F002"),
        graph_role="OPEN",
        delta_beta1=0,
        coordinate_role="PHYSICAL_CONTACT_DISTANCE",
        pseudobond_policy="REQUIRED",
        primitive_candidate_ids=("P0001",),
        rule_id="MINIMUM.CLASSIFIED_STABLE_OPEN_CONTACT",
        evidence=(
            "ORACLE_HYDROGEN_BOND_VDW_DIRECTIONAL@1",
            "CLASSIFIED=TRUE",
            "STABLE=TRUE",
        ),
    )
    return OracleCoordinateAtlasContract(
        schema=ORACLE_COORDINATE_ATLAS_SCHEMA,
        owner=ORACLE_COORDINATE_ATLAS_OWNER,
        policy_id="ORACLE_COORDINATE_SCIENTIFIC_ATLAS",
        policy_version="1",
        policy_sha256="0" * 64,
        coordinate_library_schema=COORDINATE_LIBRARY_SCHEMA,
        coordinate_library_sha256=str(coordinate_library_manifest()["sha256"]),
        salc_library_schema=SALC_LIBRARY_SCHEMA,
        salc_library_sha256=str(salc_library_manifest()["sha256"]),
        task_regime=ATLAS_TASK_MINIMUM,
        topology_hash="topology",
        interactions=(interaction,),
        bodies=(),
        candidates=(
            AtlasCandidatePrescription(
                candidate_id="P0001",
                scientific_role="PHYSICAL_CONTACT_DISTANCE",
                requirement="REQUIRED",
                mixing_block=block.block_id,
                completion_block=block.block_id,
                source_decision_id=interaction.decision_id,
                rule_id="MINIMUM.CLASSIFIED_STABLE_OPEN_CONTACT",
            ),
        ),
        family_compatibility=(block,),
        local_domains=(
            AtlasLocalDomainPrescription(
                domain_id="LD0001",
                interaction_id=interaction.interaction_id,
                reference_fragment_id="F001",
                moving_fragment_id="F002",
                reference_endpoint_atom=2,
                moving_endpoint_atom=4,
                moving_atoms=(4,),
                radial_step_angstrom=0.05,
                axial_half_width_degrees=60.0,
                axial_step_degrees=15.0,
                tilt_degrees=10.0,
                sampling_policy="CONTACT_LOCAL_RIGID_STENCIL_V1",
                topology_guard="PRIMARY_TOPOLOGY_INVARIANT",
                contact_guard="CLASSIFIED_STABLE_OPEN_CONTACT_INVARIANT",
                rule_id="MINIMUM.LOCAL_PSEUDOBOND_CHART_DOMAIN",
            ),
        ),
        reactive_zones=(),
        fallback_order=ATLAS_FALLBACK_ORDER,
        provenance="ORACLE_COORDINATE_SCIENTIFIC_ATLAS@1",
    )


def test_coordinate_atlas_roundtrip_is_hash_guarded(tmp_path):
    target = tmp_path / "atlas.xyzin"
    target.write_text("2\n\nH 0 0 0\nH 1 0 0\n", encoding="utf-8")
    contract = _minimum_contract()
    write_oracle_coordinate_atlas_contract(target, contract)
    assert read_oracle_coordinate_atlas_contract(target) == contract


def test_minimum_atlas_rejects_transition_state_reactive_zone():
    contract = _minimum_contract()
    zone = AtlasReactiveZonePrescription(
        zone_id="TS_REACTIVE_ZONE",
        atoms=(2, 4),
        source_interaction_ids=(contract.interactions[0].interaction_id,),
        excluded_primitive_functions=("L",),
        rule_id="TS.REACTIVE_ZONE_NO_LINEAR_BEND",
    )
    with pytest.raises(OracleCoordinateAtlasError, match="cannot declare TS reactive zones"):
        validate_oracle_coordinate_atlas_contract(replace(contract, reactive_zones=(zone,)))


def test_minimum_atlas_rejects_reactive_support_graph_role():
    contract = _minimum_contract()
    invalid = replace(
        contract,
        interactions=(
            replace(contract.interactions[0], graph_role="REACTIVE_SUPPORT"),
        ),
    )
    with pytest.raises(OracleCoordinateAtlasError, match="only for transition states"):
        validate_oracle_coordinate_atlas_contract(invalid)


def test_minimum_pseudobond_requires_classified_open_contact():
    contract = _minimum_contract()
    invalid = replace(
        contract,
        interactions=(
            replace(
                contract.interactions[0],
                semantic_kind="DISPERSION_ONLY",
            ),
        ),
    )
    with pytest.raises(OracleCoordinateAtlasError, match="explicitly classified"):
        validate_oracle_coordinate_atlas_contract(invalid)


def test_required_minimum_pseudobond_requires_exactly_one_local_domain():
    contract = _minimum_contract()
    with pytest.raises(OracleCoordinateAtlasError, match="correspond exactly"):
        validate_oracle_coordinate_atlas_contract(replace(contract, local_domains=()))


def test_local_domain_cannot_change_contact_fragment_ownership():
    contract = _minimum_contract()
    invalid_domain = replace(
        contract.local_domains[0],
        moving_fragment_id=contract.local_domains[0].reference_fragment_id,
    )
    with pytest.raises(OracleCoordinateAtlasError, match="fragment ownership"):
        validate_oracle_coordinate_atlas_contract(
            replace(contract, local_domains=(invalid_domain,))
        )


def test_minimum_closing_contact_cannot_be_a_pseudobond():
    contract = _minimum_contract()
    invalid = replace(
        contract,
        interactions=(
            replace(
                contract.interactions[0],
                graph_role="CLOSING",
                delta_beta1=1,
            ),
        ),
    )
    with pytest.raises(OracleCoordinateAtlasError, match="only for OPEN"):
        validate_oracle_coordinate_atlas_contract(invalid)


def test_minimum_required_pseudobond_allows_complementary_rigid_pose_chart():
    contract = _minimum_contract()
    with_body = replace(
        contract,
        bodies=(
            AtlasBodyPrescription(
                body_id="F001",
                atoms=(1, 2, 3),
                dimension="NONLINEAR",
                translation_dofs=3,
                orientation_dofs=3,
                pose_chart="QUATERNION",
                pose_role="REFERENCE",
                rule_id="BODY.NONLINEAR_QUATERNION",
            ),
        ),
    )
    validate_oracle_coordinate_atlas_contract(with_body)
    without_body = replace(
        contract,
        candidates=(
            *contract.candidates,
            AtlasCandidatePrescription(
                candidate_id="P0002",
                scientific_role="FRAGMENT_POSE_SUPPORT",
                requirement="OPTIONAL",
                mixing_block="MINIMUM_CONTACT",
                completion_block="MINIMUM_CONTACT",
                source_decision_id="",
                rule_id="MINIMUM.POSE_SUPPORT",
            ),
        ),
    )
    # The frozen candidate catalogue may contain an inactive pose alternative
    # even when no body chart is materialized; SMITH simply cannot select it.
    validate_oracle_coordinate_atlas_contract(without_body)


def test_minimum_atlas_rejects_allowed_or_active_nonstable_contacts():
    contract = _minimum_contract()
    allowed = replace(
        contract,
        interactions=(
            replace(contract.interactions[0], pseudobond_policy="ALLOWED"),
        ),
    )
    with pytest.raises(OracleCoordinateAtlasError, match="binary"):
        validate_oracle_coordinate_atlas_contract(allowed)

    fallback = replace(
        contract,
        interactions=(
            replace(
                contract.interactions[0],
                coordinate_role="OBSERVABLE_ONLY",
                pseudobond_policy="FORBIDDEN",
                rule_id="MINIMUM.QUATERNION_POSE_FALLBACK",
            ),
        ),
        candidates=(
            replace(
                contract.candidates[0],
                scientific_role="PHYSICAL_CONTACT_DISTANCE",
                requirement="OPTIONAL",
            ),
        ),
    )
    with pytest.raises(OracleCoordinateAtlasError, match="forbidden observable"):
        validate_oracle_coordinate_atlas_contract(fallback)


@pytest.mark.parametrize(
    ("source", "expected_policies"),
    (
        (
            ROOT
            / "packages"
            / "matrix-oracle"
            / "src"
            / "matrix_oracle"
            / "data"
            / "examples"
            / "water_dimer.xyz",
            {"REQUIRED"},
        ),
        (
            ROOT / "tests" / "fixtures" / "golden_corpus" / "formic_acid_water.xyz",
            {"REQUIRED", "FORBIDDEN"},
        ),
    ),
)
def test_minimum_atlas_freezes_open_and_closing_contact_policy(
    tmp_path, source, expected_policies
):
    target = tmp_path / f"{source.stem}.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    atlas = read_oracle_coordinate_atlas_contract(target)
    assert atlas.task_regime == "MINIMUM"
    assert {item.pseudobond_policy for item in atlas.interactions} == expected_policies
    assert all(
        item.semantic_kind != "UNCLASSIFIED_DISPERSIVE"
        for item in atlas.interactions
    )
    if "REQUIRED" in expected_policies:
        assert len(atlas.bodies) == 2
        assert sum(body.pose_role == "REFERENCE" for body in atlas.bodies) == 1
        assert all(
            item.requirement == "OPTIONAL"
            for item in atlas.candidates
            if item.scientific_role == "FRAGMENT_POSE_SUPPORT"
        )
        pseudobond_blocks = tuple(
            item
            for item in atlas.family_compatibility
            if item.block_id == "MINIMUM_CONTACT::PSEUDOBOND"
        )
        assert len(pseudobond_blocks) == 1
        assert {
            "FRAG_DISTANCE",
            "PSEUDO_BOND_BEND",
            "PSEUDO_BOND_TORSION",
        }.issubset(pseudobond_blocks[0].families)
    assert all(
        item.coordinate_role == "OBSERVABLE_ONLY"
        for item in atlas.interactions
        if item.pseudobond_policy == "FORBIDDEN"
    )


def test_classified_open_contact_in_hysteresis_band_uses_quaternion_pose(tmp_path):
    source = (
        ROOT
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "water_dimer.xyz"
    )
    target = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    sonic = read_oracle_sonic_contract(target)
    assert sonic.auxiliary_contacts
    uncertain = replace(
        sonic,
        auxiliary_contacts=tuple(
            replace(contact, rho_vdw=0.975)
            for contact in sonic.auxiliary_contacts
        ),
    )
    geometry = read_enriched_xyz(target)
    atlas = build_minimum_coordinate_atlas_contract(
        uncertain,
        coordinates_angstrom=np.asarray(
            geometry.coordinates_angstrom,
            dtype=float,
        ),
    )

    assert {item.pseudobond_policy for item in atlas.interactions} == {"FORBIDDEN"}
    assert {item.coordinate_role for item in atlas.interactions} == {
        "OBSERVABLE_ONLY"
    }
    assert {item.rule_id for item in atlas.interactions} == {
        "MINIMUM.QUATERNION_POSE_FALLBACK"
    }
    assert len(atlas.bodies) == 2
    assert {body.pose_chart for body in atlas.bodies} == {"QUATERNION"}
    contact_candidate_ids = {
        candidate_id
        for contact in uncertain.auxiliary_contacts
        for candidate_id in contact.primitive_candidate_ids
    }
    assert contact_candidate_ids
    assert all(
        item.requirement == "FORBIDDEN"
        and item.scientific_role == "OBSERVABLE_ONLY"
        for item in atlas.candidates
        if item.candidate_id in contact_candidate_ids
    )


def test_explicit_quaternion_minimum_keeps_stable_contact_observable(tmp_path):
    source = (
        ROOT
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "water_dimer.xyz"
    )
    target = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(
        target,
        minimum_fragment_representation="quaternion",
    )
    atlas = read_oracle_coordinate_atlas_contract(target)

    assert {item.pseudobond_policy for item in atlas.interactions} == {"FORBIDDEN"}
    assert {item.coordinate_role for item in atlas.interactions} == {
        "OBSERVABLE_ONLY"
    }
    assert {item.rule_id for item in atlas.interactions} == {
        "MINIMUM.EXPLICIT_QUATERNION_POSE_COMPARISON"
    }
    assert all(
        "EXPLICIT_FRAGMENT_REPRESENTATION=QUATERNION" in item.evidence
        for item in atlas.interactions
    )
    assert len(atlas.bodies) == 2
    assert {body.pose_chart for body in atlas.bodies} == {"QUATERNION"}


def test_explicit_pseudobond_minimum_fails_without_classified_stable_contact(tmp_path):
    source = ROOT / "benchmarks" / "link" / "noncovalent_optimizer_publication" / "methane_dimer.xyz"
    target = tmp_path / "methane_dimer.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)

    with pytest.raises(ValueError, match="ORACLE-classified stable open"):
        write_oracle_sonic_contract_from_xyzin(
            target,
            minimum_fragment_representation="pseudo-bonds",
        )


def test_stable_minimum_contact_becomes_pose_observable_during_exploration(tmp_path):
    source = (
        ROOT
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "water_dimer.xyz"
    )
    target = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    sonic = read_oracle_sonic_contract(target)
    geometry = read_enriched_xyz(target)
    minimum = build_minimum_coordinate_atlas_contract(
        sonic,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom, dtype=float),
    )
    exploration = build_exploration_coordinate_atlas_contract(
        sonic,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom, dtype=float),
    )

    assert minimum.task_regime == ATLAS_TASK_MINIMUM
    assert {item.pseudobond_policy for item in minimum.interactions} == {"REQUIRED"}
    assert len(minimum.bodies) == 2
    assert all(item.pose_chart == "QUATERNION" for item in minimum.bodies)
    minimum_pose_candidates = tuple(
        item
        for item in minimum.candidates
        if item.scientific_role == "FRAGMENT_POSE_SUPPORT"
    )
    assert minimum_pose_candidates
    assert all(item.requirement == "OPTIONAL" for item in minimum_pose_candidates)
    assert exploration.task_regime == ATLAS_TASK_EXPLORATION
    assert {item.pseudobond_policy for item in exploration.interactions} == {
        "FORBIDDEN"
    }
    assert {item.coordinate_role for item in exploration.interactions} == {
        "OBSERVABLE_ONLY"
    }
    assert len(exploration.bodies) == 2
    assert all(item.pose_chart == "QUATERNION" for item in exploration.bodies)
    pose_candidates = tuple(
        item
        for item in exploration.candidates
        if item.scientific_role == "FRAGMENT_POSE_SUPPORT"
    )
    assert pose_candidates
    assert all(item.requirement == "OPTIONAL" for item in pose_candidates)


def test_unclassified_dispersive_minimum_is_pose_only(tmp_path):
    source = (
        ROOT
        / "benchmarks"
        / "link"
        / "noncovalent_optimizer_publication"
        / "methane_dimer.xyz"
    )
    target = tmp_path / "methane_dimer.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    atlas = read_oracle_coordinate_atlas_contract(target)
    from matrix_chem.coordinate_atlas_contract import AtlasFragmentPairLookup
    assert not atlas.interactions
    assert len(atlas.implicit_unclassified_fragments) == 2
    decisions = AtlasFragmentPairLookup(atlas).for_pair(*atlas.implicit_unclassified_fragments)
    assert {item.semantic_kind for item in decisions} == {
        "UNCLASSIFIED_DISPERSIVE"
    }
    assert {item.pseudobond_policy for item in decisions} == {"FORBIDDEN"}
    assert {item.coordinate_role for item in decisions} == {"OBSERVABLE_ONLY"}
    assert len(atlas.bodies) == 2
    assert {item.dimension for item in atlas.bodies} == {"NONLINEAR"}
    assert {item.pose_chart for item in atlas.bodies} == {"QUATERNION"}
    assert {item.orientation_dofs for item in atlas.bodies} == {3}
    assert sum(item.pose_role == "REFERENCE" for item in atlas.bodies) == 1


def test_body_atlas_is_dimension_aware_and_has_one_reference():
    bodies = _body_prescriptions(
        (
            FragmentMembership("F001", (1,)),
            FragmentMembership("F002", (2, 3)),
            FragmentMembership("F003", (4, 5, 6)),
        ),
        np.asarray(
            (
                (10.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 3.0, 0.0),
                (1.0, 3.0, 0.0),
                (0.0, 4.0, 1.0),
            )
        ),
    )
    by_id = {item.body_id: item for item in bodies}
    assert (by_id["F001"].dimension, by_id["F001"].orientation_dofs) == ("POINT", 0)
    assert (by_id["F002"].dimension, by_id["F002"].orientation_dofs) == ("LINEAR", 2)
    assert (by_id["F003"].dimension, by_id["F003"].orientation_dofs) == ("NONLINEAR", 3)
    assert by_id["F001"].pose_chart == "NONE"
    assert by_id["F002"].pose_chart == by_id["F003"].pose_chart == "QUATERNION"
    assert by_id["F003"].pose_role == "REFERENCE"
