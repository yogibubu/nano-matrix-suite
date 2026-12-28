from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    TS_CHART_MINIMUM_LIKE,
    TS_CHART_REACTIVE_DISTANCE,
    TS_CHART_REACTIVE_PSEUDOBOND,
    preprocess_to_enriched_xyz,
    read_oracle_coordinate_atlas_contract,
    read_oracle_sonic_contract,
    read_oracle_transition_state_geometry_contract,
    write_oracle_transition_state_geometry_contract,
    write_validation_section,
)
from matrix_fragments import write_fragment_build_section
from matrix_oracle import (
    TRANSITION_STATE_SINGLE_GEOMETRY_CATALOG,
    TransitionStateGeometryFeatures,
    build_oracle_transition_state_geometry_contract_from_xyzin,
    build_transition_state_coordinate_atlas_contract,
    classify_transition_state_geometry_features,
    write_oracle_sonic_contract_from_xyzin,
    write_oracle_transition_state_geometry_contract_from_xyzin,
    write_transition_state_coordinate_atlas_contract,
)
from matrix_oracle.cli import main as oracle_main
from matrix_smith import write_gicforge_build_sections
from matrix_smith.contracts import GICForgeContractError


def _prepare_xyzin(
    tmp_path: Path,
    name: str,
    atoms: tuple[str, ...],
    coordinates: tuple[tuple[float, float, float], ...],
    *, transitional_contact_policy="compact-protected",
) -> Path:
    source = tmp_path / f"{name}.xyz"
    source.write_text(
        "\n".join(
            (
                str(len(atoms)),
                name,
                *(
                    f"{atom} {x:.10f} {y:.10f} {z:.10f}"
                    for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / f"{name}.xyzin"
    preprocess_to_enriched_xyz(source, target, transitional_contact_policy=transitional_contact_policy)
    write_fragment_build_section(target)
    write_validation_section(target)
    return target


def test_catalog_is_ordered_and_has_open_reactive_fallback() -> None:
    priorities = tuple(rule.priority for rule in TRANSITION_STATE_SINGLE_GEOMETRY_CATALOG)
    assert priorities == tuple(sorted(priorities))
    assert TRANSITION_STATE_SINGLE_GEOMETRY_CATALOG[-1].category_id == (
        "UNCLASSIFIED_REACTIVE_KERNEL"
    )
    assert TRANSITION_STATE_SINGLE_GEOMETRY_CATALOG[-1].chart_policy == (
        TS_CHART_REACTIVE_PSEUDOBOND
    )


def test_catalog_distinguishes_symmetric_bridge_and_hypervalent_substitution() -> None:
    bridge = TransitionStateGeometryFeatures(
        natoms=3,
        atomic_numbers=(8, 1, 8),
        bonds=((1, 2), (2, 3)),
        breaking=(),
        forming=(),
        stable_degree=(1, 2, 1),
        symmetry_permutations=((3, 2, 1),),
    )
    substitution = TransitionStateGeometryFeatures(
        natoms=6,
        atomic_numbers=(6, 1, 1, 1, 17, 17),
        bonds=((1, 2), (1, 3), (1, 4)),
        breaking=((1, 5),),
        forming=((1, 6),),
        stable_degree=(3, 1, 1, 1, 0, 0),
        symmetry_permutations=((1, 2, 3, 4, 6, 5),),
    )

    bridge_rule = classify_transition_state_geometry_features(bridge)
    substitution_rule = classify_transition_state_geometry_features(substitution)

    assert bridge_rule.category_id == "SYMMETRIC_MONOVALENT_BRIDGE_MINIMUM"
    assert bridge_rule.chart_policy == TS_CHART_MINIMUM_LIKE
    assert substitution_rule.category_id == "SYMMETRIC_HYPERVALENT_SUBSTITUTION"
    assert substitution_rule.chart_policy == TS_CHART_REACTIVE_PSEUDOBOND


def test_topology_preserving_ts_is_prescribed_as_minimum_like(tmp_path: Path) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "water",
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
    )

    contract = write_oracle_transition_state_geometry_contract_from_xyzin(target)

    assert contract.category_id == "TOPOLOGY_PRESERVING_MINIMUM_LIKE"
    assert contract.chart_policy == TS_CHART_MINIMUM_LIKE
    assert contract.reaction_kernel == ()
    assert contract.prescribed_pseudobonds == ()
    assert read_oracle_transition_state_geometry_contract(target) == contract
    atlas = read_oracle_coordinate_atlas_contract(target)
    assert atlas.task_regime == "TRANSITION_STATE"
    assert atlas.interactions[0].semantic_kind == "NO_RESOLVED_LOCAL_KERNEL"
    assert atlas.interactions[0].pseudobond_policy == "FORBIDDEN"


def test_single_geometry_ts_recovers_two_arms_of_a_singleton_atom_transfer(
    tmp_path: Path,
) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "extended-proton-transfer",
        ("N", "C", "O", "H"),
        (
            (-1.141, 0.000, 0.000),
            (0.000, -1.000, 0.000),
            (1.141, 0.000, 0.000),
            (0.000, 1.400, 0.000),
        ),
    )

    contract = write_oracle_transition_state_geometry_contract_from_xyzin(target)

    assert contract.category_id == "ATOM_TRANSFER"
    assert contract.chart_policy == TS_CHART_REACTIVE_PSEUDOBOND
    assert tuple((edge.atoms, edge.role, edge.kind) for edge in contract.reaction_kernel) == (
        ((1, 4), "FORMING", "SINGLETON_MONOVALENT_TRANSFER"),
        ((3, 4), "FORMING", "SINGLETON_MONOVALENT_TRANSFER"),
    )
    assert len(contract.prescribed_pseudobonds) == 1
    atlas = read_oracle_coordinate_atlas_contract(target)
    assert sum(
        interaction.coordinate_role == "REACTION_DISTANCE"
        for interaction in atlas.interactions
    ) == 1
    assert sum(
        interaction.coordinate_role == "OBSERVABLE_ONLY"
        for interaction in atlas.interactions
    ) == 1


def test_single_geometry_ts_recovers_two_close_arms_of_singleton_atom_transfer(
    tmp_path: Path,
) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "local-proton-transfer",
        ("N", "C", "O", "H"),
        (
            (-1.045, 0.000, 0.000),
            (0.000, -1.000, 0.000),
            (1.045, 0.000, 0.000),
            (-0.058, 0.846, 0.000),
        ),
    )

    contract = write_oracle_transition_state_geometry_contract_from_xyzin(target)

    assert contract.category_id == "ATOM_TRANSFER"
    assert tuple((edge.atoms, edge.role, edge.kind) for edge in contract.reaction_kernel) == (
        ((1, 4), "FORMING", "EXTENDED_COVALENT"),
        ((3, 4), "FORMING", "EXTENDED_COVALENT"),
    )


def test_single_geometry_ts_marks_a_real_local_transfer_bond_as_breaking(
    tmp_path: Path,
) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "bonded-proton-transfer",
        ("N", "H", "O"),
        (
            (0.000, 0.000, 0.000),
            (1.050, 0.000, 0.000),
            (2.450, 0.000, 0.000),
        ),
    )

    contract = write_oracle_transition_state_geometry_contract_from_xyzin(target)

    assert contract.category_id == "ATOM_TRANSFER"
    assert tuple((edge.atoms, edge.role, edge.kind) for edge in contract.reaction_kernel) == (
        ((1, 2), "BREAKING", "LOCAL_MONOVALENT_TRANSFER"),
        ((2, 3), "FORMING", "EXTENDED_COVALENT"),
    )


def test_oracle_cli_materializes_ts_contract_only_when_requested(
    tmp_path: Path,
) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    target = tmp_path / "water.xyzin"

    assert oracle_main(
        [
            "analyze",
            str(source),
            "-o",
            str(target),
            "--stationary-point",
            "transition-state",
        ]
    ) == 0

    contract = read_oracle_transition_state_geometry_contract(target)
    assert contract.source == "SINGLE_GEOMETRY"
    assert contract.chart_policy == TS_CHART_MINIMUM_LIKE


def test_reactive_ts_freezes_exact_kernel_and_pseudobonds(tmp_path: Path) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "baker16",
        ("P", "O", "O", "O", "O", "H", "H"),
        (
            (0.29015481, 0.01099109, 0.16485811),
            (1.01654266, -1.22527023, -0.11013034),
            (1.09531523, 1.15295642, -0.25850079),
            (-1.42197048, 0.00560867, -0.82962489),
            (-1.03056820, 0.10370346, 0.95143014),
            (-1.50260694, -0.80537727, -1.31778380),
            (-2.00617117, -0.11970116, 0.16964455),
        ),
        transitional_contact_policy="pauling-only",
    )

    contract = build_oracle_transition_state_geometry_contract_from_xyzin(target)

    assert contract.chart_policy == TS_CHART_REACTIVE_PSEUDOBOND
    assert tuple((edge.atoms, edge.role) for edge in contract.reaction_kernel) == (
        ((1, 4), "FORMING"),
        ((4, 7), "BREAKING"),
        ((5, 7), "FORMING"),
    )
    assert tuple(record.atoms for record in contract.prescribed_pseudobonds) == (
        (1, 4),
        (5, 7),
    )
    atlas = build_transition_state_coordinate_atlas_contract(contract)
    assert atlas.task_regime == "TRANSITION_STATE"
    assert {
        tuple(sorted((int(item.endpoint_a[1]), int(item.endpoint_b[1]))))
        for item in atlas.interactions
        if item.pseudobond_policy == "REQUIRED"
    } == {(1, 4), (5, 7)}
    radial = next(
        block for block in atlas.family_compatibility if block.block_id == "TS_RADIAL"
    )
    from matrix_oracle.coordinate_atlas import coordinate_atlas_policy_manifest

    policy = coordinate_atlas_policy_manifest()["transition_state_radial_conditioning"]
    assert radial.families == ("STRETCH", "TS_REACTION_DISTANCE")
    assert radial.condition_trigger == policy["condition_trigger"] == 10.0
    assert radial.minimum_relative_gain == policy["minimum_relative_gain"] == 0.05


def test_ts_lifecycle_records_candidates_without_mutating_frozen_anchor(
    tmp_path: Path,
) -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "smith"
        / "baker_ts"
        / "geometries"
        / "03_h2co.xyz"
    )
    target = tmp_path / "03_h2co.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    contract = build_oracle_transition_state_geometry_contract_from_xyzin(target)
    anchored_edge = contract.reaction_kernel[0]
    incomplete_anchor = replace(
        contract,
        chart_policy=TS_CHART_REACTIVE_DISTANCE,
        reaction_kernel=(anchored_edge,),
        prescribed_pseudobonds=(),
        descriptors=tuple(
            (
                name,
                f"{anchored_edge.atoms[0]}-{anchored_edge.atoms[1]}"
                if name == "DISTANCE_ONLY_KERNEL_EDGES"
                else value,
            )
            for name, value in contract.descriptors
        ),
    )

    rebuilt = build_oracle_transition_state_geometry_contract_from_xyzin(
        target,
        lifecycle_anchor=incomplete_anchor,
    )

    assert tuple(edge.atoms for edge in rebuilt.reaction_kernel) == tuple(
        edge.atoms for edge in incomplete_anchor.reaction_kernel
    )
    assert rebuilt.prescribed_pseudobonds == ()
    assert rebuilt.category_id == incomplete_anchor.category_id
    assert rebuilt.chart_policy == incomplete_anchor.chart_policy
    descriptors = dict(rebuilt.descriptors)
    excluded = tuple(
        edge.atoms for edge in contract.reaction_kernel[1:]
    )
    assert descriptors["LIFECYCLE_PERCEIVED_OUTSIDE_ANCHOR"] == ",".join(
        f"{left}-{right}" for left, right in excluded
    )
    assert rebuilt.provenance == "ORACLE_TS_LIFECYCLE_KERNEL_ANCHOR@2"


def test_ts_lifecycle_preserves_a_reactive_pseudobond_that_becomes_adjacent(
    tmp_path: Path,
) -> None:
    atoms = ("C", "C", "H", "H", "H", "H", "H", "H")
    source = _prepare_xyzin(
        tmp_path,
        "reactive-source",
        atoms,
        (
            (0.707569, 0.022576, -0.009544),
            (-0.669228, 0.177679, -0.004436),
            (0.477695, -1.556430, 0.349239),
            (-1.044594, -1.775035, -0.031752),
            (1.247671, -0.081132, -0.949787),
            (1.349031, 0.409843, 0.787881),
            (-1.218848, 0.344459, 0.923542),
            (-1.267865, 0.271888, -0.912528),
        ),
    )
    write_oracle_sonic_contract_from_xyzin(source)
    anchor = write_oracle_transition_state_geometry_contract_from_xyzin(source)
    target = _prepare_xyzin(
        tmp_path,
        "reactive-final",
        atoms,
        (
            (0.825407, 0.180156, -0.029363),
            (-0.596159, -0.110481, 0.025632),
            (0.131507, -1.033435, 0.042695),
            (-1.174019, -1.854914, 0.122506),
            (1.350793, 0.182076, -0.965791),
            (1.406105, 0.263957, 0.869847),
            (-1.116144, 0.123953, 0.939734),
            (-1.171878, 0.048422, -0.871194),
        ),
    )
    write_oracle_sonic_contract_from_xyzin(target)
    rebuilt = write_oracle_transition_state_geometry_contract_from_xyzin(
        target,
        lifecycle_anchor=anchor,
    )
    assert tuple((edge.atoms, edge.role) for edge in rebuilt.reaction_kernel) == tuple(
        (edge.atoms, edge.role) for edge in anchor.reaction_kernel
    )
    assert tuple(record.atoms for record in rebuilt.prescribed_pseudobonds) == ((2, 4),)
    assert dict(rebuilt.descriptors)["DISTANCE_ONLY_KERNEL_EDGES"] == "1-3"


def test_smith_requires_oracle_contract_and_does_not_whitelist_category(
    tmp_path: Path,
) -> None:
    target = _prepare_xyzin(
        tmp_path,
        "baker24",
        ("H", "N", "C", "H", "H"),
        (
            (1.05037039, 0.75849570, 0.34819232),
            (0.55730263, -0.01650550, -0.04710167),
            (-0.64265799, -0.02562688, -0.05031200),
            (0.01286419, -0.96550192, 0.56362960),
            (-1.14955828, 0.74177360, 0.34230693),
        ),
    )
    with pytest.raises(GICForgeContractError, match="requires a valid ORACLE"):
        write_gicforge_build_sections(target, fragment_context="transition_state")

    contract = build_oracle_transition_state_geometry_contract_from_xyzin(target)
    extensible = replace(contract, category_id="FUTURE_CATALOG_CATEGORY")
    write_oracle_transition_state_geometry_contract(target, extensible)
    write_oracle_sonic_contract_from_xyzin(target)
    write_oracle_transition_state_geometry_contract(target, extensible)
    write_transition_state_coordinate_atlas_contract(
        target,
        extensible,
        read_oracle_sonic_contract(target),
    )
    definition = write_gicforge_build_sections(
        target,
        fragment_context="transition_state",
    )

    assert definition.rank == definition.target_rank == 9
    assert "TS_GEOMETRY_CLASS FUTURE_CATALOG_CATEGORY" in definition.semantic_diagnostics
    rows = np.asarray(definition.reference_coordinates_angstrom)
    assert rows.shape == (5, 3)
