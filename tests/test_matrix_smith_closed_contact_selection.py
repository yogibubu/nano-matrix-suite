from __future__ import annotations

from pathlib import Path

import numpy as np

from matrix_chem import (
    AuxiliaryContact,
    ContactEndpoint,
    FragmentMembership,
    ORACLE_SONIC_CONTRACT_OWNER,
    ORACLE_SONIC_CONTRACT_SCHEMA,
    OracleSonicContract,
    PrimaryTopology,
    PrimitiveCandidate,
    preprocess_to_enriched_xyz,
    primary_topology_hash,
    read_enriched_xyz,
    read_molecular_symmetry,
    write_oracle_sonic_contract,
    write_validation_section,
)
from dataclasses import replace

import pytest

from matrix_link import coordinate_model_from_xyzin, validate_link_onic_contract
from matrix_fragments import write_fragment_build_section
from matrix_smith import (
    build_gic_definition_from_oracle_contract,
    select_closed_contact_pose,
    write_gic_definition_from_oracle_contract,
)
from matrix_smith.models import GICPrimitive
from matrix_smith.numerics import _analytic_b_row
from matrix_oracle import (
    chemical_perception_policy_manifest,
    perceive_local_perception_domains,
    write_minimum_coordinate_atlas_contract,
    write_oracle_sonic_contract_from_xyzin,
)


ROOT = Path(__file__).resolve().parents[1]


def _closed_water_pair(tmp_path):
    source = tmp_path / "closed-water-pair.xyz"
    source.write_text(
        "\n".join(
            (
                "6",
                "asymmetric double-contact water pair",
                "O 0.000 0.000 0.000",
                "H 0.957 0.000 0.000",
                "H -0.173 0.911 0.041",
                "O 3.011 0.247 -0.163",
                "H 3.862 0.591 0.079",
                "H 2.651 1.102 -0.411",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "closed-water-pair.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    geometry = read_enriched_xyz(target)
    coords = np.asarray(geometry.coordinates_angstrom, dtype=float)
    symmetry = read_molecular_symmetry(target)
    assert symmetry.point_group.upper() == "C1"

    fragments = (
        FragmentMembership("F001", (1, 2, 3)),
        FragmentMembership("F002", (4, 5, 6)),
    )
    bonds = ((1, 2), (1, 3), (4, 5), (4, 6))
    numbers = (8, 1, 1, 8, 1, 1)
    topology = PrimaryTopology(
        natoms=6,
        atomic_numbers=numbers,
        bonds=bonds,
        rings=(),
        fragments=fragments,
        topology_hash=primary_topology_hash(numbers, bonds, (), fragments),
        cycle_rank=0,
        symmetry_permutations=tuple(operation.permutation for operation in symmetry.operations),
    )

    candidates: list[PrimitiveCandidate] = []

    def add(
        identifier: str,
        primitive: GICPrimitive,
        *,
        owner: str,
        domain: str,
        units: str,
        refs: tuple[str, ...] = (),
    ) -> None:
        row = _analytic_b_row(
            primitive,
            coords,
            reference_coords=coords if primitive.function == "FROT" else None,
        )
        candidates.append(
            PrimitiveCandidate(
                candidate_id=identifier,
                function=primitive.function,
                atoms=primitive.atoms,
                mode=primitive.mode,
                ref_atoms=primitive.ref_atoms,
                refs=refs or primitive.refs,
                family=primitive.family,
                units=units,
                owner_id=owner,
                domain_id=domain,
                analytic_wilson_row=tuple(float(value) for value in row),
                provenance="ORACLE_TEST_BUILDER@1",
            )
        )

    ordinary = (
        GICPrimitive("B1", "B1", "STRETCH", "R", (1, 2)),
        GICPrimitive("B2", "B2", "STRETCH", "R", (1, 3)),
        GICPrimitive("A1", "A1", "BEND", "A", (2, 1, 3)),
        GICPrimitive("B3", "B3", "STRETCH", "R", (4, 5)),
        GICPrimitive("B4", "B4", "STRETCH", "R", (4, 6)),
        GICPrimitive("A2", "A2", "BEND", "A", (5, 4, 6)),
    )
    for primitive in ordinary:
        add(
            primitive.identifier,
            primitive,
            owner="PRIMARY_TOPOLOGY",
            domain="PRIMARY_TOPOLOGY",
            units="ANGSTROM" if primitive.function == "R" else "RADIAN",
        )

    contact_specs = (("C1R", "C001", (2, 4)), ("C2R", "C002", (5, 1)))
    for identifier, owner, atoms in contact_specs:
        add(
            identifier,
            GICPrimitive(identifier, identifier, "HBOND_DISTANCE", "R", atoms),
            owner=owner,
            domain="AUXILIARY_CONTACTS",
            units="ANGSTROM",
        )

    for mode in range(3):
        identifier = f"T{mode + 1}"
        refs = ("F002", "F001", "REF_FRAME_ATOMS=2,3")
        add(
            identifier,
            GICPrimitive(
                identifier,
                identifier,
                "FRAG_TRANSLATION",
                "FTRANS",
                (4, 5, 6),
                mode=mode,
                ref_atoms=(1, 2, 3),
                ref_frame_atoms=(2, 3),
            ),
            owner="FRAGMENT_PAIR:F001|F002",
            domain="FRAGMENT_POSE",
            units="ANGSTROM",
            refs=refs,
        )
    for mode in range(3):
        identifier = f"Q{mode + 1}"
        refs = ("F002", "F001", "FRAME_ATOMS=5,6", "REF_FRAME_ATOMS=2,3")
        add(
            identifier,
            GICPrimitive(
                identifier,
                identifier,
                "FRAG_ORIENTATION",
                "FROT",
                (4, 5, 6),
                mode=mode,
                ref_atoms=(1, 2, 3),
                frame_atoms=(5, 6),
                ref_frame_atoms=(2, 3),
            ),
            owner="FRAGMENT_PAIR:F001|F002",
            domain="FRAGMENT_POSE",
            units="RADIAN",
            refs=refs,
        )

    contacts = []
    for index, (candidate_id, contact_id, atoms) in enumerate(contact_specs):
        distance = float(np.linalg.norm(coords[atoms[0] - 1] - coords[atoms[1] - 1]))
        contacts.append(
            AuxiliaryContact(
                contact_id=contact_id,
                kind="HYDROGEN_BOND",
                endpoint_a=ContactEndpoint("ATOM", str(atoms[0])),
                endpoint_b=ContactEndpoint("ATOM", str(atoms[1])),
                rho_vdw=0.8,
                distance_angstrom=distance,
                directional_descriptors=(("D_H_A_ANGLE_DEGREES", 170.0),),
                confidence=0.9,
                persistence=0.8,
                provider="ORACLE_HBOND",
                provider_version="1",
                fragment_ids=("F001", "F002"),
                symmetry_orbit_id=f"OC{index + 1:03d}",
                delta_beta1_if_added=index,
                open_or_closing="OPEN" if index == 0 else "CLOSING",
                primitive_candidate_ids=(candidate_id,),
                provenance="ORACLE_HBOND@1",
            )
        )
    contract = OracleSonicContract(
        schema=ORACLE_SONIC_CONTRACT_SCHEMA,
        owner=ORACLE_SONIC_CONTRACT_OWNER,
        primary_topology=topology,
        multicenter_domains=(),
        structural_sites=(),
        auxiliary_contacts=tuple(contacts),
        primitive_candidates=tuple(candidates),
        primary_cycle_rank=0,
        auxiliary_cycle_rank=1,
        provenance="ORACLE_TEST_BUILDER@1",
        local_perception_domains=perceive_local_perception_domains(
            numbers,
            coords,
            tuple((left - 1, right - 1) for left, right in bonds),
            (),
            effective_atomic_numbers=tuple(float(value) for value in numbers),
        ),
        chemical_policy_sha256=chemical_perception_policy_manifest()["sha256"],
    )
    write_oracle_sonic_contract(target, contract)
    write_minimum_coordinate_atlas_contract(target)
    return target


def test_closed_contact_pose_uses_two_contacts_and_four_original_pose_functions(tmp_path):
    target = _closed_water_pair(tmp_path)
    selection = select_closed_contact_pose(target)
    assert selection.policy == "CONTACT_POSE"
    assert selection.intrafragment_rank == 6
    assert selection.contact_rank == 2
    assert selection.relative_rank == 6
    assert len(selection.contact_coordinates) == 2
    assert len(selection.pose_candidate_ids) == 4
    assert set(selection.pose_candidate_ids).issubset({"T1", "T2", "T3", "Q1", "Q2", "Q3"})
    assert np.isfinite(selection.normalized_relative_condition_number)


def test_closed_contact_pure_pose_fallback_keeps_contacts_as_observables(tmp_path):
    target = _closed_water_pair(tmp_path)
    selection = select_closed_contact_pose(target, contact_realization_available=False)
    assert selection.policy == "PURE_POSE_FALLBACK"
    assert selection.contact_coordinates == ()
    assert len(selection.pose_candidate_ids) == 6
    assert selection.observable_contact_ids == ("C001", "C002")
    assert selection.fallback_reason


def test_closed_contact_contract_uses_only_open_classified_contact_as_pseudobond(tmp_path):
    target = _closed_water_pair(tmp_path)
    definition = build_gic_definition_from_oracle_contract(target)
    assert definition.rank == definition.target_rank == 12
    assert definition.pseudo_bonds == ((2, 4),)
    assert definition.pseudo_bond_kinds == ("HYDROGEN_BOND",)
    assert len(definition.gics) == 12
    assert (
        "CLOSED_CONTACT_POLICY PSEUDOBOND_CONTACT_NATURAL_COORDINATES"
        in definition.semantic_diagnostics
    )
    assert "ONIC_CORE COMMON_TYPED_NONREDUNDANT_ALGEBRA" in definition.semantic_diagnostics


def test_link_enters_only_after_frozen_contract_and_wilson_gates(tmp_path):
    target = _closed_water_pair(tmp_path)
    definition = write_gic_definition_from_oracle_contract(target)
    gate = validate_link_onic_contract(target, definition=definition)
    assert gate.status == "PASS"
    assert gate.orientation == "SONIC"
    assert gate.target_rank == gate.evaluated_rank == 12
    assert gate.closed_contact_policy == "PSEUDOBOND_CONTACT_NATURAL_COORDINATES"

    model = coordinate_model_from_xyzin(target, kind="sonic")
    assert model.directions_angstrom.shape == (12, 18)


def test_link_gate_rejects_closing_contact_in_adjacency(tmp_path):
    target = _closed_water_pair(tmp_path)
    definition = write_gic_definition_from_oracle_contract(target)
    broken = replace(
        definition,
        pseudo_bonds=((1, 5),),
        pseudo_bond_kinds=("HYDROGEN_BOND",),
    )
    with pytest.raises(ValueError, match="closing contacts inserted"):
        validate_link_onic_contract(target, definition=broken)


def test_intramolecular_transfer_domain_does_not_require_fragment_pose(tmp_path):
    source = ROOT / "data" / "lcb26" / "geometries" / "PCS2" / "malonaldehyde.xyz"
    target = tmp_path / "malonaldehyde.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    contract = write_oracle_sonic_contract_from_xyzin(target)
    # Strong donor--H--acceptor contacts are promoted to a single native
    # transfer domain. They must not also enter the auxiliary contact graph.
    promoted = tuple(domain for domain in contract.multicenter_domains
                     if domain.provider == "ORACLE_TRANSFERABLE_HYDROGEN_CENTERS")
    assert promoted and all(domain.primitive_candidate_ids for domain in promoted)
    transfer_pairs = {
        tuple(sorted((domain.atoms[1], endpoint)))
        for domain in promoted for endpoint in (domain.atoms[0], domain.atoms[2])
    }
    assert not any(
        contact.kind == "HYDROGEN_BOND"
        and tuple(sorted((int(contact.endpoint_a.identifier), int(contact.endpoint_b.identifier)))) in transfer_pairs
        for contact in contract.auxiliary_contacts
        if contact.endpoint_a.kind == contact.endpoint_b.kind == "ATOM"
    )

    definition = write_gic_definition_from_oracle_contract(
        target,
        symmetrize=True,
    )
    assert definition.fragment_mode == "NONE"
    assert not any(
        record.startswith("CLOSED_CONTACT_POLICY ")
        for record in definition.semantic_diagnostics
    )
    gate = validate_link_onic_contract(target, definition=definition)
    assert gate.status == "PASS"
    assert gate.closed_contact_policy == "NONE"
