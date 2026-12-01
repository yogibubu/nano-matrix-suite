from __future__ import annotations

from dataclasses import replace
import json

import pytest

from matrix_chem import (
    AuxiliaryContact,
    ContactEndpoint,
    FragmentMembership,
    ORACLE_SONIC_CONTRACT_OWNER,
    ORACLE_SONIC_CONTRACT_SCHEMA,
    ORACLE_SONIC_CONTRACT_SCHEMA_V1,
    MulticenterDomain,
    OracleSonicContract,
    OracleSonicContractError,
    PrimaryTopology,
    PrimitiveCandidate,
    StructuralSite,
    primary_topology_hash,
    read_oracle_sonic_contract,
    validate_oracle_sonic_contract,
    write_oracle_sonic_contract,
    migrate_oracle_sonic_contract_payload,
    oracle_sonic_contract_from_dict,
    oracle_sonic_contract_to_dict,
)
from matrix_smith.contracts import GICForgeContractError, load_frozen_oracle_sonic_contract


def _contract() -> OracleSonicContract:
    fragments = (
        FragmentMembership("F001", (1, 2, 3)),
        FragmentMembership("F002", (4, 5, 6)),
    )
    bonds = ((1, 2), (1, 3), (4, 5), (4, 6))
    topology = PrimaryTopology(
        natoms=6,
        atomic_numbers=(8, 1, 1, 8, 1, 1),
        bonds=bonds,
        rings=(),
        fragments=fragments,
        topology_hash=primary_topology_hash((8, 1, 1, 8, 1, 1), bonds, (), fragments),
        cycle_rank=0,
        symmetry_permutations=((1, 2, 3, 4, 5, 6),),
    )
    row = [0.0] * 18
    row[3], row[9] = -1.0, 1.0
    candidate = PrimitiveCandidate(
        candidate_id="P_HB_001",
        function="R",
        atoms=(2, 4),
        mode=0,
        ref_atoms=(),
        refs=(),
        family="HBOND_DISTANCE",
        units="ANGSTROM",
        owner_id="C001",
        domain_id="AUXILIARY_CONTACTS",
        analytic_wilson_row=tuple(row),
        provenance="ORACLE:hbond-provider@1",
    )
    contact = AuxiliaryContact(
        contact_id="C001",
        kind="HYDROGEN_BOND",
        endpoint_a=ContactEndpoint("ATOM", "2"),
        endpoint_b=ContactEndpoint("ATOM", "4"),
        rho_vdw=0.72,
        distance_angstrom=1.90,
        directional_descriptors=(("D_H_A_ANGLE_DEGREES", 175.0),),
        confidence=0.95,
        persistence=0.90,
        provider="ORACLE_HBOND",
        provider_version="1",
        fragment_ids=("F001", "F002"),
        symmetry_orbit_id="OC001",
        delta_beta1_if_added=0,
        open_or_closing="OPEN",
        primitive_candidate_ids=(candidate.candidate_id,),
        provenance="ORACLE:hbond-provider@1",
    )
    return OracleSonicContract(
        schema=ORACLE_SONIC_CONTRACT_SCHEMA,
        owner=ORACLE_SONIC_CONTRACT_OWNER,
        primary_topology=topology,
        multicenter_domains=(),
        structural_sites=(),
        auxiliary_contacts=(contact,),
        primitive_candidates=(candidate,),
        primary_cycle_rank=0,
        auxiliary_cycle_rank=0,
        provenance="ORACLE_SONIC_CONTRACT_BUILDER@1",
    )


def test_oracle_sonic_contract_round_trip(tmp_path):
    path = tmp_path / "water-dimer.xyzin"
    path.write_text("6\nwater dimer\nO 0 0 0\nH 1 0 0\nH 0 1 0\nO 3 0 0\nH 4 0 0\nH 3 1 0\n")
    original = _contract()
    write_oracle_sonic_contract(path, original)
    assert read_oracle_sonic_contract(path) == original
    assert load_frozen_oracle_sonic_contract(path) == original


def test_oracle_sonic_contract_preserves_whitespace_at_payload_chunk_boundary(
    tmp_path,
):
    original = _contract()
    marker = "BOUNDARY_MARKER"
    template = json.dumps(
        oracle_sonic_contract_to_dict(replace(original, provenance=marker)),
        sort_keys=True,
        separators=(",", ":"),
    )
    value_start = template.index(f'"provenance":"{marker}"') + len(
        '"provenance":"'
    )
    padding = (-value_start) % 4096
    expanded = replace(original, provenance="X" * padding + " preserved")
    path = tmp_path / "chunk-boundary.xyzin"
    path.write_text("1\nplaceholder\nH 0 0 0\n")

    write_oracle_sonic_contract(path, expanded)

    lines = path.read_text(encoding="utf-8").splitlines()
    payload_start = lines.index("[PAYLOAD]") + 1
    assert any(line.startswith(" ") for line in lines[payload_start:])
    assert read_oracle_sonic_contract(path) == expanded


def test_smith_does_not_repair_a_missing_oracle_sonic_contract(tmp_path):
    path = tmp_path / "missing.xyzin"
    path.write_text("1\nmissing contract\nH 0 0 0\n")
    with pytest.raises(GICForgeContractError, match="missing.*ORACLE_SONIC_CONTRACT"):
        load_frozen_oracle_sonic_contract(path)


def test_oracle_sonic_contract_rejects_contradictory_topology_hash():
    original = _contract()
    broken = replace(
        original,
        primary_topology=replace(original.primary_topology, topology_hash="not-the-hash"),
    )
    with pytest.raises(OracleSonicContractError, match="hash"):
        validate_oracle_sonic_contract(broken)


def test_oracle_sonic_contract_requires_typed_fragment_references():
    original = _contract()
    candidate = replace(
        original.primitive_candidates[0],
        function="FC_DIST",
        atoms=(1, 2, 3),
        ref_atoms=(4, 5, 6),
        refs=(),
    )
    broken = replace(original, primitive_candidates=(candidate,))

    with pytest.raises(OracleSonicContractError, match="typed fragment references"):
        validate_oracle_sonic_contract(broken)


def test_oracle_sonic_contract_rejects_primary_bond_as_auxiliary_contact():
    original = _contract()
    contact = replace(
        original.auxiliary_contacts[0],
        endpoint_a=ContactEndpoint("ATOM", "1"),
        endpoint_b=ContactEndpoint("ATOM", "2"),
    )
    with pytest.raises(OracleSonicContractError, match="duplicates"):
        validate_oracle_sonic_contract(replace(original, auxiliary_contacts=(contact,)))


def test_oracle_sonic_contract_rejects_missing_primitive_ownership():
    original = _contract()
    contact = replace(original.auxiliary_contacts[0], primitive_candidate_ids=("MISSING",))
    with pytest.raises(OracleSonicContractError, match="ownership"):
        validate_oracle_sonic_contract(replace(original, auxiliary_contacts=(contact,)))


def test_oracle_sonic_contract_requires_complete_contact_orbit():
    original = _contract()
    topology = replace(
        original.primary_topology,
        symmetry_permutations=(
            (1, 2, 3, 4, 5, 6),
            (1, 3, 2, 4, 6, 5),
        ),
    )
    with pytest.raises(OracleSonicContractError, match="orbit.*incomplete"):
        validate_oracle_sonic_contract(replace(original, primary_topology=topology))


def test_oracle_sonic_contract_structural_site_round_trip(tmp_path):
    original = _contract()
    site = StructuralSite(
        site_id="S001",
        kind="RING_CENTER",
        members=(1, 2, 3),
        fragment_ids=("F001",),
        center_angstrom=(0.0, 0.0, 0.0),
        frame=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        exposed=True,
        effective_radius_angstrom=1.7,
        provider="ORACLE_STRUCTURAL_SITES",
        provider_version="1",
        provenance="ORACLE:ring-center@1",
    )
    domain = MulticenterDomain(
        domain_id="D001",
        kind="TEST_DOMAIN",
        atoms=(1, 2, 3),
        provider="ORACLE_TEST",
        provider_version="1",
        primitive_candidate_ids=(),
        provenance="test",
    )
    expanded = replace(original, structural_sites=(site,), multicenter_domains=(domain,))
    path = tmp_path / "contract.xyzin"
    path.write_text("1\nplaceholder\nH 0 0 0\n")
    write_oracle_sonic_contract(path, expanded)
    assert read_oracle_sonic_contract(path) == expanded


def test_v1_to_v2_migration_never_reconstructs_missing_local_chemistry() -> None:
    legacy = replace(_contract(), schema=ORACLE_SONIC_CONTRACT_SCHEMA_V1)
    payload = oracle_sonic_contract_to_dict(legacy)
    migrated_payload = migrate_oracle_sonic_contract_payload(payload)
    migrated = oracle_sonic_contract_from_dict(migrated_payload)
    assert migrated.schema == ORACLE_SONIC_CONTRACT_SCHEMA
    assert migrated.local_perception_domains == ()
    assert migrated.robustness_audit is None
    assert "NO_LOCAL_RECONSTRUCTION" in migrated.provenance
