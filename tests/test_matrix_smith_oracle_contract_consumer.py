from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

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
from matrix_smith import select_frozen_oracle_candidates
from matrix_smith import primitive_generation
from matrix_smith.contracts import GICForgeContractError
from matrix_oracle import (
    chemical_perception_policy_manifest,
    perceive_local_perception_domains,
)


def _strict_fixture(tmp_path):
    source = tmp_path / "asymmetric-water-pair.xyz"
    source.write_text(
        "\n".join(
            (
                "6",
                "asymmetric water pair",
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
    target = tmp_path / "strict.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_validation_section(target)
    symmetry = read_molecular_symmetry(target)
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
    coords = np.asarray(read_enriched_xyz(target).coordinates_angstrom, dtype=float)
    delta = coords[1] - coords[3]
    unit = delta / np.linalg.norm(delta)
    row = np.zeros(18, dtype=float)
    row[3:6] = unit
    row[9:12] = -unit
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
        analytic_wilson_row=tuple(float(value) for value in row),
        provenance="ORACLE:hbond-provider@1",
    )
    contact = AuxiliaryContact(
        contact_id="C001",
        kind="HYDROGEN_BOND",
        endpoint_a=ContactEndpoint("ATOM", "2"),
        endpoint_b=ContactEndpoint("ATOM", "4"),
        rho_vdw=0.77,
        distance_angstrom=float(np.linalg.norm(delta)),
        directional_descriptors=(("D_H_A_ANGLE_DEGREES", 170.0),),
        confidence=0.9,
        persistence=0.8,
        provider="ORACLE_HBOND",
        provider_version="1",
        fragment_ids=("F001", "F002"),
        symmetry_orbit_id="OC001",
        delta_beta1_if_added=0,
        open_or_closing="OPEN",
        primitive_candidate_ids=(candidate.candidate_id,),
        provenance="ORACLE:hbond-provider@1",
    )
    contract = OracleSonicContract(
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
    return target, contract


def test_smith_strict_consumer_uses_only_supplied_rows(tmp_path, monkeypatch):
    target, _contract = _strict_fixture(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("SMITH attempted chemical reperception")

    assert not hasattr(primitive_generation, "_pseudo_bonds_for_fragments")
    assert not hasattr(primitive_generation, "_intramolecular_pseudo_bond_contacts")
    monkeypatch.setattr(
        "matrix_smith.runtime.gicforge_python._local_ligand_equivalence_classes",
        forbidden,
    )
    monkeypatch.setattr(
        "matrix_smith.runtime.gicforge_python._local_coordination_match",
        forbidden,
    )
    selection = select_frozen_oracle_candidates(
        target,
        target_rank=1,
        family_quotas={"HBOND_DISTANCE": 1},
    )
    assert selection.rank == 1
    assert selection.selected[0].identifier == "P_HB_001"
    assert selection.family_quotas == (("HBOND_DISTANCE", 1),)


def test_smith_strict_consumer_rejects_contradictory_wilson_row(tmp_path):
    target, contract = _strict_fixture(tmp_path)
    candidate = replace(
        contract.primitive_candidates[0],
        analytic_wilson_row=tuple(-value for value in contract.primitive_candidates[0].analytic_wilson_row),
    )
    broken = replace(contract, primitive_candidates=(candidate,))
    write_oracle_sonic_contract(target, broken)
    with pytest.raises(GICForgeContractError, match="Wilson row contradicts"):
        select_frozen_oracle_candidates(target, target_rank=1)


def test_smith_strict_consumer_rejects_unclaimed_primitive(tmp_path):
    target, contract = _strict_fixture(tmp_path)
    candidate = replace(contract.primitive_candidates[0], owner_id="UNKNOWN_OWNER")
    broken = replace(
        contract,
        primitive_candidates=(candidate,),
        auxiliary_contacts=(
            replace(contract.auxiliary_contacts[0], primitive_candidate_ids=()),
        ),
    )
    write_oracle_sonic_contract(target, broken)
    with pytest.raises(GICForgeContractError, match="unknown ORACLE owner"):
        select_frozen_oracle_candidates(target, target_rank=1)


def test_smith_strict_consumer_rejects_family_quota_mismatch(tmp_path):
    target, _contract = _strict_fixture(tmp_path)
    with pytest.raises(GICForgeContractError, match="quotas must sum"):
        select_frozen_oracle_candidates(
            target,
            target_rank=1,
            family_quotas={"HBOND_DISTANCE": 0},
        )


def test_smith_strict_consumer_rejects_incomplete_v2_chemistry(tmp_path):
    target, contract = _strict_fixture(tmp_path)
    incomplete = replace(contract, local_perception_domains=())
    write_oracle_sonic_contract(target, incomplete)
    with pytest.raises(GICForgeContractError, match="local atom-center semantics"):
        select_frozen_oracle_candidates(target, target_rank=1)
