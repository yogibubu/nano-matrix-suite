from __future__ import annotations

from matrix_chem import ContactEndpoint, FragmentMembership, PrimaryTopology, primary_topology_hash
from matrix_oracle.auxiliary_contacts import AuxiliaryContactEvidence
from matrix_oracle.contact_graph import complete_and_classify_contact_orbits


def _topology(
    atomic_numbers,
    bonds,
    fragments,
    *,
    permutations=(),
):
    records = tuple(FragmentMembership(identifier, tuple(atoms)) for identifier, atoms in fragments)
    rank = len(bonds) - len(atomic_numbers) + len(records)
    return PrimaryTopology(
        natoms=len(atomic_numbers),
        atomic_numbers=tuple(atomic_numbers),
        bonds=tuple(bonds),
        rings=(),
        fragments=records,
        topology_hash=primary_topology_hash(atomic_numbers, bonds, (), records),
        cycle_rank=rank,
        symmetry_permutations=tuple(permutations),
    )


def _evidence(left, right, *, confidence=0.9):
    return AuxiliaryContactEvidence(
        kind="HYDROGEN_BOND",
        endpoint_a=ContactEndpoint("ATOM", str(left)),
        endpoint_b=ContactEndpoint("ATOM", str(right)),
        rho_vdw=0.7,
        distance_angstrom=1.9,
        directional_descriptors=(("D_H_A_ANGLE_DEGREES", 175.0),),
        confidence=confidence,
        persistence=0.9,
        provider="ORACLE_HYDROGEN_BOND_VDW_DIRECTIONAL",
        provider_version="1",
        applicability_range="test fixture",
        provenance="qualified-vdw-test",
    )


def test_water_dimer_single_contact_is_open_and_preserves_rank_zero():
    topology = _topology(
        (8, 1, 1, 8, 1, 1),
        ((1, 2), (1, 3), (4, 5), (4, 6)),
        (("F001", (1, 2, 3)), ("F002", (4, 5, 6))),
    )
    result = complete_and_classify_contact_orbits((_evidence(2, 4),), topology)
    assert result.primary_cycle_rank == result.auxiliary_cycle_rank == 0
    assert result.contacts[0].delta_beta1_if_added == 0
    assert result.contacts[0].open_or_closing == "OPEN"


def test_formamide_water_double_contact_has_delta_beta_one():
    topology = _topology(
        (7, 1, 1, 6, 1, 8, 8, 1, 1),
        ((1, 2), (1, 3), (1, 4), (4, 5), (4, 6), (7, 8), (7, 9)),
        (("F001", (1, 2, 3, 4, 5, 6)), ("F002", (7, 8, 9))),
    )
    result = complete_and_classify_contact_orbits(
        (_evidence(3, 7, confidence=0.95), _evidence(6, 9, confidence=0.90)),
        topology,
    )
    assert {(int(item.endpoint_a.identifier), int(item.endpoint_b.identifier)) for item in result.contacts} == {
        (3, 7),
        (6, 9),
    }
    assert result.auxiliary_cycle_rank - result.primary_cycle_rank == 1
    assert [item.open_or_closing for item in result.contacts].count("CLOSING") == 1


def test_symmetry_related_closing_contacts_are_kept_as_complete_orbit():
    topology = _topology(
        (8, 1, 8, 1),
        ((1, 2), (3, 4)),
        (("F001", (1, 2)), ("F002", (3, 4))),
        permutations=((1, 2, 3, 4), (2, 1, 4, 3)),
    )
    result = complete_and_classify_contact_orbits((_evidence(1, 3),), topology)
    assert len(result.contacts) == 2
    assert {item.symmetry_orbit_id for item in result.contacts} == {"OC0001"}
    assert {item.open_or_closing for item in result.contacts} == {"CLOSING"}
    assert result.auxiliary_cycle_rank - result.primary_cycle_rank == 1
    assert any("SYMMETRY_ORBIT_COMPLETION" in item.provenance for item in result.contacts)
