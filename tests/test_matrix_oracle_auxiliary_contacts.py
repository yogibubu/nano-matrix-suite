from __future__ import annotations

import numpy as np
import pytest

from matrix_oracle.auxiliary_contacts import (
    AuxiliaryContactProviderSettings,
    perceive_auxiliary_contact_evidence,
)


def test_hydrogen_bond_provider_uses_vdw_ratio_and_directionality():
    numbers = (8, 1, 8)
    linear = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.8, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(numbers, linear, ((0, 1),))
    contact = next(item for item in contacts if item.kind == "HYDROGEN_BOND")
    assert contact.endpoint_a.identifier == "2"
    assert contact.endpoint_b.identifier == "3"
    assert 0.0 < contact.rho_vdw < 1.0
    assert dict(contact.directional_descriptors)["D_H_A_ANGLE_DEGREES"] == pytest.approx(180.0)
    assert "VDW" in contact.provenance or "UFF" in contact.provenance

    bent = linear.copy()
    bent[2] = (1.0, 1.8, 0.0)
    assert not any(
        item.kind == "HYDROGEN_BOND"
        for item in perceive_auxiliary_contact_evidence(numbers, bent, ((0, 1),))
    )


@pytest.mark.parametrize(
    ("kind", "center_z"),
    (
        ("TETREL_BOND", 14),
        ("PNICTOGEN_BOND", 15),
        ("CHALCOGEN_BOND", 16),
        ("HALOGEN_BOND", 17),
    ),
)
def test_directional_contact_families_have_positive_and_angular_negative(kind, center_z):
    numbers = (6, center_z, 8)
    aligned = np.array(((0.0, 0.0, 0.0), (1.7, 0.0, 0.0), (3.0, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(numbers, aligned, ((0, 1),))
    assert any(item.kind == kind for item in contacts)

    orthogonal = aligned.copy()
    orthogonal[2] = (1.7, 1.3, 0.0)
    contacts = perceive_auxiliary_contact_evidence(numbers, orthogonal, ((0, 1),))
    assert not any(item.kind == kind for item in contacts)


def test_dative_provider_requires_typed_exposed_donor_and_direction():
    numbers = (30, 8, 1)
    coordinates = np.array(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(numbers, coordinates, ((1, 2),))
    contact = next(item for item in contacts if item.kind == "DATIVE_CONTACT")
    assert {contact.endpoint_a.identifier, contact.endpoint_b.identifier} == {"1", "2"}
    assert dict(contact.directional_descriptors)["LIGAND_EXPOSURE"] > 0.0

    wrong_direction = coordinates.copy()
    wrong_direction[2] = (1.0, 0.0, 0.0)
    assert not any(
        item.kind == "DATIVE_CONTACT"
        for item in perceive_auxiliary_contact_evidence(numbers, wrong_direction, ((1, 2),))
    )


def test_auxiliary_classification_depends_on_qualified_vdw_not_covalent_radii(monkeypatch):
    numbers = (8, 1, 8)
    coordinates = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.8, 0.0, 0.0)))
    bonds = ((0, 1),)

    monkeypatch.setattr(
        "matrix_oracle.auxiliary_contacts.qualified_vdw_radius",
        lambda _atomic_number: (2.0, "TEST_QUALIFIED_VDW"),
    )
    assert perceive_auxiliary_contact_evidence(numbers, coordinates, bonds)

    monkeypatch.setattr(
        "matrix_oracle.auxiliary_contacts.qualified_vdw_radius",
        lambda _atomic_number: (0.4, "TEST_QUALIFIED_VDW"),
    )
    assert not perceive_auxiliary_contact_evidence(numbers, coordinates, bonds)


def test_primary_topology_pair_is_never_reemitted_as_auxiliary_contact():
    numbers = (8, 1, 8)
    coordinates = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.8, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(
        numbers,
        coordinates,
        ((0, 1), (1, 2)),
        settings=AuxiliaryContactProviderSettings(minimum_confidence=0.0),
    )
    assert not any(
        {item.endpoint_a.identifier, item.endpoint_b.identifier} == {"2", "3"}
        for item in contacts
    )


@pytest.mark.parametrize("acceptor", (5, 13, 30))
def test_lone_pair_donation_covers_electron_deficient_and_metal_centers(acceptor):
    numbers = (acceptor, 7, 1)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.55, 0.0, 0.0), (2.55, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(numbers, coordinates, ((1, 2),))
    contact = next(item for item in contacts if item.kind == "DATIVE_CONTACT")
    assert (contact.endpoint_a.identifier, contact.endpoint_b.identifier) == ("1", "2")


@pytest.mark.parametrize(
    ("center", "ligand"),
    ((5, 1), (13, 9), (26, 17), (29, 35), (30, 53)),
)
def test_hydrogen_and_halogen_structural_ligand_contacts(center, ligand):
    numbers = (center, ligand)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.50, 0.0, 0.0)))
    contacts = perceive_auxiliary_contact_evidence(numbers, coordinates, ())
    contact = next(
        item for item in contacts if item.kind == "STRUCTURAL_LIGAND_CONTACT"
    )
    assert (contact.endpoint_a.identifier, contact.endpoint_b.identifier) == ("1", "2")
