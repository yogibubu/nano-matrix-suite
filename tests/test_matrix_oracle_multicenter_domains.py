from __future__ import annotations

import numpy as np
import pytest

from matrix_oracle.multicenter_domains import perceive_multicenter_domains
from matrix_oracle.auxiliary_contacts import perceive_auxiliary_contact_evidence
from matrix_oracle.sonic_contract_builder import _exclude_promoted_transfer_contacts


def test_near_linear_nops_shared_proton_is_primary_domain_with_analytic_rows():
    numbers = (8, 1, 8)
    coordinates = np.asarray(((-1.20, 0.0, 0.0), (0.0, 0.0, 0.0), (1.20, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 1
    assert domains[0].provider == "ORACLE_SHARED_PROTON_LONE_PAIR_CENTERS"
    assert domains[0].atoms == (1, 2, 3)
    assert [item.family for item in candidates] == [
        "MULTICENTER_DISTANCE",
        "MULTICENTER_DISTANCE",
        "MULTICENTER_BEND",
    ]
    assert all(len(item.analytic_wilson_row) == 9 for item in candidates)


def test_acidic_hydrogen_near_acceptor_is_automatic_transferable_domain():
    numbers = (8, 1, 8)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.98, 0.0, 0.0), (2.50, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ((0, 1),))
    assert len(domains) == 1
    assert domains[0].provider == "ORACLE_TRANSFERABLE_HYDROGEN_CENTERS"
    assert domains[0].atoms == (1, 2, 3)
    assert dict(domains[0].descriptors)["recognition"].startswith("transferable acidic")
    assert [item.family for item in candidates] == [
        "MULTICENTER_DISTANCE",
        "MULTICENTER_DISTANCE",
        "MULTICENTER_BEND",
    ]
    contacts = perceive_auxiliary_contact_evidence(numbers, coordinates, ((0, 1),))
    assert any(item.kind == "HYDROGEN_BOND" for item in contacts)
    filtered = _exclude_promoted_transfer_contacts(contacts, domains)
    assert not any(item.kind == "HYDROGEN_BOND" for item in filtered)


def test_diborane_has_two_primary_domains_four_distances_and_plane_coupling():
    numbers = (5, 5, 1, 1, 1, 1, 1, 1)
    coordinates = np.asarray(
        (
            (-0.89, 0.00, 0.00),
            (0.89, 0.00, 0.00),
            (0.00, 0.98, 0.00),
            (0.00, -0.98, 0.00),
            (-1.44, 0.00, 1.05),
            (-1.44, 0.00, -1.05),
            (1.44, 0.00, 1.05),
            (1.44, 0.00, -1.05),
        )
    )
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 2
    assert {domain.atoms for domain in domains} == {(1, 3, 2), (1, 4, 2)}
    assert sum(item.family == "MULTICENTER_DISTANCE" for item in candidates) == 4
    coupling = [
        item for item in candidates if item.family == "MULTICENTER_BRIDGE_PLANE_COUPLING"
    ]
    assert len(coupling) == 1
    assert np.linalg.norm(coupling[0].analytic_wilson_row) > 1.0e-10


@pytest.mark.parametrize(
    "numbers",
    (
        (5, 1, 5),
        (13, 1, 13),
        (31, 1, 31),
        (49, 1, 49),
        (13, 1, 5),
        (49, 1, 31),
    ),
)
def test_homo_and_heteronuclear_electron_deficient_hydride_bridges(numbers):
    coordinates = np.asarray(((-1.30, 0.0, 0.0), (0.0, 0.0, 0.0), (1.30, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 1
    assert domains[0].provider == "ORACLE_STRUCTURAL_CENTER_LIGAND_BRIDGE"
    assert len(candidates) == 3
    descriptors = dict(domains[0].descriptors)
    assert "d(X,L)/(Rcov(X)+Rcov(L))" in descriptors["normalization"]


def test_periodic_role_extends_automatically_to_heavier_group13_centers():
    numbers = (81, 1, 81)
    coordinates = np.asarray(((-1.50, 0.0, 0.0), (0.0, 0.0, 0.0), (1.50, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 1
    assert len(candidates) == 3


@pytest.mark.parametrize(
    "numbers",
    (
        (5, 1, 13),
        (26, 1, 26),
        (5, 17, 13),
        (26, 35, 13),
        (29, 53, 29),
    ),
)
def test_hydrogen_and_halogen_bridges_cover_structural_centers(numbers):
    coordinates = np.asarray(((-1.60, 0.0, 0.0), (0.0, 0.0, 0.0), (1.60, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 1
    assert domains[0].kind == "MULTICENTER_BRIDGE(X,L,X')"
    assert domains[0].provider == "ORACLE_STRUCTURAL_CENTER_LIGAND_BRIDGE"
    assert len(candidates) == 3
    assert dict(domains[0].descriptors)["bridge_element"] == str(numbers[1])


def test_multicenter_distance_wilson_row_matches_finite_difference():
    numbers = (5, 1, 13)
    coordinates = np.asarray(((-1.25, 0.0, 0.0), (0.0, 0.1, 0.0), (1.35, 0.0, 0.0)))
    _domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    candidate = next(item for item in candidates if item.family == "MULTICENTER_DISTANCE")
    left, right = (atom - 1 for atom in candidate.atoms)
    step = 1.0e-6
    numerical = np.zeros_like(coordinates)
    for atom in range(len(numbers)):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            value_plus = np.linalg.norm(plus[left] - plus[right])
            value_minus = np.linalg.norm(minus[left] - minus[right])
            numerical[atom, axis] = (value_plus - value_minus) / (2.0 * step)
    assert np.allclose(candidate.analytic_wilson_row, numerical.reshape(-1), atol=2.0e-9)


def test_group13_bridge_perception_is_relabeling_covariant():
    numbers = (5, 1, 13)
    coordinates = np.asarray(((-1.25, 0.0, 0.0), (0.0, 0.1, 0.0), (1.35, 0.0, 0.0)))
    domains, candidates = perceive_multicenter_domains(numbers, coordinates, ())
    permutation = (2, 1, 0)
    relabeled_domains, relabeled_candidates = perceive_multicenter_domains(
        tuple(numbers[index] for index in permutation),
        coordinates[np.asarray(permutation)],
        (),
    )
    assert [domain.provider for domain in relabeled_domains] == [domain.provider for domain in domains]
    assert [item.family for item in relabeled_candidates] == [item.family for item in candidates]


def test_group13_bridge_does_not_require_equal_raw_xh_distances():
    numbers = (5, 1, 13)
    coordinates = np.asarray(((-1.00, 0.0, 0.0), (0.0, 0.0, 0.0), (1.50, 0.0, 0.0)))
    domains, _candidates = perceive_multicenter_domains(numbers, coordinates, ())
    assert len(domains) == 1
