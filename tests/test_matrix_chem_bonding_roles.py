from __future__ import annotations

from itertools import combinations_with_replacement

import pytest

from matrix_chem import (
    admits_dative_pair,
    is_bridging_ligand,
    is_chalcogen_linkage,
    is_electron_deficient_center,
    is_structural_center,
)


@pytest.mark.parametrize(
    ("left", "right"),
    tuple(combinations_with_replacement((8, 16, 34), 2)),
)
def test_all_oxygen_sulfur_selenium_linkages_share_one_periodic_rule(left, right):
    assert is_chalcogen_linkage(left, right)
    assert is_chalcogen_linkage(right, left)


def test_chalcogen_linkage_rule_extends_by_group_and_rejects_other_groups():
    assert is_chalcogen_linkage(34, 52)
    assert not is_chalcogen_linkage(8, 7)
    assert not is_chalcogen_linkage(16, 17)


@pytest.mark.parametrize("atomic_number", (1, 9, 17, 35, 53, 85, 117))
def test_bridge_ligands_are_hydrogen_and_the_periodic_halogen_family(atomic_number):
    assert is_bridging_ligand(atomic_number)


@pytest.mark.parametrize("atomic_number", (5, 13, 31, 49, 81, 113))
def test_electron_deficient_centers_are_the_complete_group13_family(atomic_number):
    assert is_electron_deficient_center(atomic_number)
    assert is_structural_center(atomic_number)


@pytest.mark.parametrize("acceptor", (5, 13, 31, 30))
def test_nitrogen_lone_pair_donation_uses_donor_acceptor_roles(acceptor):
    assert admits_dative_pair(7, acceptor)
    assert not admits_dative_pair(acceptor, 7)
