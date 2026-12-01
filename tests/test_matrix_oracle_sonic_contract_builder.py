from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    Primitive,
    preprocess_to_enriched_xyz,
    read_oracle_sonic_contract,
    write_validation_section,
)
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_oracle.sonic_contract_builder import _primary_chemical_role_refs
from matrix_chem.oracle_sonic_contract import primitive_candidate_wilson_row
from matrix_fragments import write_fragment_build_section
from matrix_smith import (
    build_gic_definition_from_oracle_contract,
    gic_definition_section_lines,
    write_gic_definition_from_oracle_contract,
)
from matrix_smith.contracts import GICForgeContractError


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "numbers",
    ((8, 8), (8, 16), (8, 34), (16, 16), (16, 34), (34, 34)),
)
def test_primary_chalcogen_linkages_have_one_sonic_semantic_role(numbers):
    assert _primary_chemical_role_refs(Primitive("bond", (0, 1)), numbers) == (
        "CHEMICAL_ROLE=CHALCOGEN_LINKAGE",
    )


@pytest.mark.parametrize(
    ("numbers", "role"),
    (
        ((26, 1), "CHEMICAL_ROLE=STRUCTURAL_CENTER_LIGAND"),
        ((13, 17), "CHEMICAL_ROLE=STRUCTURAL_CENTER_LIGAND"),
        ((7, 5), "CHEMICAL_ROLE=DATIVE_DONOR_ACCEPTOR"),
        ((7, 13), "CHEMICAL_ROLE=DATIVE_DONOR_ACCEPTOR"),
    ),
)
def test_primary_structural_ligand_and_dative_bonds_keep_periodic_roles(numbers, role):
    assert _primary_chemical_role_refs(Primitive("bond", (0, 1)), numbers) == (role,)


@pytest.mark.parametrize(
    ("source", "expected_rank", "expected_contacts", "expected_auxiliary_rank"),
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
            12,
            1,
            0,
        ),
        (
            ROOT / "tests" / "fixtures" / "golden_corpus" / "formic_acid_water.xyz",
            18,
            2,
            1,
        ),
    ),
)
def test_oracle_frontend_freezes_a_complete_smith_consumable_contract(
    tmp_path,
    source,
    expected_rank,
    expected_contacts,
    expected_auxiliary_rank,
):
    target = tmp_path / f"{source.stem}.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)

    written = write_oracle_sonic_contract_from_xyzin(target)
    restored = read_oracle_sonic_contract(target)
    definition = build_gic_definition_from_oracle_contract(target)

    assert restored == written
    assert restored.local_perception_domains
    assert len(restored.chemical_policy_sha256) == 64
    assert len(restored.auxiliary_contacts) == expected_contacts
    assert restored.auxiliary_cycle_rank == expected_auxiliary_rank
    assert definition.rank == definition.target_rank == expected_rank
    assert gic_definition_section_lines(definition)
    assert all(
        len(candidate.refs) >= 2
        for candidate in restored.primitive_candidates
        if candidate.function in {"FC_DIST", "FTRANS", "FROT"}
    )
    assert all(
        len(candidate.refs) >= 1
        for candidate in restored.primitive_candidates
        if candidate.function in {"FCA_DIST", "CENTER_ATOM_DIST"}
    )
    assert any(
        item.startswith("LOCAL_PERCEPTION ")
        for item in definition.semantic_diagnostics
    )
    for candidate in restored.primitive_candidates:
        row = primitive_candidate_wilson_row(candidate, restored.primary_topology.natoms)
        assert len(row) == 3 * restored.primary_topology.natoms
        assert np.all(np.isfinite(row))
        assert np.linalg.norm(row) > 1.0e-12


def test_read_only_contract_consumer_requires_the_frozen_fragment_handoff(tmp_path):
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
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)

    with pytest.raises(GICForgeContractError, match="#FRAGMENTS must be built"):
        build_gic_definition_from_oracle_contract(target)


def test_writing_contract_consumer_materializes_the_standard_fragment_handoff(tmp_path):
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
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)

    definition = write_gic_definition_from_oracle_contract(target)

    assert definition.rank == definition.target_rank == 12
