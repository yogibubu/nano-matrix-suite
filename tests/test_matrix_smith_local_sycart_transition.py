"""Local Cartesian completion preserves molecular symmetry and exact rank."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from matrix_chem import (
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_molecular_symmetry,
    read_oracle_sonic_contract,
    write_validation_section,
)
from matrix_fragments import write_fragment_build_section
from matrix_oracle import (
    write_oracle_sonic_contract_from_xyzin,
    write_oracle_transition_state_geometry_contract_from_xyzin,
)
from matrix_smith import build_gic_b_matrix, write_gicforge_build_sections
from matrix_smith.definition import build_sycart_definition_from_xyzin
from matrix_smith.local_sycart_transition import build_local_sycart_transition_definition


def test_cs_topology_change_keeps_local_sycart_in_irreducible_blocks(tmp_path):
    source = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/smith/baker_ts/geometries/12_ethane_h2_abstraction.xyz"
    )
    target = tmp_path / "ts12.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    write_oracle_transition_state_geometry_contract_from_xyzin(target)
    previous = write_gicforge_build_sections(
        target, fragment_context="transition_state", symmetrize=True
    )
    contract = read_oracle_sonic_contract(target)
    changed = replace(
        contract,
        primary_topology=replace(
            contract.primary_topology,
            bonds=(*contract.primary_topology.bonds, (2, 4)),
        ),
    )
    geometry = np.asarray(read_enriched_xyz(target).coordinates_angstrom)
    symmetry = read_molecular_symmetry(target)
    definition, zone = build_local_sycart_transition_definition(
        previous,
        contract,
        changed,
        geometry,
        sycart_definition=build_sycart_definition_from_xyzin(target),
        symmetry_operations=symmetry.operations,
    )

    assert definition.point_group == "Cs"
    assert zone == (1, 3)
    assert sum(item.family == "SYCART" for item in definition.gics) == 6
    assert len(definition.gics) == definition.target_rank == 18
    rows = np.asarray(build_gic_b_matrix(definition).rows)
    assert np.linalg.matrix_rank(rows) == 18
    reflection = next(item for item in symmetry.operations if item.label != "E")
    permutation = np.asarray(reflection.permutation) - 1
    rotation = np.asarray(reflection.rotation)
    for gic, row in zip(definition.gics, rows, strict=True):
        if gic.family != "SYCART":
            continue
        transformed = np.zeros_like(row.reshape(-1, 3))
        transformed[permutation] = row.reshape(-1, 3) @ rotation.T
        sign = 1.0 if gic.irrep == "A'" else -1.0
        np.testing.assert_allclose(
            transformed.ravel(), sign * row, rtol=0.0, atol=5.0e-10
        )
