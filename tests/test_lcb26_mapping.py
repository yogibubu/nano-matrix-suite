import json
from pathlib import Path

import pytest

from matrix_chem import read_xyz
from matrix_oracle import L2MappingError, compare_assembly_to_l2


ROOT = Path(__file__).resolve().parents[1]


def _target_data():
    geometry = read_xyz(ROOT / "data/lcb26/examples/dihydroxyacetone-leave-one-out/reconstructed.xyz")
    record = json.loads(
        (ROOT / "data/lcb26/enriched/PL2/1,3-dihydroxyacetone-c-c.cm5_mayer.json")
        .read_text(encoding="utf-8")
    )
    return geometry, record


def test_l2_comparison_maps_heavy_atoms_before_hydrogens():
    geometry, record = _target_data()
    result = compare_assembly_to_l2(
        "OCC(=O)CO",
        geometry.atoms,
        geometry.coordinates_angstrom,
        record["atoms"],
        record["coordinates_angstrom"],
        record["mayer_bond_components"],
    )
    mapping = result["mapping"]
    assert result["mapping_complete"] is True
    assert result["mapping_is_one_to_one"] is True
    assert result["topology_isomorphic"] is True
    assert len(mapping.assembly_to_l2) == len(geometry.atoms)
    assert len(mapping.heavy_assembly_to_l2) == 6
    assert len(mapping.hydrogen_assembly_to_l2) == 6


def test_l2_comparison_rejects_a_missing_mayer_edge():
    geometry, record = _target_data()
    components = list(record["mayer_bond_components"][:-1])
    with pytest.raises(L2MappingError, match="isomorphic|topology|hydrogen"):
        compare_assembly_to_l2(
            "OCC(=O)CO",
            geometry.atoms,
            geometry.coordinates_angstrom,
            record["atoms"],
            record["coordinates_angstrom"],
            components,
        )
