import json
from pathlib import Path

import numpy as np
import pytest

from matrix_architect.seed_compiler import compile_zaff_seed_model
from matrix_chem import build_topology_objects, read_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import InitialStructureError, refine_structure
from matrix_switch import parse_smiles
from matrix_zaff.seed_runtime import evaluate_zaff_seed_model


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"
GOLD = json.loads(
    (ROOT / "tests" / "gold" / "initial_structure_protocol_v1.json").read_text()
)


@pytest.mark.parametrize("case", GOLD["cases"], ids=lambda case: case["name"])
def test_initial_structure_protocol_gold(case: dict, tmp_path: Path) -> None:
    output = tmp_path / f"{case['name']}.xyz"
    if "expected_rejection" in case:
        with pytest.raises(InitialStructureError, match=case["expected_rejection"]):
            refine_structure(
                case["smiles"], output, lcb26_root=LCB26, source_kind="smiles"
            )
        return

    result = refine_structure(
        case["smiles"], output, lcb26_root=LCB26, source_kind="smiles"
    )
    geometry = read_xyz(output)
    audit = json.loads(Path(result.initial_structure["report"]).read_text())
    donor_audit = audit["donor_audit"]
    assert donor_audit["protocol_revision"] == GOLD["protocol_revision"]
    assert donor_audit["constitutional_topology_gate"]["status"] == "PASS"
    reliability = donor_audit["transfer_reliability"]
    assert reliability["transfer_count"] == sum(reliability["counts"].values())
    assert reliability["status"] in {
        "ACCEPTED",
        "PROVISIONAL_REQUIRES_REVIEW",
        "EXTRAPOLATIVE_REQUIRES_QM_VALIDATION",
    }
    assert all(
        item["reliability"]["acceptance_state"]
        in {"ACCEPTED", "REQUIRES_REVIEW", "REQUIRES_QM_VALIDATION"}
        for item in donor_audit["atom_type_trace"] + donor_audit["donor_trace"]
    )
    systems = donor_audit["ring_transfer"].get("systems", [])
    assert [item["donor"] for item in systems if item["donor"]] == case["ring_donors"]
    assert all(item["electronic_state_mismatch"] == 0 for item in systems)
    if "ring_class" in case:
        assert all(item["ring_unsaturation_class"] == case["ring_class"] for item in systems)
    if "expected_fallback" in case:
        assert donor_audit["ring_transfer"]["status"] == "PASS_WITH_EXPLICIT_FALLBACK"
        assert donor_audit["ring_fallback_reconstruction"]["status"] == "PASS_WITH_EXPLICIT_FALLBACK"
        assert donor_audit["ring_fallback_reconstruction"]["microclosure_limits_apply"] is False
        assert all(item["fallback_used"] for item in systems)
        assert all(item["fallback_tier"] == case["expected_fallback"] for item in systems)
        assert all(item["local_primitive_supported_count"] > 0 for item in systems)
        assert all(
            not item.get("topological_candidate_rejected", {}).get(
                "used_for_coordinates", True
            )
            for item in systems
            if item.get("topological_candidate_rejected")
        )
    else:
        assert donor_audit["ring_microclosure"]["status"] == "PASS"
        assert donor_audit["ring_microclosure"]["maximum_bond_change_angstrom"] <= 0.002
        assert donor_audit["ring_microclosure"]["maximum_angle_change_degrees"] <= 0.2
        assert donor_audit["ring_microclosure"]["maximum_dihedral_change_degrees"] <= 0.2

    source = parse_smiles(case["smiles"])
    expected = {tuple(sorted((bond.left, bond.right))) for bond in source.bonds}
    numbers = tuple(int(atomic_number(atom)) for atom in geometry.atoms)
    _continuous, graph, _rings, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom, numbers
    )
    heavy_count = len(source.atoms)
    realized = {
        tuple(sorted((left, right)))
        for left, right in graph.bonds
        if left < heavy_count and right < heavy_count
    }
    assert realized == expected
    assert all(
        item["ring_type"] == "exocyclic"
        for item in result.quality["soft_torsions"]
    )
    model = compile_zaff_seed_model(
        geometry.atoms, geometry.coordinates_angstrom
    )
    evaluation = evaluate_zaff_seed_model(
        model,
        geometry.coordinates_angstrom,
        zoom_level="FAST_RIGID_TORSIONAL",
    )
    assert np.isfinite(evaluation.energy_hartree)
