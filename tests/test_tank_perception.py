from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from matrix_chem import read_xyz
from matrix_oracle import (
    load_amino_acid_fragment_libraries,
    TANK_GEOMETRY_SCHEMA,
    TANK_PERCEPTION_SCHEMA,
    prepare_initial_structure,
    propose_lcb26_geometry,
    propose_lcb26_perception,
)


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"


def _glycine_geometry(tmp_path: Path):
    output = tmp_path / "glycine.xyz"
    prepare_initial_structure("NCC(=O)O", output, lcb26_root=LCB26)
    return read_xyz(output)


def test_tank_perception_proposes_charge_conserving_cm5_and_mayer(tmp_path: Path):
    proposal = propose_lcb26_perception(_glycine_geometry(tmp_path), lcb26_root=LCB26)

    assert proposal["schema"] == TANK_PERCEPTION_SCHEMA
    assert len(proposal["cm5_charges_e"]) == len(proposal["atoms"])
    assert np.isfinite(proposal["cm5_charges_e"]).all()
    assert abs(sum(proposal["cm5_charges_e"])) < 1.0e-10
    assert proposal["bond_proposals"]
    assert all("formal_order" in item for item in proposal["bond_proposals"])
    assert any(item["mayer_order"] is not None for item in proposal["bond_proposals"])
    assert proposal["provenance"]["promotion_rule"] == "QM_REQUIRED_FOR_ELECTRONIC_RESULT"


def test_tank_geometry_prioritizes_l2_and_does_not_import_l1_electronics(tmp_path: Path):
    output = tmp_path / "tank.xyz"
    proposal = propose_lcb26_geometry(
        "NCC(=O)O",
        output,
        lcb26_root=LCB26,
        fragment_limit=3,
    )

    assert proposal["schema"] == TANK_GEOMETRY_SCHEMA
    assert proposal["status"] == "PASS"
    assert proposal["realized_geometry"]["level"] == "L2"
    assert output.is_file()
    assert proposal["l1_fallback"]["considered"] is False
    assert all(item["electronic_properties_available"] for item in proposal["l2_candidates"])
    assert all(not item["electronic_properties_available"] for item in proposal["l1_candidates"])


def test_tank_geometry_uses_l1_only_after_l2_assembly_failure(tmp_path: Path, monkeypatch):
    import matrix_oracle.tank as tank

    match = SimpleNamespace(atom_count=3, target_atoms=(0, 1, 2))
    row = {"identifier": "LCB26:L1:test", "file": "records/test.xyz", "atom_count": 3}
    monkeypatch.setattr(tank, "_rank_l2_rows", lambda _root, _target, _rows: [])
    monkeypatch.setattr(
        tank,
        "_rank_l1_rows",
        lambda _root, _target, _rows: [{"row": row, "match": match, "score": 30.0}],
    )
    assembly = SimpleNamespace(
        atoms=("C", "C", "C"),
        coordinates_angstrom=np.zeros((3, 3)),
        covered_heavy_atoms=3,
        target_heavy_atoms=3,
        max_overlap_rmsd_angstrom=0.0,
        quality_warnings=(),
        steps=(),
    )
    monkeypatch.setattr(tank, "assemble_overlapping_fragments", lambda *args, **kwargs: assembly)

    proposal = propose_lcb26_geometry("CCC", tmp_path / "tank.xyz", lcb26_root=LCB26)

    assert proposal["realized_geometry"]["level"] == "L1"
    assert proposal["l1_fallback"]["considered"] is True
    assert proposal["l1_candidates"][0]["electronic_properties_available"] is False


def test_pl1_campaign_covers_all_amino_acids_and_capped_analogues(tmp_path: Path):
    from tools.build.plan_lcb26_pl1_campaign import prepare_campaign

    payload = prepare_campaign(LCB26, tmp_path / "campaign")

    assert payload["scope"] == {
        "amino_acids": 40,
        "capped_dipeptide_analogues": 20,
        "total_models": 60,
        "amino_acid_conformations": ["I", "II"],
        "capped_dipeptide_analogue_conformations": ["C5"],
        "optional_capped_dipeptide_analogue_conformations": ["C7"],
        "backbone": "C5_ALL_TRANS",
    }
    assert payload["status"] == "SEEDS_READY_QM_OPTIMIZATION_REQUIRED"
    assert len(payload["records"]) == 60
    assert all(item["seed_geometry_level"] == "INITIAL_STRUCTURE" for item in payload["records"])
    amino = [item for item in payload["records"] if item["family"] == "amino_acid"]
    assert {item["conformation_variant"] for item in amino} == {"I", "II"}
    assert all(item["backbone_conformation"] == "I/II" for item in amino)
    capped = [item for item in payload["records"] if item["family"] == "capped_dipeptide_analogue"]
    assert len(capped) == 20
    assert {item["conformation_variant"] for item in capped} == {"C5"}
    assert all(item["backbone_conformation"] == "C5" for item in capped)
    assert all(item["n_terminus"] == "formyl" for item in capped)
    assert all(item["terminal_model"] == "HCO-NH-C(alpha)(R)-CO-NH2" for item in capped)
    assert all("ac-" not in item["seed_geometry"] for item in capped)
    assert payload["geometry_contract"]["optimization"]["backend"] == "gdv"
    assert payload["population_contract"]["calculation"]["observables"] == ["CM5", "Mayer"]


def test_dedicated_amino_acid_fragment_libraries_have_strict_qm_records():
    libraries = load_amino_acid_fragment_libraries(LCB26)
    assert set(libraries["libraries"]) == {"amino_acids", "aminoacidic_residues"}
    amino = libraries["libraries"]["amino_acids"]
    residues = libraries["libraries"]["aminoacidic_residues"]
    assert len(amino["records"]) == len(residues["records"]) == 20
    ala = next(row for row in amino["records"] if row["three_letter"] == "ALA")
    assert ala["status"] == "COMPLETE"
    assert "geometry_l1" in ala["conformers"]["I"]
    assert "cm5_charges_e" in ala["conformers"]["I"]
    assert "geometry_pl1" in ala["conformers"]["II"]
    assert "mayer_bond_orders" in ala["conformers"]["II"]
    residue_statuses = {row["status"] for row in residues["records"]}
    assert residue_statuses <= {"PENDING_QM", "PARTIAL_QM", "COMPLETE"}
    assert sum(row["status"] == "COMPLETE" for row in residues["records"]) == 3
    assert sum(row["status"] == "PARTIAL_QM" for row in residues["records"]) == 0
    assert sum(row["status"] == "PENDING_QM" for row in residues["records"]) == 17
