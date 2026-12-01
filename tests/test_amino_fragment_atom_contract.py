from __future__ import annotations

import json
from pathlib import Path

from matrix_chem import read_xyzin_geometry


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"


def _geometry_atoms(family: str, raw: str) -> tuple[str, ...]:
    return tuple(read_xyzin_geometry(LCB26 / family / raw).atoms)


def test_all_canonical_amino_acid_records_have_shared_i_ii_atom_contract():
    manifest = json.loads((LCB26 / "amino_acids/manifest.json").read_text())
    assert len(manifest["records"]) == 20
    for record in manifest["records"]:
        conformers = record["conformers"]
        present = [
            _geometry_atoms("amino_acids", conformers[label][field])
            for label in ("I", "II")
            for field in ("geometry_l1", "geometry_pl1")
            if conformers.get(label, {}).get(field)
        ]
        if present:
            assert all(atoms == present[0] for atoms in present), record["name"]


def test_all_aminoacidic_residue_records_have_shared_c5_c7_contract_when_present():
    manifest = json.loads((LCB26 / "aminoacidic_residues/manifest.json").read_text())
    assert len(manifest["records"]) == 20
    for record in manifest["records"]:
        present = [
            _geometry_atoms("aminoacidic_residues", record["conformers"][label][field])
            for label in ("C5", "C7")
            for field in ("geometry_l1", "geometry_pl1")
            if record["conformers"].get(label, {}).get(field)
        ]
        if present:
            assert all(atoms == present[0] for atoms in present), record["name"]


def test_catalogued_l2_pairs_share_atom_contract():
    catalog = json.loads((LCB26 / "amino_acids.json").read_text())
    index = {
        item["identifier"]: item
        for item in json.loads((LCB26 / "enriched/index.json").read_text())["records"]
    }
    for left, right in (
        ("LCB26:PCS2:glycine_IIn", "LCB26:PCS2:glycine_Ip"),
        ("LCB26:PCS2:alanine_I", "LCB26:PCS2:alanine_II"),
        tuple(catalog["peptide_linkage_sources"]),
    ):
        assert tuple(read_xyzin_geometry(LCB26 / index[left]["geometry_path"]).atoms) == tuple(
            read_xyzin_geometry(LCB26 / index[right]["geometry_path"]).atoms
        )
