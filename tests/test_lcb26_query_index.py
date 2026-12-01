from __future__ import annotations

import json
from pathlib import Path

from matrix_link import (
    LCB26_GEOMETRY_ONLY_DATASETS,
    build_lcb26_index,
    lcb26_geometry_paths,
    query_lcb26,
)


def _record() -> dict:
    return {
        "identifier": "LCB26:PCS2:glycine-I",
        "source_library": "LCB26",
        "source_dataset": "PCS2",
        "geometry_source": "LCB26",
        "source_geometry": "geometries/PCS2/glycine-I.xyz",
        "geometry_comment": "Glycine I | PCS2",
        "atoms": ["N", "C", "C", "O", "O", "H", "H", "H", "H", "H"],
        "mayer_bond_components": [
            {"atoms": [1, 2], "total": 0.95},
            {"atoms": [2, 3], "total": 0.95},
            {"atoms": [3, 4], "total": 1.92},
            {"atoms": [3, 5], "total": 0.95},
        ],
        "synthon_descriptors": [
            {"canonical_signature": [7, False, 3, 1]},
            {"canonical_signature": [6, False, 3, 1]},
            {"canonical_signature": [6, False, 3, 1]},
            {"canonical_signature": [8, False, 4, 1]},
            {"canonical_signature": [8, False, 2, 1]},
        ],
        "oracle_audit": {"ring_count": 0},
        "molecular_charge": 0,
        "multiplicity": 1,
    }


def test_lcb26_index_selects_by_name_smiles_and_metadata(tmp_path: Path) -> None:
    enriched = tmp_path / "enriched" / "PCS2"
    enriched.mkdir(parents=True)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "matrix.lcb26.unified_library_manifest.v2",
                "entries": [],
                "datasets": {"STALE": 9},
                "record_count": 9,
            }
        ),
        encoding="utf-8",
    )
    (enriched / "glycine-I.cm5_mayer.json").write_text(
        json.dumps(_record()), encoding="utf-8"
    )
    (tmp_path / "geometries" / "PCS2").mkdir(parents=True)
    build_lcb26_index(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    by_name = query_lcb26(tmp_path, name="Glycine I")
    assert len(by_name) == 1
    assert by_name[0]["formula"] == "C2H5NO2"
    assert by_name[0]["ring_count"] == 0
    assert query_lcb26(tmp_path, smiles="NCC(=O)O")[0]["identifier"].endswith("glycine-I")
    assert query_lcb26(tmp_path, elements=["N", "O"], dataset="PCS2")
    assert query_lcb26(tmp_path, element_counts={"C": 2, "O": 2})
    assert query_lcb26(tmp_path, limit=0) == ()
    assert manifest["datasets"] == {"PCS2": 1}
    assert manifest["record_count"] == 1


def test_lcb26_geometry_resolver_exposes_l1_archive_without_indexing_it(tmp_path: Path) -> None:
    records = tmp_path / "l1_geometries" / "records"
    records.mkdir(parents=True)
    path = records / "seed.xyz"
    path.write_text("1\nL1\nC 0 0 0\n", encoding="utf-8")
    assert "L1_GEOMETRY" in LCB26_GEOMETRY_ONLY_DATASETS
    assert lcb26_geometry_paths(tmp_path, dataset="L1_GEOMETRY") == (path.resolve(),)
