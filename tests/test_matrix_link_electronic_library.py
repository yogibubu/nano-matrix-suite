from pathlib import Path
import json

from matrix_link import resolve_lcb26_electronic


def test_unified_lcb26_resolves_lcb25_record(tmp_path: Path) -> None:
    target = tmp_path / "enriched" / "LCB25" / "PCS2"
    target.mkdir(parents=True)
    record = {
        "identifier": "LCB26:PCS2:glycine_I",
        "source_library": "LCB26",
        "cm5_raw_e": [0.0],
        "cm5_charges_e": [0.0],
        "mayer_bond_orders": [[0.0]],
        "mayer_bond_components": [],
        "synthon_descriptors": [],
        "geometry_sha256": "x",
        "cm5_provenance": {},
        "mayer_provenance": {},
        "converged": True,
    }
    (target / "glycine_I.cm5_mayer.json").write_text(json.dumps(record), encoding="utf-8")
    assert resolve_lcb26_electronic(tmp_path, "LCB26:PCS2:glycine_I")["source_library"] == "LCB26"
