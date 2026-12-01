from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lcb25_overlay_covers_every_complete_pcs2_harmonic_record() -> None:
    campaign = json.loads(
        (ROOT / "benchmarks/xtb_hessian_transferability/campaign.v1.json").read_text()
    )
    overlay = json.loads(
        (ROOT / "data/lcb26/harmonic/lcb25_pcs2_overlay.v1.json").read_text()
    )
    expected = {
        case["id"]
        for case in campaign["cases"]
        if case.get("status") == "COMPLETE" and ":PCS2:" in case["lcb26_identifier"]
    }

    assert overlay["schema"] == "matrix.lcb25_lcb26.harmonic_overlay.v1"
    assert overlay["status"] == "CERTIFIED"
    assert overlay["record_count"] == len(overlay["records"]) == len(expected)
    assert {record["case_id"] for record in overlay["records"]} == expected
    assert not Path(overlay["lcb26_campaign"]).is_absolute()
    for record in overlay["records"]:
        lcb26 = record["lcb26"]
        geometry = ROOT / "data/lcb26" / lcb26["geometry_path"]
        harmonic = ROOT / "data/lcb26" / lcb26["harmonic_record"]
        assert _sha256(geometry) == lcb26["geometry_sha256"]
        assert _sha256(harmonic) == lcb26["harmonic_record_sha256"]
        assert record["lcb25"]["geometry_sha256"] == lcb26["geometry_sha256"]
        assert record["identity"] == {
            "atom_order": "CERTIFIED_IDENTITY",
            "cartesian_frame": "EXACT",
            "maximum_abs_coordinate_error_angstrom": 0.0,
        }
