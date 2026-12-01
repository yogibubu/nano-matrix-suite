from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_core import resolve_keymaker_protocol


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "xtb_hessian_b3lyp_comparison"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_b3lyp_campaign_is_complete_and_keymaker_owned() -> None:
    campaign = _json(BENCHMARK / "campaign.v1.json")
    protocol = resolve_keymaker_protocol("lcb26-b3lyp-harmonic.v1")
    assert campaign["reference_level"] == "B3LYP/6-31+G*"
    assert campaign["keymaker_protocol"] == {
        "id": protocol.protocol_id,
        "sha256": protocol.sha256,
    }
    assert len(campaign["cases"]) == 21
    assert all(row["status"] == "COMPLETE" for row in campaign["cases"])
    for row in campaign["cases"]:
        record = _json(ROOT / row["harmonic_record"])
        assert record["provenance"]["entrypoint"] == "KEYMAKER"
        assert record["provenance"]["keymaker_protocol_sha256"] == protocol.sha256
        assert record["cartesian_hessian"]["dimension"] == 3 * row["atoms"]
        assert len(record["optimized_coordinates_angstrom_in_lcb26_frame"]) == row["atoms"]
        assert record["harmonic_validation"]["recomputed_max_abs_error_cm-1"] <= 0.02


def test_b3lyp_minimum_audit_retains_only_the_known_saccharin_soft_mode() -> None:
    summary = _json(BENCHMARK / "import-summary.json")
    assert summary["status"] == "COMPLETE"
    negatives = {
        row["id"]: row["negative_modes_below_minus_10_cm-1"]
        for row in summary["cases"]
        if row["negative_modes_below_minus_10_cm-1"]
    }
    assert negatives == {"saccharin": 1}
    saccharin = next(row for row in summary["cases"] if row["id"] == "saccharin")
    assert saccharin["lowest_frequency_cm-1"] == pytest.approx(-19.0124, abs=0.02)


def test_b3lyp_to_mp2_stops_at_five_family_factors() -> None:
    fit = _json(BENCHMARK / "fit" / "b3lyp_to_mp2_fit.v1.json")
    assert fit["status"] == "COMPLETED"
    assert fit["selection"]["plateau_detected"] is True
    assert fit["selection"]["factor_count"] == 5
    assert fit["selection"]["selected_hydrogen_role"] is None
    assert fit["hydrogen_role_audit"]["selected"] is None
    raw = fit["raw_metrics"]
    scaled = fit["metrics"]
    assert scaled["validation"]["frequency_rms_error_cm-1"] == pytest.approx(
        16.4179830914
    )
    assert scaled["validation"]["frequency_rms_error_cm-1"] < raw["validation"][
        "frequency_rms_error_cm-1"
    ]
    assert scaled["external_validation"]["frequency_rms_error_cm-1"] > raw[
        "external_validation"
    ]["frequency_rms_error_cm-1"]


def test_xtb_to_b3lyp_retains_the_large_semiempirical_improvement() -> None:
    fit = _json(BENCHMARK / "fit" / "xtb_to_b3lyp_fit.v1.json")
    assert fit["selection"]["factor_count"] == 9
    assert fit["metrics"]["validation"]["frequency_rms_error_cm-1"] == pytest.approx(
        34.1006856871
    )
    assert fit["metrics"]["external_validation"]["frequency_rms_error_cm-1"] == pytest.approx(
        28.6207827046
    )
    assert fit["metrics"]["validation"]["mean_assigned_mode_overlap"] > fit[
        "raw_metrics"
    ]["validation"]["mean_assigned_mode_overlap"]
