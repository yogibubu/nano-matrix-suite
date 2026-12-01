from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_public_ch3o_fixture_and_blind_radical_report_are_frozen():
    fixture = ROOT / "tests/fixtures/lock"
    source = json.loads((fixture / "ch3o_2025_source.json").read_text())
    for name, expected in source["files"].items():
        assert hashlib.sha256((fixture / name).read_bytes()).hexdigest() == expected
    report = json.loads(
        (ROOT / "docs/reports/lock_radical_blind_benchmark_20261015.json").read_text()
    )
    assert report["author_contact"] == "not requested and not performed"
    assert report["ch3o"]["blind_spfit"]["validation_line_records"] == 411
    assert report["ch3o"]["blind_spfit"]["validation"]["rms_residual_MHz"] == 2.385872
    assert report["ho2_lock_blind"]["status"] == "converged"
    assert report["ho2_lock_blind"]["metrics"]["validation_rms_residual_MHz"] < 0.25
