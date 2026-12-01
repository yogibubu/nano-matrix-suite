from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pytest


pytestmark = pytest.mark.external_qm

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "benchmarks/smith/baker_ts/link_final_reference/manifest.json"
DEFAULT_REPORT = ROOT / "artifacts/baker-ts-qualification/report.json"


def test_complete_baker_ts_real_qm_qualification_passed() -> None:
    report = Path(os.environ.get("MATRIX_BAKER_TS_QUALIFICATION_REPORT", DEFAULT_REPORT))
    if not report.is_file():
        raise AssertionError("Baker TS real-QM qualification report has not been generated")
    payload = json.loads(report.read_text(encoding="utf-8"))

    assert payload["schema"] == "matrix.link.baker_ts_qualification_report.v2"
    assert re.fullmatch(r"[0-9a-f]{40}", payload["repository_commit"])
    current_commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert payload["repository_commit"] == current_commit
    assert payload["contract_sha256"] == hashlib.sha256(CONTRACT.read_bytes()).hexdigest()
    assert payload["hosts"] == ["mac-studio"]
    assert payload["missing_case_ids"] == []
    assert payload["unexpected_case_ids"] == []
    assert payload["duplicate_case_ids"] == []
    assert payload["passed_cases"] == payload["total_cases"] == 25
    assert payload["passed"] is True
    assert [case["case_id"] for case in payload["cases"]] == list(range(1, 26))
    assert all(case["passed"] and all(case["checks"].values()) for case in payload["cases"])
