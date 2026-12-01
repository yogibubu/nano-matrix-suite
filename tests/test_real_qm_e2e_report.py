import json
from pathlib import Path
import re

import pytest

pytestmark = pytest.mark.external_qm

REPORT = Path(__file__).resolve().parents[1] / "artifacts/real-qm-e2e/glycine/real-qm-e2e-report.json"


def test_real_glycine_qm_report_contains_remote_results():
    if not REPORT.is_file():
        raise AssertionError("real QM report has not been generated")
    payload = json.loads(REPORT.read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.keymaker.real-qm-e2e-report.v2"
    provenance = payload["provenance"]
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["repository_commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", provenance["source_sha256"])
    assert provenance["generated_utc"].endswith("+00:00")
    gdv = payload["results"]["GDV/ORACLE"]
    xtb = payload["results"]["XTB/MAC-STUDIO"]
    assert gdv["status"] == "completed"
    assert gdv["optimization"] is True
    assert gdv["hessian"] is True
    assert gdv["frequency_count"] == 24
    assert xtb["status"] == "completed"
    assert xtb["optimization"] is True
    assert xtb["hessian"] is True
    assert xtb["hessian_shape"] == [30, 30]
    assert xtb["mode_count"] == 24
    assert all(payload["results"][name]["status"] == "completed" for name in ("ORCA", "Molpro", "MRCC", "eT", "PySCF"))
    assert payload["results"]["PySCF"]["hessian_shape"] == [10, 10, 3, 3]
