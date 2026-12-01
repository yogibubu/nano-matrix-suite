from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/validation/audit_lock_dme_cdms_catalog.py"


def _module():
    spec = importlib.util.spec_from_file_location("audit_lock_dme", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pickett_dme_quantum_numbers_are_parsed_by_fixed_columns() -> None:
    record = _module()._parse(
        "     869.7120  0.0020 -9.9753 3  168.0950656  46514140420 615 1    19 713 1"
    )
    assert record["tag"] == 46_514
    assert record["qn_format"] == 1404
    assert record["upper"] == (20, 6, 15, 1)
    assert record["lower"] == (19, 7, 13, 1)


def test_frozen_dme_audit_validates_against_schema() -> None:
    report = json.loads(
        (ROOT / "docs/reports/lock_dme_cdms_catalog_audit_20261018.json").read_text()
    )
    schema = json.loads(
        (ROOT / "docs/schemas/matrix.lock.dme_cdms_catalog_audit.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(report)
    assert report["passed"]
    assert report["source"]["record_kind"] == "calculated CDMS catalog frequencies"
