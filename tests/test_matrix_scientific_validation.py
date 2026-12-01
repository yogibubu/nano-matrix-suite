from __future__ import annotations

import pytest

from matrix_core import SCIENTIFIC_VALIDATION_SCHEMA, ScientificValidationRecord


def test_scientific_validation_record_is_stable_and_machine_readable() -> None:
    record = ScientificValidationRecord(
        owner="smith",
        subject="SOOP_ANALYTIC_DERIVATIVES",
        passed=True,
        metrics={"max_hessian_error": 0.0, "max_gradient_error": 2.0e-10},
        thresholds={"gradient_tolerance": 1.0e-8},
        context={"geometry_count": 2},
    )
    assert record.to_dict() == {
        "schema": SCIENTIFIC_VALIDATION_SCHEMA,
        "owner": "SMITH",
        "subject": "SOOP_ANALYTIC_DERIVATIVES",
        "status": "PASS",
        "metrics": {"max_gradient_error": 2.0e-10, "max_hessian_error": 0.0},
        "thresholds": {"gradient_tolerance": 1.0e-8},
        "context": {"geometry_count": 2},
    }


@pytest.mark.parametrize("value", (float("nan"), float("inf")))
def test_scientific_validation_rejects_nonfinite_metrics(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        ScientificValidationRecord(
            owner="EPOC",
            subject="ELLIPSOID_HESSIAN",
            passed=False,
            metrics={"max_error": value},
        )


def test_keymaker_aggregates_common_records_and_fails_closed() -> None:
    from matrix_gui.keymaker_operations import aggregate_keymaker_scientific_validation

    passed = ScientificValidationRecord(
        owner="EPOC", subject="CPCM", passed=True, metrics={"error": 1.0e-9}
    ).to_dict()
    failed = ScientificValidationRecord(
        owner="APOC", subject="CM5", passed=False, metrics={"error": 0.2}
    ).to_dict()
    summary = aggregate_keymaker_scientific_validation(
        {"artifact": {"scientific_validation": passed}},
        {"nested": [failed, passed]},
    )
    assert summary["status"] == "FAIL"
    assert summary["record_count"] == 2
    assert summary["passed_count"] == 1
    assert summary["failed_count"] == 1
    assert summary["owners"] == ["APOC", "EPOC"]
