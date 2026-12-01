from __future__ import annotations

import json
from pathlib import Path

from matrix_gui.ts_exploration_audit import (
    audit_transition_state_campaign,
    validate_transition_state_qualified_baseline,
)


def _write(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_campaign_audit_uses_scientific_results_and_reciprocal_paths(
    tmp_path: Path,
):
    root = tmp_path / "campaign"
    definition = _write(
        tmp_path / "definition.json",
        {
            "schema": "matrix.ts_exploration_campaign.v1",
            "campaign_id": "test",
            "default_expected_outcome": "TRANSITION_STATE",
            "cases": [
                {
                    "case_id": "A01",
                    "reciprocal_case_id": "A02",
                    "reaction_class_id": "ATOM_TRANSFER",
                    "system": "x",
                },
                {
                    "case_id": "A02",
                    "reciprocal_case_id": "A01",
                    "reaction_class_id": "ATOM_TRANSFER",
                    "system": "reverse x",
                },
                {
                    "case_id": "negative-control",
                    "reaction_class_id": "ATOM_ELIMINATION",
                    "expected_outcome": "NO_TRANSITION_STATE",
                    "system": "c",
                },
            ],
        },
    )
    case = root / "A01_test"
    _write(
        case / "endpoints" / "endpoint-optimization-results.json",
        {
            "schema": "matrix.keymaker.ts_endpoint_optimization_result.v1",
            "status": "ENDPOINTS_READY_FOR_PATH_REBUILD",
            "endpoints": [
                {"exact_final_hessian": True, "final_hessian_index": 0},
                {"exact_final_hessian": True, "final_hessian_index": 0},
            ],
        },
    )
    exploitation = _write(
        case / "tier2" / "standard-ts-exploitation" / "exploitation-results.json",
        {
            "schema": "matrix.keymaker.ts_guess_exploitation_result.v1",
            "status": "STANDARD_TS_EXPLOITATION_COMPLETE_EXACT_INDEX_ONE",
            "request_path": "unused",
            "iterations": 7,
            "energy_evaluations": 8,
            "gradient_evaluations": 8,
            "exact_final_hessian": True,
            "final_hessian_index": 1,
        },
    )
    request = _write(
        exploitation.parent / "irc-validation" / "irc-request.json",
        {"exploitation_result": str(exploitation)},
    )
    _write(
        request.with_name("irc-results.json"),
        {
            "schema": "matrix.keymaker.ts_guess_irc_result.v1",
            "status": "BIDIRECTIONAL_IRC_VERIFIED_TO_DECLARED_MINIMA",
            "request_path": str(request),
            "irc_verification": {
                "verified": True,
                "target_minima": {"verified": True},
            },
        },
    )
    _write(
        case / "old" / "exploitation-failure.json",
        {
            "schema": "matrix.keymaker.ts_guess_exploitation_failure.v1",
            "message": "superseded",
        },
    )
    (root / "A02_reverse").mkdir(parents=True)

    result = audit_transition_state_campaign(
        definition, root, output_directory=tmp_path / "audit"
    )
    records = {record["case_id"]: record for record in result["cases"]}

    assert records["A01"]["classification"] == "QUALIFIED"
    assert records["A01"]["saddles"][0]["iterations"] == 7
    assert records["A02"]["classification"] == "QUALIFIED_BY_RECIPROCAL_PATH"
    assert records["A02"]["endpoint_minima_verified"] is True
    assert records["negative-control"]["classification"] == "NOT_RUN_NEGATIVE_CONTROL"
    assert (tmp_path / "audit" / "campaign-audit.json").is_file()
    assert (tmp_path / "audit" / "campaign-audit.md").is_file()


def test_campaign_audit_distinguishes_unresolved_scientific_outcomes(
    tmp_path: Path,
):
    root = tmp_path / "campaign"
    case_ids = ("A01", "A02", "A03", "A04")
    definition = _write(
        tmp_path / "definition.json",
        {
            "schema": "matrix.ts_exploration_campaign.v1",
            "campaign_id": "unresolved-outcomes",
            "default_expected_outcome": "TRANSITION_STATE",
            "cases": [
                {
                    "case_id": case_id,
                    "reaction_class_id": "ATOM_TRANSFER",
                    "system": case_id,
                }
                for case_id in case_ids
            ],
        },
    )
    for case_id in case_ids:
        (root / f"{case_id}_test").mkdir(parents=True)

    _write(
        root / "A01_test" / "exploitation-results.json",
        {
            "schema": "matrix.keymaker.ts_guess_exploitation_result.v1",
            "status": "STANDARD_TS_EXPLOITATION_COMPLETE_EXACT_INDEX_ONE",
            "iterations": 5,
            "energy_evaluations": 6,
            "gradient_evaluations": 6,
            "exact_final_hessian": True,
            "final_hessian_index": 1,
        },
    )
    failures = {
        "A01": "IRC endpoints do not match the declared minima",
        "A02": "LINK did not converge: max_steps=50",
        "A03": "failed exact index-one verification",
        "A04": "freezing string did not close within its nominal-node safety bound",
    }
    schemas = {
        "A01": "matrix.keymaker.ts_guess_irc_failure.v1",
        "A02": "matrix.keymaker.ts_guess_exploitation_failure.v1",
        "A03": "matrix.keymaker.ts_guess_exploitation_failure.v1",
        "A04": "matrix.keymaker.ts_guess_freezing_string_failure.v1",
    }
    for case_id, message in failures.items():
        _write(
            root / f"{case_id}_test" / "failure.json",
            {"schema": schemas[case_id], "message": message},
        )

    result = audit_transition_state_campaign(
        definition, root, output_directory=tmp_path / "audit"
    )
    classifications = {
        record["case_id"]: record["classification"] for record in result["cases"]
    }
    assert classifications == {
        "A01": "EXACT_SADDLE_WRONG_CONNECTIVITY",
        "A02": "EXPLOITATION_NOT_CONVERGED_WITHIN_50_STEPS",
        "A03": "EXPLOITATION_EXACT_INDEX_MISMATCH",
        "A04": "TIER2_SAFETY_BOUND_REACHED",
    }


def test_qualified_baseline_rejects_lost_irc_or_iteration_regression(
    tmp_path: Path,
):
    baseline = _write(
        tmp_path / "baseline.json",
        {
            "schema": "matrix.keymaker.ts_exploration_qualified_baseline.v1",
            "campaign_id": "test",
            "accepted_cases": [
                {
                    "case_id": "A01",
                    "classification": "QUALIFIED",
                    "saddles": [
                        {
                            "role": "PRIMARY_CASE_SADDLE",
                            "maximum_iterations": 4,
                            "irc_required": True,
                        }
                    ],
                }
            ],
        },
    )
    audit = {
        "campaign_id": "test",
        "cases": [
            {
                "case_id": "A01",
                "classification": "QUALIFIED",
                "endpoint_minima_verified": True,
                "saddles": [
                    {
                        "role": "PRIMARY_CASE_SADDLE",
                        "iterations": 4,
                        "exact_hessian_index": 1,
                        "irc_verified": True,
                    }
                ],
            }
        ]
    }
    validate_transition_state_qualified_baseline(audit, baseline)

    audit["cases"][0]["saddles"][0]["irc_verified"] = False
    try:
        validate_transition_state_qualified_baseline(audit, baseline)
    except ValueError as error:
        assert "IRC qualification was lost" in str(error)
    else:
        raise AssertionError("lost IRC qualification was accepted")
