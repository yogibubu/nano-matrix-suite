"""Acceptance gates for the exclusive consolidated KEYMAKER route."""

from __future__ import annotations

import json

import pytest

from matrix_core import (
    build_five_tool_keymaker_plan,
    five_tool_plan_schema_path,
    five_tool_readiness_contracts,
    five_tool_readiness_schema_path,
    immutable_five_tool_artifact,
    package_capability,
    validate_five_tool_keymaker_plan,
)
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


TOOLS = {"SWITCH", "ORACLE", "SMITH", "LINK", "APOC"}


def test_each_tool_has_one_versioned_caller_safe_readiness_contract() -> None:
    contracts = five_tool_readiness_contracts()
    assert {item["tool"] for item in contracts} == TOOLS
    assert len(contracts) == 5
    assert all(item["schema"] == "matrix.keymaker.five-tool-readiness.v1" for item in contracts)
    assert all(item["access"] == "KEYMAKER_ONLY" for item in contracts)
    assert all(len(item["contract_sha256"]) == 64 for item in contracts)
    contracts[0]["tool"] = "MUTATED"
    assert five_tool_readiness_contracts()[0]["tool"] == "SWITCH"
    import jsonschema

    schema = json.loads(five_tool_readiness_schema_path().read_text(encoding="utf-8"))
    for contract in five_tool_readiness_contracts():
        jsonschema.validate(contract, schema)


def test_five_scientific_packages_are_keymaker_only_providers(tmp_path) -> None:
    for tool in TOOLS:
        assert package_capability(tool.casefold()).keymaker_mode == "provider"
    source = tmp_path / "source.json"
    source.write_text("{}\n", encoding="utf-8")
    artifact = immutable_five_tool_artifact(
        source, schema="matrix.keymaker.source.v1", owner="KEYMAKER"
    )
    with pytest.raises(PermissionError, match="KEYMAKER-only"):
        build_five_tool_keymaker_plan(
            "minimum",
            source_artifacts=(artifact,),
            manifest_sha256={"protocol": "a" * 64},
            issuer="direct-python-client",
        )
    schema = json.loads(five_tool_plan_schema_path().read_text(encoding="utf-8"))
    plan = build_five_tool_keymaker_plan(
        "minimum",
        source_artifacts=(artifact,),
        manifest_sha256={"protocol": "a" * 64},
    )
    import jsonschema

    jsonschema.validate(plan, schema)


@pytest.mark.parametrize(
    "workflow",
    ("minimum", "noncovalent_minimum", "ts_endpoint_pair", "energy_only"),
)
def test_keymaker_can_launch_fail_resume_and_audit_every_acceptance_route(
    tmp_path, workflow
) -> None:
    root = tmp_path / workflow
    root.mkdir()
    source = root / "source.json"
    source.write_text(json.dumps({"workflow": workflow}) + "\n", encoding="utf-8")
    pipeline = KeymakerPipeline(root)

    plan = pipeline.prepare_five_tool_workflow(
        workflow,
        source_path=source,
        manifest_sha256={
            "backend": "a" * 64,
            "oracle": "b" * 64,
            "smith": "c" * 64,
            "link": "d" * 64,
        },
    )
    assert plan["route"] == ["SWITCH", "ORACLE", "SMITH", "LINK"]
    assert plan["link_services"] == ["APOC"]
    assert plan["excluded_tools"] == ["ARCHITECT", "TRINITY"]
    dry_run = pipeline.dry_run_five_tool_workflow()
    assert dry_run["ready"] is True
    assert {item["tool"] for item in dry_run["stages"]} == TOOLS
    assert pipeline.launch_five_tool_workflow()["status"] == "queued"
    failed = pipeline.fail_five_tool_workflow("LINK", "synthetic recoverable failure")
    resumed = pipeline.resume_five_tool_workflow("LINK")
    assert failed["event_type"] == "job.failed"
    assert resumed["event_type"] == "job.restarted"
    audit = pipeline.audit_five_tool_workflow()
    assert audit["valid"] is True
    assert audit["provenance"]["event_count"] == 4


def test_plan_and_source_tampering_fail_closed(tmp_path) -> None:
    source = tmp_path / "source.json"
    source.write_text("{}\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_five_tool_workflow(
        "minimum",
        source_path=source,
        manifest_sha256={"protocol": "a" * 64},
    )
    plan = json.loads(pipeline.five_tool_plan_path.read_text(encoding="utf-8"))
    plan["workflow"] = "energy_only"
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_five_tool_keymaker_plan(plan)

    source.write_text('{"tampered": true}\n', encoding="utf-8")
    dry_run = pipeline.dry_run_five_tool_workflow()
    assert dry_run["ready"] is False
    assert "content identity changed" in dry_run["issues"][0]
