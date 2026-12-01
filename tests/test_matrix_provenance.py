from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_core import (
    PROVENANCE_SCHEMA,
    ProvenanceLedger,
    ensure_workspace,
    provenance_schema_path,
)
from matrix_core.cli import matrix_main


def test_provenance_ledger_is_append_only_and_schema_valid(tmp_path: Path):
    workspace = ensure_workspace(tmp_path / "project")
    ledger = ProvenanceLedger(workspace, project_id="water")

    first = ledger.append(
        "project.created",
        actor="keymaker",
        subject_id="water",
        payload={"status": "guided"},
    )
    second = ledger.append(
        "workflow.planned",
        actor="keymaker",
        subject_id="geometry_optimization",
        payload={"recipe": "geometry_optimization"},
    )

    assert first.schema == PROVENANCE_SCHEMA
    assert first.sequence == 1
    assert second.sequence == 2
    assert second.previous_hash == first.event_hash
    verification = ledger.verify()
    assert verification.valid
    assert verification.event_count == 2
    schema = json.loads(provenance_schema_path().read_text(encoding="utf-8"))
    assert schema["properties"]["schema"]["const"] == PROVENANCE_SCHEMA
    for event in ledger.events():
        assert set(schema["required"]).issubset(event.to_dict())


def test_provenance_verification_detects_payload_tampering(tmp_path: Path):
    ledger = ProvenanceLedger(ensure_workspace(tmp_path / "project"), project_id="glycine")
    ledger.append(
        "qm.resolved",
        actor="keymaker",
        subject_id="energy",
        payload={"backend": "orca", "method": "PBE0"},
    )
    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    data["payload"]["method"] = "changed-after-recording"
    ledger.path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    verification = ledger.verify()
    assert not verification.valid
    assert "invalid event_hash" in verification.errors[0]


def test_provenance_registers_artifacts_by_reference(tmp_path: Path):
    workspace = ensure_workspace(tmp_path / "project")
    artifact = workspace.outputs / "result.json"
    artifact.write_text('{"energy": -76.0}\n', encoding="utf-8")
    event = ProvenanceLedger(workspace, project_id="water").register_artifact(
        artifact,
        role="final-result",
        artifact_schema="matrix.result.v1",
    )

    reference = event.payload["artifact"]
    assert reference["path"] == "outputs/result.json"
    assert reference["role"] == "final-result"
    assert reference["schema"] == "matrix.result.v1"
    assert len(reference["sha256"]) == 64
    assert "energy" not in reference


def test_restart_is_appended_without_rewriting_failed_attempt(tmp_path: Path):
    ledger = ProvenanceLedger(ensure_workspace(tmp_path / "project"), project_id="uracil")
    failed = ledger.append(
        "job.failed",
        actor="matrix-job-runner",
        subject_id="job-old",
        payload={"status": "failed"},
    )
    restarted = ledger.append(
        "job.restarted",
        actor="keymaker",
        subject_id="job-new",
        payload={"previous_job_id": "job-old"},
    )
    ledger.append(
        "job.queued",
        actor="matrix-job-runner",
        subject_id="job-new",
        payload={"status": "queued"},
    )

    events = ledger.events()
    assert events[0] == failed
    assert events[1] == restarted
    assert events[1].payload["previous_job_id"] == events[0].subject_id
    assert ledger.verify().valid


def test_provenance_cli_reports_valid_and_tampered_ledgers(tmp_path: Path, capsys):
    project = tmp_path / "project"
    ledger = ProvenanceLedger(ensure_workspace(project), project_id="benzene")
    ledger.append("project.created", subject_id="benzene")

    assert matrix_main(["provenance", str(project)]) == 0
    assert "Valid Keymaker provenance: 1 events" in capsys.readouterr().out

    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    data["subject_id"] = "tampered"
    ledger.path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    assert matrix_main(["provenance", str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False
    assert report["errors"] == ["event 1: invalid event_hash"]


def test_provenance_rejects_unknown_events_and_non_json_numbers(tmp_path: Path):
    ledger = ProvenanceLedger(ensure_workspace(tmp_path / "project"))
    with pytest.raises(ValueError, match="unsupported provenance event type"):
        ledger.append("shell.executed")
    with pytest.raises(ValueError, match="Out of range float"):
        ledger.append("project.created", payload={"score": float("nan")})
