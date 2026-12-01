from __future__ import annotations

import json

from matrix_core import (
    STATE_CONTRACT_SCHEMA,
    STATE_OWNERS,
    build_workflow_plan,
    ensure_workspace,
    read_state_contract,
    state_contract_schema_path,
    write_workflow_plan,
)


def test_workflow_write_materializes_cross_owner_state_contract(tmp_path):
    workspace = ensure_workspace(tmp_path / "project")
    plan = build_workflow_plan(
        "zaff_force_field",
        objective="Build a validated ZAFF field",
        project_id="water-zaff",
        present_artifacts=("matrix.input.structure.v1",),
    )

    write_workflow_plan(plan, workspace)
    contract = read_state_contract(workspace)

    assert contract.schema == STATE_CONTRACT_SCHEMA
    assert tuple(owner.owner for owner in contract.owners) == STATE_OWNERS
    assert {checkpoint.owner for checkpoint in contract.checkpoints} >= {
        "KEYMAKER",
        "ORACLE",
        "SMITH",
        "ARCHITECT",
    }
    assert all(checkpoint.produced_artifacts for checkpoint in contract.checkpoints)
    assert {artifact.id for artifact in contract.artifacts} >= {
        "keymaker.project",
        "keymaker.workflow",
        "matrix.xyz.primitives.v2",
        "oracle.gic.definition.v1",
        "matrix.qm.hessian.v1",
        "matrix.zaff.force_field.v1",
    }
    workflow = next(item for item in contract.artifacts if item.id == "keymaker.workflow")
    assert workflow.status == "verified"
    assert len(workflow.sha256) == 64


def test_state_contract_round_trip_increments_revision(tmp_path):
    workspace = ensure_workspace(tmp_path / "project")
    plan = build_workflow_plan(
        "geometry_optimization",
        objective="Optimize a structure",
        project_id="glycine",
        present_artifacts=("matrix.input.structure.v1",),
    )

    write_workflow_plan(plan, workspace)
    first = read_state_contract(workspace)
    write_workflow_plan(plan, workspace)
    second = read_state_contract(workspace)

    assert second.revision == first.revision + 1
    assert second.created_utc == first.created_utc
    assert second.updated_utc >= first.updated_utc


def test_packaged_state_schema_matches_serialized_contract(tmp_path):
    workspace = ensure_workspace(tmp_path / "project")
    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Build SONIC coordinates",
        project_id="azulene",
        present_artifacts=("matrix.input.structure.v1",),
    )
    write_workflow_plan(plan, workspace)
    payload = read_state_contract(workspace).to_dict()
    schema = json.loads(state_contract_schema_path().read_text(encoding="utf-8"))

    assert schema["properties"]["schema"]["const"] == STATE_CONTRACT_SCHEMA
    assert set(schema["required"]).issubset(payload)
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(payload, schema)
