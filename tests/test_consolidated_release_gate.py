from pathlib import Path

from tools.release.run_consolidated_release_gate import (
    RELEASE_GATE_SCHEMA,
    GateStage,
    _checkpoint_stage_valid,
    _sha256,
    build_release_gate_plan,
    run_gate,
)


def test_release_gate_plan_covers_every_consolidation_gate(tmp_path: Path) -> None:
    plan = build_release_gate_plan(
        Path("/repo"),
        tmp_path,
        tag="release-v1",
        environment=Path("/config/environment.json"),
        revision="a" * 40,
    )

    assert tuple(stage.name for stage in plan) == (
        "remote_connectivity_preflight",
        "local_wheelhouse",
        "materialize_local_test_extensions",
        "full_test_suite",
        "local_runtime_manifest",
        "local_clean_install",
        "remote_native_wheelhouses_and_clean_installs",
        "scientific_artifact_parity",
        "native_numerical_parity",
        "multihost_scientific_smoke",
        "compact_local_clean_install_evidence",
        "host_dependency_locks",
        "rollback_drill",
    )
    parity = next(stage for stage in plan if stage.name == "native_numerical_parity")
    assert "--qualification" in parity.command
    assert str(tmp_path / "remote-wheelhouse-qualification.json") in parity.command


def test_release_gate_dry_run_is_non_mutating(tmp_path: Path) -> None:
    output = tmp_path / "evidence"
    payload = run_gate(
        Path.cwd(),
        output,
        tag="release-v1",
        environment=tmp_path / "environment.json",
        dry_run=True,
    )

    assert payload["schema"] == RELEASE_GATE_SCHEMA
    assert payload["status"] == "DRY_RUN"
    assert not output.exists()


def test_release_gate_checkpoint_requires_matching_command_and_artifact(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "stage.json"
    artifact.write_text("{}\n", encoding="utf-8")
    stage = GateStage("stage", ("tool", "--flag"), (str(artifact),))
    record = {
        "status": "PASS",
        "command": list(stage.command),
        "artifacts": {str(artifact): _sha256(artifact)},
    }

    assert _checkpoint_stage_valid(stage, record)
    artifact.write_text('{"changed": true}\n', encoding="utf-8")
    assert not _checkpoint_stage_valid(stage, record)


def test_compaction_and_clean_install_track_the_same_evidence_file(
    tmp_path: Path,
) -> None:
    plan = build_release_gate_plan(
        Path("/repo"),
        tmp_path,
        tag="release-v1",
        environment=tmp_path / "environment.json",
        revision="a" * 40,
    )
    stages = {stage.name: stage for stage in plan}

    assert (
        stages["local_clean_install"].artifacts
        == stages["compact_local_clean_install_evidence"].artifacts
    )
