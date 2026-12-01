from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import zipfile

import pytest

from matrix_core import convert_value, validate_unit_handoff
from matrix_gui.keymaker_governance import NotificationCenter
from matrix_gui.keymaker_operations import (
    BACKGROUND_JOB_SCHEMA,
    atomic_json_write,
    build_qm_status_snapshot,
    validate_qm_telemetry,
    compare_keymaker_geometries,
    export_job_migration,
    inspect_molden_artifact,
    read_job_log_tail,
    read_qm_telemetry_tail,
    classify_qm_operational_state,
    verify_job_migration,
)
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
from matrix_gui.keymaker_production_control import (
    AdaptiveRuntimeEstimator,
    AutomaticRecovery,
    CredentialDiagnostics,
    DifferentialValidator,
    ReproducibilityPackager,
    VisualVariantComparator,
)
from matrix_gui.molecule_commands import (
    build_smiles_artifacts,
    validate_keymaker_molecule,
)
from matrix_switch import build_cartesian_seed, parse_smiles


def test_job_migration_bundle_round_trip_is_verified_without_execution(tmp_path):
    run_dir = tmp_path / "runs" / "sample"
    run_dir.mkdir(parents=True)
    request = run_dir / "request.json"
    status = run_dir / "background-job.json"
    log = run_dir / "background-job.log"
    request.write_text(json.dumps({"schema": "matrix.keymaker.menu_request.v1"}), encoding="utf-8")
    log.write_text("checkpoint reached\n", encoding="utf-8")
    atomic_json_write(
        status,
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "migration-test",
            "request": str(request),
            "log_path": str(log),
            "status": "interrupted",
            "job_migration_contract": {"schema": "matrix.keymaker.job_migration.v1"},
        },
    )
    bundle = tmp_path / "migration.zip"
    exported = export_job_migration(status, bundle)
    verified = verify_job_migration(bundle)
    assert exported["actions_started"] is False
    assert verified["valid"] is True
    assert verified["actions_started"] is False


def test_keymaker_molecule_validation_binds_switch_2d_identity_to_3d(tmp_path):
    graph = parse_smiles("C[C@H](O)C")
    geometry = build_cartesian_seed(graph, title="lactic-seed")
    result = validate_keymaker_molecule("C[C@H](O)C", geometry)

    assert result["schema"] == "matrix.keymaker.molecule_validation.v1"
    assert result["valid"] is True
    assert result["charge"] == 0
    assert result["stereochemistry"] == "specified"

    _, xyz_path, svg_path = build_smiles_artifacts(
        "C[C@H](O)C",
        workspace=tmp_path,
        title="lactic-seed",
    )
    assert xyz_path.is_file()
    assert svg_path.is_file()


def test_molden_artifact_requires_real_orbital_sections(tmp_path):
    valid = tmp_path / "water.molden"
    valid.write_text(
        "[Molden Format]\n[Atoms] Angs\nO 1 8 0 0 0\n[MO]\n Ene= -0.5\n Occup= 2\n",
        encoding="utf-8",
    )
    incomplete = tmp_path / "geometry.molden"
    incomplete.write_text("[Molden Format]\n[Atoms] Angs\n", encoding="utf-8")

    assert inspect_molden_artifact(valid)["valid"] is True
    assert inspect_molden_artifact(valid)["has_orbitals"] is True
    assert inspect_molden_artifact(incomplete)["valid"] is False


def test_geometry_comparison_reports_aligned_rmsd_and_provenance():
    reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    candidate = [[4.0, 3.0, 0.0], [4.0, 4.0, 0.0]]
    result = compare_keymaker_geometries(
        reference,
        candidate,
        reference_artifact_id="sha256:reference",
        candidate_artifact_id="sha256:candidate",
        atom_symbols=("H", "H"),
    )

    assert result["schema"] == "matrix.keymaker.geometry_comparison.v1"
    assert result["aligned_rmsd_angstrom"] == pytest.approx(0.0)
    assert result["reference_artifact_id"] == "sha256:reference"


def test_qm_status_snapshot_normalizes_determinate_and_live_fields():
    result = build_qm_status_snapshot(
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "qm-1",
            "status": "running",
            "node_id": "qm-optimize",
            "backend": "ORCA",
            "method": "B3LYP",
            "basis": "def2-SVP",
            "execution_target": {"kind": "remote", "name": "ORACLE"},
            "progress_current": 3,
            "progress_total": 10,
            "progress_detail": "SCF cycle",
            "metrics": {"scf_cycle": 3, "energy_hartree": -75.2},
            "updated_at_utc": "2026-08-14T10:00:00+00:00",
            "job_migration_contract": {"schema": "matrix.keymaker.job_migration.v1", "request_sha256": "a" * 64},
        }
    )

    assert result["schema"] == "matrix.keymaker.qm_status.v1"
    assert result["phase"] == "qm-optimize"
    assert result["progress"]["mode"] == "determinate"
    assert result["metrics"]["scf_cycle"] == 3
    assert result["provenance"]["request_sha256"] == "a" * 64


def test_qm_telemetry_contract_validates_without_parsing_backend_values():
    valid = validate_qm_telemetry(
        {
            "schema": "matrix.keymaker.qm_telemetry.v1",
            "phase": "scf",
            "detail": "backend-owned message",
            "emitted_at_utc": "2026-08-14T10:00:00+00:00",
            "metrics": {"backend_native_value": "opaque"},
        }
    )
    invalid = validate_qm_telemetry({"phase": "scf"})

    assert valid["valid"] is True
    assert invalid["valid"] is False


def test_qm_telemetry_sidecar_is_consumed_as_validated_opaque_records(tmp_path):
    sidecar = tmp_path / "matrix_qm_telemetry.jsonl"
    sidecar.write_text(
        "\n".join(
            (
                json.dumps({
                    "schema": "matrix.keymaker.qm_telemetry.v1",
                    "phase": "running",
                    "detail": "backend-owned message",
                    "emitted_at_utc": "2026-08-14T10:00:00+00:00",
                    "program": "ORCA",
                }),
                "not-json",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    result = read_qm_telemetry_tail(sidecar)

    assert result["available"] is True
    assert len(result["records"]) == 1
    assert result["records"][0]["detail"] == "backend-owned message"
    assert result["invalid_records"] == 1

    snapshot = build_qm_status_snapshot({"job_id": "qm-sidecar", "log_path": str(tmp_path / "job.log")})
    assert snapshot["telemetry"]["records"] == result["records"]


def test_job_log_tail_is_opaque_and_bounded(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("backend line\n" * 1000, encoding="utf-8")

    result = read_job_log_tail(log, max_bytes=1024)

    assert result["available"] is True
    assert result["truncated"] is True
    assert "backend line" in result["text"]


def test_qm_progress_detail_maps_to_explicit_scientific_phase():
    result = build_qm_status_snapshot(
        {
            "job_id": "qm-2",
            "status": "running",
            "phase": "hessian",
            "progress_detail": "Computing one final Hessian",
        }
    )

    assert result["phase"] == "hessian"


def test_qm_status_marks_old_heartbeat_as_stale():
    result = build_qm_status_snapshot(
        {
            "job_id": "qm-3",
            "status": "running",
            "heartbeat_at_utc": "2020-01-01T00:00:00+00:00",
        }
    )

    assert result["heartbeat"]["state"] == "stale"


def test_qm_status_only_transports_owner_verification_report():
    result = build_qm_status_snapshot(
        {"job_id": "qm-5", "verification": {"valid": True, "owner": "ORCA"}}
    )

    assert result["verification"]["declared"] is True
    assert result["verification"]["valid"] is True
    assert result["verification"]["report"]["owner"] == "ORCA"


def test_qm_operational_state_separates_verified_completion():
    assert classify_qm_operational_state({"status": "complete"}) == "complete_unverified"
    assert classify_qm_operational_state({"status": "complete", "verification": {"valid": True}}) == "complete_verified"


def test_qm_status_preserves_remote_monitor_contract():
    result = build_qm_status_snapshot(
        {
            "execution_target": {"kind": "remote", "host": "oracle"},
            "remote_job_directory": "/scratch/job-1",
        }
    )

    assert result["remote_monitor"]["host"] == "oracle"
    assert result["remote_monitor"]["reconnectable"] is True


def test_qm_status_reports_artifact_availability(tmp_path):
    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")
    result = build_qm_status_snapshot(
        {
            "job_id": "qm-4",
            "request": str(request),
            "log_path": str(tmp_path / "missing.log"),
        }
    )

    assert result["artifact_availability"]["input"]["available"] is True
    assert result["artifact_availability"]["log"]["available"] is False


def test_global_preflight_checks_complete_session_before_launch(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)

    snapshot = pipeline.run_global_preflight(quota_gb=0.1)
    report = snapshot["operations"]["global_preflight"]

    assert report["ready"] is True
    assert {item["name"] for item in report["checks"]} >= {
        "session_writable",
        "artifact_integrity",
        "decision_integrity",
        "execution_target",
        "disk_headroom",
    }


def test_automatic_recovery_finds_reconcilable_interrupted_job(tmp_path):
    run_dir = tmp_path / "runs" / "prediction_assignment"
    run_dir.mkdir(parents=True)
    result = run_dir / "result.json"
    result.write_text('{"schema":"matrix.keymaker.menu_result.v1"}\n', encoding="utf-8")
    request = run_dir / "request.json"
    request.write_text(
        json.dumps(
            {
                "menu": "prediction_assignment",
                "expected_result": str(result),
                "action": "thermo.conformer_ensemble",
            }
        ),
        encoding="utf-8",
    )
    atomic_json_write(
        run_dir / "background-job.json",
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "job-recover",
            "request": str(request),
            "command": ["owner-tool"],
            "status": "interrupted",
        },
    )

    report = AutomaticRecovery(tmp_path).audit()

    assert report["reconcilable"] == 1
    assert report["jobs"][0]["recommended_action"] == "reconcile"
    assert report["jobs"][0]["restart_checkpoint"] == "job-recover"


def test_automatic_recovery_is_idempotent_under_corrupt_state(tmp_path):
    corrupt_request_run = tmp_path / "runs" / "corrupt-request"
    corrupt_request_run.mkdir(parents=True)
    corrupt_request = corrupt_request_run / "request.json"
    corrupt_request.write_text("{truncated", encoding="utf-8")
    atomic_json_write(
        corrupt_request_run / "background-job.json",
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "corrupt-request",
            "request": str(corrupt_request),
            "command": ["owner-tool"],
            "status": "interrupted",
        },
    )

    corrupt_result_run = tmp_path / "runs" / "corrupt-result"
    corrupt_result_run.mkdir(parents=True)
    corrupt_result = corrupt_result_run / "result.json"
    corrupt_result.write_text("{partial", encoding="utf-8")
    corrupt_result_request = corrupt_result_run / "request.json"
    atomic_json_write(
        corrupt_result_request,
        {
            "menu": "exploitation",
            "expected_result": str(corrupt_result),
        },
    )
    atomic_json_write(
        corrupt_result_run / "background-job.json",
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "corrupt-result",
            "request": str(corrupt_result_request),
            "command": ["owner-tool"],
            "status": "complete",
        },
    )

    recovery = AutomaticRecovery(tmp_path)
    first = recovery.audit()
    second = recovery.audit()

    assert first["jobs"] == second["jobs"]
    by_id = {item["job_id"]: item for item in first["jobs"]}
    assert by_id["corrupt-request"]["recommended_action"] == "inspect"
    assert by_id["corrupt-result"]["recommended_action"] == "restart"
    assert by_id["corrupt-result"]["result_integrity"]["valid"] is False


def test_automatic_recovery_rejects_result_checksum_drift(tmp_path):
    run_dir = tmp_path / "runs" / "checksum"
    run_dir.mkdir(parents=True)
    result = run_dir / "result.json"
    result.write_text('{"schema":"matrix.keymaker.menu_result.v1"}\n', encoding="utf-8")
    request = run_dir / "request.json"
    atomic_json_write(
        request,
        {
            "menu": "perception",
            "expected_result": str(result),
            "expected_result_sha256": "0" * 64,
        },
    )
    atomic_json_write(
        run_dir / "background-job.json",
        {
            "schema": BACKGROUND_JOB_SCHEMA,
            "job_id": "checksum-drift",
            "request": str(request),
            "command": ["owner-tool"],
            "status": "interrupted",
        },
    )

    job = AutomaticRecovery(tmp_path).audit()["jobs"][0]

    assert job["recommended_action"] == "restart"
    assert job["result_integrity"]["reason"] == "expected result checksum mismatch"


def test_adaptive_runtime_learns_per_action_target_and_size(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "action": "link.optimize",
                "execution_target": {"name": "oracle"},
                "options": {"system_size": 2},
            }
        ),
        encoding="utf-8",
    )
    started = datetime.now(timezone.utc)
    job = {
        "job_id": "runtime-1",
        "status": "complete",
        "request": str(request),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": (started + timedelta(seconds=20)).isoformat(),
    }
    estimator = AdaptiveRuntimeEstimator(tmp_path)

    estimator.observe([job])
    estimate = estimator.estimate(
        action="link.optimize", target="oracle", system_size=4
    )

    assert estimate["estimated_seconds"] == pytest.approx(40.0)
    assert estimate["sample_count"] == 1
    assert estimate["confidence"] == "provisional"


def test_visual_variant_comparison_aligns_artifacts_by_role(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    for root, text in ((left, "left"), (right, "right")):
        artifact = root / "minimum.xyz"
        artifact.parent.mkdir(parents=True)
        artifact.write_text(f"1\n{text}\nH 0 0 0\n", encoding="utf-8")
        pipeline = KeymakerPipeline(root)
        pipeline.register_existing_input(
            "prediction_assignment", role="validated_minimum", path=str(artifact)
        )
        pipeline.set_experience_mode("operator" if root == left else "expert")

    comparison = VisualVariantComparator().compare(left, right)

    assert comparison["changed_count"] == 1
    row = next(
        item
        for item in comparison["artifacts"]
        if item["role"] == "validated_minimum"
    )
    assert row["left"]["sha256"] != row["right"]["sha256"]
    assert row["category"] == "structure"
    assert comparison["decisions_only_left"] == 1
    assert comparison["decisions_only_right"] == 1


def test_common_unit_coherence_normalizes_and_rejects_mixed_dimensions():
    assert convert_value(1.0, "bohr", "angstrom") == pytest.approx(
        0.529177210903
    )
    report = validate_unit_handoff(
        [{"role": "frequency", "units": "cm^-1"}],
        expected_dimensions={"frequency": "wavenumber"},
    )
    mismatch = validate_unit_handoff(
        [
            {
                "role": "frequency",
                "units": "GHz",
                "atom_order_hash": "candidate",
            }
        ],
        expected_dimensions={"frequency": "wavenumber"},
        expected_conventions={"atom_order_hash": "reference"},
    )

    assert report["valid"] is True
    assert report["records"][0]["canonical_units"] == "cm-1"
    assert mismatch["valid"] is False


def test_credential_diagnostics_never_persists_secret_values(tmp_path):
    diagnostics = CredentialDiagnostics(
        tmp_path,
        environment={
            "MOLPRO_KEY": "super-secret-value",
        },
    ).inspect()
    serialized = (tmp_path / "state" / "keymaker-credential-diagnostics.json").read_text(
        encoding="utf-8"
    )

    assert diagnostics["secrets_persisted"] is False
    assert "super-secret-value" not in serialized
    assert "<redacted>" in serialized
    assert {item["name"] for item in diagnostics["programs"]} >= {"orca", "molpro"}


def test_notification_preferences_filter_events_without_deleting_history(tmp_path):
    center = NotificationCenter(tmp_path)
    center.configure(
        minimum_severity="warning",
        kinds={"job_failed": False, "session_complete": True},
    )
    suppressed = center.emit(
        kind="job_failed",
        title="failed",
        message="owner failed",
        target_menu="prediction_assignment",
        severity="error",
        dedup_key="failed-1",
    )
    emitted = center.emit(
        kind="session_complete",
        title="complete",
        message="done",
        target_menu="prediction_assignment",
        severity="warning",
        dedup_key="complete-1",
    )

    assert suppressed["suppressed"] is True
    assert emitted.get("suppressed", False) is False
    assert len(center.snapshot()["notifications"]) == 1


def test_reproducibility_package_contains_checksummed_manifest(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "contract.json").write_text(
        '{"schema":"example.v1"}\n', encoding="utf-8"
    )

    result = ReproducibilityPackager(tmp_path).build()

    archive = Path(result["path"])
    assert archive.is_file()
    with zipfile.ZipFile(archive) as handle:
        manifest = json.loads(handle.read("reproducibility-manifest.json"))
        assert "state/contract.json" in handle.namelist()
    assert manifest["secrets_included"] is False
    assert manifest["files"][0]["sha256"]


def test_differential_validation_applies_declared_tolerances(tmp_path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text('{"energy":-100.0,"frequency":[10.0]}\n', encoding="utf-8")
    candidate.write_text(
        '{"energy":-100.0000001,"frequency":[11.0]}\n', encoding="utf-8"
    )

    report = DifferentialValidator().validate(
        baseline,
        candidate,
        absolute_tolerance=1.0e-5,
        relative_tolerance=1.0e-5,
    )

    assert report["valid"] is False
    assert [item["path"] for item in report["failures"]] == ["frequency[0]"]


def test_operator_and_expert_modes_are_persistent_user_choices(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)

    operator = pipeline.set_experience_mode("operator")
    expert = pipeline.set_experience_mode("expert")
    resumed = KeymakerPipeline(tmp_path).snapshot()

    assert operator["presentation"]["experience_mode"] == "operator"
    assert expert["presentation"]["experience_mode"] == "expert"
    assert resumed["presentation"]["experience_mode"] == "expert"
    assert pipeline.decision_ledger.records()[-1]["decision_type"] == "experience_mode"
