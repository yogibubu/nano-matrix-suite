from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import MolecularGeometry
from matrix_core import (
    HostCapabilitySnapshot,
    MachineLimits,
    MatrixEnvironment,
    RemoteMachine,
    build_host_capability_snapshot,
)
from matrix_gui.owner_engines.keymaker_pipeline import (
    KeymakerPipeline,
    MENU_ORDER,
    PIPELINE_SCHEMA,
    keymaker_five_menu_protocol,
)
from matrix_gui.keymaker_governance import (
    DecisionLedger,
    NotificationCenter,
    ResourceScheduler,
    SCHEDULER_SCHEMA,
)
from matrix_gui.keymaker_operations import (
    ArtifactRegistry,
    configured_background_command,
    compare_keymaker_sessions,
    control_background_job,
    export_session_archive,
    import_session_archive,
    migrate_menu_request,
    read_background_job,
    semantic_validate_artifacts,
    step_presentation_policy,
    validate_menu_request,
    validate_graphic_artifact_contract,
    visual_quality_report,
)
from matrix_gui.keymaker_operational_workspace import (
    accessible_graphic_defaults,
    cache_impact,
    diagnose_job,
    estimate_resources,
    provenance_graph,
    session_storyboard,
    validate_property_branch,
)
from matrix_gui.keymaker_session_control import (
    DecisionUndoManager,
    ManifestSigner,
    PropertiesBatchExecutor,
    RemoteNodeMonitor,
    SessionArchiveIndex,
    SessionForkManager,
    SessionMigrator,
    StorageManager,
    unified_viewer_manifest,
)
from matrix_gui.keymaker_tool_runner import _run_perception


def _write_remote_backend_profile(root: Path, machine: str, backend: str) -> None:
    profile = MatrixEnvironment(
        matrix_root=str(root),
        projects_root=str(root / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=8, memory_gb=32.0),
        remote_machines=(
            RemoteMachine(
                machine,
                f"user@{machine}",
                engines=(backend,),
                limits=MachineLimits(processors=32, memory_gb=128.0),
            ),
        ),
    )
    target = root / "state" / "matrix-environment.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile.to_dict()), encoding="utf-8")


def test_artifact_registry_is_content_addressed_and_detects_mutation(tmp_path):
    artifact = tmp_path / "geometry.xyz"
    artifact.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    registry = ArtifactRegistry(tmp_path)

    record = registry.register(
        {"role": "system_geometry", "path": str(artifact)},
        producer="ORACLE",
        tool_version="1.2.3",
    )

    assert record["artifact_id"].startswith("sha256:")
    assert len(record["sha256"]) == 64
    assert registry.validate()["valid"] is True
    artifact.write_text("1\nH moved\nH 0 0 1\n", encoding="utf-8")
    assert registry.validate()["valid"] is False


def test_semantic_validation_rejects_unbound_hessian_and_mixed_geometries(tmp_path):
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text("{}\n", encoding="utf-8")
    second.write_text("{}\n", encoding="utf-8")

    report = semantic_validate_artifacts(
        (
            {"role": "hessian", "path": str(first), "units": "hartree/bohr^2"},
            {
                "role": "energy",
                "path": str(second),
                "units": "hartree",
                "geometry_id": "geometry-b",
            },
        )
    )

    assert report["valid"] is False
    assert any("Hessian" in item["message"] for item in report["issues"])


def test_legacy_menu_request_migrates_to_the_typed_contract():
    legacy = {
        "schema": "matrix.keymaker.menu_request.v1",
        "menu": "perception",
        "owner": "ORACLE",
        "action": "oracle.perceive_and_refine",
        "inputs": [],
        "expected_result": "/tmp/result.json",
    }

    migrated = migrate_menu_request(legacy)
    validation = validate_menu_request(migrated)

    assert migrated["contract_schema"] == "matrix.keymaker.menu_contract.v1"
    assert migrated["migration_history"]
    assert validation["valid"] is True


def test_owner_command_resolution_supports_action_and_menu_configuration():
    action = configured_background_command(
        "prediction_assignment",
        "thermo.conformer_ensemble",
        environment={
            "MATRIX_KEYMAKER_THERMO_CONFORMER_ENSEMBLE_COMMAND": "matrix thermo --ensemble"
        },
    )
    menu = configured_background_command(
        "exploitation",
        "keymaker.l0_l1_pl1_exploitation",
        environment={"MATRIX_KEYMAKER_EXPLOITATION_COMMAND": "matrix link workflow"},
    )

    assert action == ("matrix", "thermo", "--ensemble")
    assert menu == ("matrix", "link", "workflow")


def test_background_job_can_pause_resume_prioritize_and_cancel(tmp_path, monkeypatch):
    status = tmp_path / "background-job.json"
    status.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.background_job.v1",
                "job_id": "job-1",
                "request": str(tmp_path / "request.json"),
                "command": ["tool"],
                "status": "running",
                "pid": 424242,
            }
        ),
        encoding="utf-8",
    )
    signals = []
    monkeypatch.setattr(
        "matrix_gui.keymaker_operations._signal_job",
        lambda pid, requested: signals.append((pid, requested)),
    )
    monkeypatch.setattr("matrix_gui.keymaker_operations._pid_alive", lambda _pid: True)

    paused = control_background_job(status, "pause")
    prioritized = control_background_job(status, "priority", priority=-5)
    resumed = control_background_job(status, "resume")
    cancelled = control_background_job(status, "cancel")

    assert paused["status"] == "paused"
    assert prioritized["priority"] == -5
    assert resumed["status"] == "running"
    assert cancelled["status"] == "cancelled"
    assert [item[0] for item in signals] == [424242, 424242, 424242]


def test_global_scheduler_queues_by_capacity_and_promotes_by_priority(tmp_path):
    profile = MatrixEnvironment(
        matrix_root=str(Path(__file__).resolve().parents[1]),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=4, memory_gb=8.0),
    )
    scheduler = ResourceScheduler(tmp_path, profile=profile)

    first = scheduler.submit(
        menu="exploitation",
        request_path="/work/first.json",
        command=("tool", "first"),
        cpu_cores=2,
        memory_gb=4,
    )
    scheduler.mark_running(first["schedule_id"], "job-first")
    second = scheduler.submit(
        menu="prediction_assignment",
        request_path="/work/second.json",
        command=("tool", "second"),
        cpu_cores=2,
        memory_gb=4,
        priority=10,
    )

    assert first["status"] == "allocated"
    assert second["status"] == "queued"
    promoted = scheduler.synchronize({"exploitation": {"status": "complete"}})
    assert promoted[0]["request_path"] == "/work/second.json"
    assert scheduler.snapshot()["allocations"][-1]["target"] == "local"


def test_global_scheduler_routes_heavy_auto_work_to_configured_remote(tmp_path):
    root = Path(__file__).resolve().parents[1]
    profile = MatrixEnvironment(
        matrix_root=str(root),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(
            processors=8,
            memory_gb=32.0,
            max_concurrent_jobs=2,
        ),
        remote_machines=(
            RemoteMachine(
                "compute-node",
                "compute.example",
                limits=MachineLimits(
                    processors=64,
                    memory_gb=256.0,
                    max_concurrent_jobs=4,
                ),
            ),
        ),
    )
    local = build_host_capability_snapshot(profile)
    remote = HostCapabilitySnapshot(
        name="compute-node",
        kind="remote",
        host="compute.example",
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version=local.python_version,
        python_abi=local.python_abi,
        matrix_commit=local.matrix_commit,
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=(),
        native_backends=(),
        limits=MachineLimits(
            processors=64,
            memory_gb=256.0,
            max_concurrent_jobs=4,
        ),
    )
    scheduler = ResourceScheduler(tmp_path, profile=profile, host_snapshots=(remote,))

    scheduled = scheduler.submit(
        menu="exploitation",
        request_path="/work/heavy.json",
        command=("matrix", "run"),
        cpu_cores=4,
        memory_gb=8,
        estimated_walltime_seconds=1800.0,
    )

    assert scheduled["status"] == "allocated"
    assert scheduled["target"] == "compute-node"
    assert scheduled["routing"]["workload_class"] == "heavy"


def test_scheduler_reads_remote_monitor_snapshots_with_profile_metadata(tmp_path):
    root = Path(__file__).resolve().parents[1]
    profile = MatrixEnvironment(
        matrix_root=str(root),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=8, memory_gb=32.0),
        remote_machines=(
            RemoteMachine(
                "MAC-STUDIO",
                "mac-studio.example.invalid",
                limits=MachineLimits(processors=32, memory_gb=512.0),
            ),
        ),
    )
    local = build_host_capability_snapshot(profile)
    remote = HostCapabilitySnapshot(
        name="MAC-STUDIO",
        kind="remote",
        host="mac-studio.example.invalid",
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        reachable=True,
        operating_system=local.operating_system,
        architecture=local.architecture,
        python_version=local.python_version,
        python_abi=local.python_abi,
        matrix_commit=local.matrix_commit,
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=("gdv",),
        native_backends=(),
        limits=MachineLimits(processors=32, memory_gb=512.0),
    ).to_dict()
    remote["profile_contract"] = {"name": "MAC-STUDIO", "host": "mac-studio.example.invalid"}
    state = tmp_path / "state"
    state.mkdir()
    (state / "keymaker-remotes.json").write_text(
        json.dumps({"schema": "matrix.keymaker.remote_nodes.v2", "nodes": [remote]}),
        encoding="utf-8",
    )

    scheduler = ResourceScheduler(tmp_path, profile=profile)
    scheduled = scheduler.submit(
        menu="exploitation",
        request_path="/work/mac.json",
        command=("matrix", "run"),
        cpu_cores=2,
        memory_gb=8,
        required_programs=("gdv",),
        execution_preference="remote",
        required_target="MAC-STUDIO",
    )

    assert scheduled["status"] == "allocated"
    assert scheduled["target"] == "MAC-STUDIO"


def test_scheduler_migrates_v1_records_to_qualified_request_fields(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    path = state / "keymaker-scheduler.json"
    path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.resource_scheduler.v1",
                "targets": [],
                "queue": [
                    {
                        "schedule_id": "old",
                        "menu": "prediction_assignment",
                        "request_path": "/work/old.json",
                        "command": ["tool"],
                        "cpu_cores": 1,
                        "memory_gb": 1.0,
                        "priority": 0,
                        "status": "queued",
                        "submitted_at_utc": "2026-08-02T12:00:00+00:00",
                    }
                ],
                "allocations": [],
            }
        ),
        encoding="utf-8",
    )
    scheduler = ResourceScheduler(
        tmp_path,
        profile=MatrixEnvironment(
            matrix_root=str(Path(__file__).resolve().parents[1]),
            projects_root=str(tmp_path / "projects"),
            programs=(),
            local_limits=MachineLimits(),
        ),
    )

    payload = scheduler.snapshot()

    assert payload["schema"] == SCHEDULER_SCHEMA
    assert payload["queue"][0]["required_packages"] == []
    assert payload["queue"][0]["gpu_count"] == 0


def test_scheduler_routes_by_qualified_package_capability_and_program(tmp_path):
    profile = MatrixEnvironment(
        matrix_root=str(Path(__file__).resolve().parents[1]),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=4, memory_gb=16.0),
        remote_machines=(
            RemoteMachine(
                "ORACLE",
                "oracle",
                expected_operating_system="linux",
                expected_architecture="x86_64",
                expected_python_abi="cpython-311",
                limits=MachineLimits(processors=32, memory_gb=128.0),
                engines=("et", "cfour"),
            ),
            RemoteMachine(
                "MAC-STUDIO",
                "mac-studio",
                expected_operating_system="macos",
                expected_architecture="arm64",
                expected_python_abi="cpython-312",
                limits=MachineLimits(processors=12, memory_gb=64.0),
                engines=("g16",),
            ),
        ),
    )
    local = build_host_capability_snapshot(profile)
    observed = datetime.now(timezone.utc).isoformat()
    oracle = HostCapabilitySnapshot(
        name="ORACLE",
        kind="remote",
        host="oracle",
        observed_at_utc=observed,
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version="3.11.15",
        python_abi="cpython-311",
        matrix_commit=local.matrix_commit,
        dirty_files=0,
        packages=("matrix-et",),
        capabilities=("QM_PROVIDER_ET",),
        programs=("et",),
        native_backends=(),
        limits=MachineLimits(processors=32, memory_gb=128.0),
    )
    mac_studio = HostCapabilitySnapshot(
        name="MAC-STUDIO",
        kind="remote",
        host="mac-studio",
        observed_at_utc=observed,
        reachable=True,
        operating_system="macos",
        architecture="arm64",
        python_version="3.12.13",
        python_abi="cpython-312",
        matrix_commit=local.matrix_commit,
        dirty_files=0,
        packages=("matrix-gaussian",),
        capabilities=("QM_PROVIDER_GAUSSIAN",),
        programs=("g16",),
        native_backends=(),
        limits=MachineLimits(processors=12, memory_gb=64.0),
    )
    scheduler = ResourceScheduler(
        tmp_path,
        profile=profile,
        host_snapshots=(oracle, mac_studio),
    )

    scheduled = scheduler.submit(
        menu="prediction_assignment",
        request_path="/work/et.json",
        command=("matrix", "et", "run"),
        cpu_cores=16,
        memory_gb=48.0,
        required_packages=("matrix-et",),
        required_capabilities=("QM_PROVIDER_ET",),
        required_programs=("et",),
        required_systems=("linux",),
        execution_preference="remote",
    )

    assert len(scheduler.snapshot()["targets"]) == 3
    oracle_target = next(
        item for item in scheduler.snapshot()["targets"] if item["name"] == "ORACLE"
    )
    assert oracle_target["qualified_against_python_abi"] == "cpython-311"
    assert scheduled["status"] == "allocated"
    assert scheduled["target"] == "ORACLE"


def test_scheduler_rejects_remote_snapshot_from_a_different_commit(tmp_path, monkeypatch):
    from dataclasses import replace
    from matrix_gui import keymaker_governance

    root = Path(__file__).resolve().parents[1]
    profile = MatrixEnvironment(
        matrix_root=str(root),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=4, memory_gb=16.0),
        remote_machines=(
            RemoteMachine(
                "ORACLE",
                "oracle",
                limits=MachineLimits(processors=32, memory_gb=128.0),
            ),
        ),
    )
    local = replace(build_host_capability_snapshot(profile), matrix_commit="local-test-commit")
    monkeypatch.setattr(keymaker_governance, "build_host_capability_snapshot", lambda _: local)
    oracle = HostCapabilitySnapshot(
        name="ORACLE",
        kind="remote",
        host="oracle",
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version=local.python_version,
        python_abi=local.python_abi,
        matrix_commit="different-commit",
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=(),
        native_backends=(),
        limits=MachineLimits(processors=32, memory_gb=128.0),
    )
    scheduler = ResourceScheduler(tmp_path, profile=profile, host_snapshots=(oracle,))

    target = next(item for item in scheduler.snapshot()["targets"] if item["name"] == "ORACLE")
    scheduled = scheduler.submit(
        menu="perception",
        request_path="/work/oracle.json",
        command=("oracle",),
        cpu_cores=1,
        memory_gb=1.0,
        execution_preference="remote",
    )

    assert not target["qualified"]
    assert any("expected" in issue for issue in target["qualification_issues"])
    assert scheduled["status"] == "queued"


def test_keymaker_infers_registered_owner_packages():
    requirements = KeymakerPipeline._execution_requirements(
        {
            "owner": "SENTINEL/MIFUNE + CYPHER",
            "options": {"required_capabilities": ["ENSEMBLE_CLUSTERING"]},
        }
    )

    assert requirements["packages"] == [
        "matrix-cypher",
        "matrix-mifune",
        "matrix-sentinel",
    ]
    assert requirements["capabilities"] == ["ENSEMBLE_CLUSTERING"]


def test_keymaker_infers_qm_program_requirements_from_the_shared_request():
    requirements = KeymakerPipeline._execution_requirements(
        {
            "menu": "exploitation",
            "owner": "KEYMAKER exploitation",
            "options": {
                "qm_program": "PySCF",
                "required_programs": ["xTB"],
                "generate_normal_modes_first": True,
                "normal_mode_reference_program": "GDV",
            },
        }
    )

    assert requirements["programs"] == ["gdv", "pyscf", "xtb"]


def test_pipeline_remote_allocation_launches_the_ssh_monitor(tmp_path, monkeypatch):
    pipeline = KeymakerPipeline(tmp_path)
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_request.v1",
                "expected_result": str(tmp_path / "result.json"),
            }
        ),
        encoding="utf-8",
    )
    target = {
        "name": "ORACLE",
        "kind": "remote",
        "host": "oracle",
        "remote_root": "~/MATRIX",
        "qualified": True,
    }

    class Scheduler:
        def __init__(self):
            self.running = None

        def snapshot(self):
            return {"targets": [target]}

        def mark_running(self, schedule_id, job_id):
            self.running = (schedule_id, job_id)

    scheduler = Scheduler()
    pipeline.scheduler = scheduler
    observed = {}

    def fake_launch(path, command, *, authorization=None):
        observed["path"] = path
        observed["command"] = tuple(command)
        observed["authorization"] = authorization
        return {"job_id": "job-remote", "status": "running"}

    monkeypatch.setattr(
        "matrix_gui.owner_engines.keymaker_pipeline.launch_background_job", fake_launch
    )

    job = pipeline._launch_scheduled(
        {
            "schedule_id": "schedule-1",
            "request_path": str(request),
            "target": "ORACLE",
            "command": ["matrix", "et", "run"],
        }
    )

    assert job["job_id"] == "job-remote"
    assert observed["command"][1:3] == (
        "-m",
        "matrix_gui.keymaker_remote_execution",
    )
    assert scheduler.running == ("schedule-1", "job-remote")
    assert json.loads(request.read_text(encoding="utf-8"))["execution_target"]["name"] == "ORACLE"


def test_notifications_are_deduplicated_and_non_modal(tmp_path):
    center = NotificationCenter(tmp_path)
    first = center.emit(
        kind="decision_required",
        title="Choice required",
        message="Select medoids",
        target_menu="exploration",
        severity="attention",
        dedup_key="checkpoint:1",
    )
    repeated = center.emit(
        kind="decision_required",
        title="Choice required",
        message="Select medoids",
        target_menu="exploration",
        severity="attention",
        dedup_key="checkpoint:1",
    )
    acknowledged = center.acknowledge(first["notification_id"])

    assert repeated["notification_id"] == first["notification_id"]
    assert len(center.snapshot()["notifications"]) == 1
    assert acknowledged["read"] is True


def test_decision_history_is_hash_chained_and_detects_tampering(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.append(
        decision_type="medoid_selection",
        selection=["m1"],
        rationale="representative",
    )
    ledger.append(
        decision_type="seed_reduction",
        selection=["m1"],
        rationale="inside energy window",
    )

    assert ledger.verify()["valid"] is True
    records = ledger.records()
    records[0]["rationale"] = "tampered"
    ledger.path.write_text(
        "\n".join(json.dumps(item) for item in records) + "\n",
        encoding="utf-8",
    )
    assert ledger.verify()["valid"] is False


def test_visual_first_policy_and_sonic_soft_stiff_gate(tmp_path):
    geometry = tmp_path / "geometry.xyz"
    sonic = tmp_path / "sonic.json"
    geometry.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    sonic.write_text('{"coordinates":["q1","q2"]}\n', encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.register_existing_input("exploration", role="system_geometry", path=str(geometry))
    blocked = pipeline.register_existing_input(
        "exploration", role="sonic_coordinates", path=str(sonic)
    )

    assert step_presentation_policy()["style"] == "visual_first"
    assert blocked["menus"]["exploration"]["readiness"]["ready"] is False
    assert "soft/hard" in blocked["menus"]["exploration"]["readiness"]["missing"][0]

    ready = pipeline.classify_sonic_coordinates(
        [
            {"label": "q1", "classification": "soft", "rationale": "torsion"},
            {"label": "q2", "classification": "stiff", "rationale": "stretch"},
        ]
    )

    assert ready["menus"]["exploration"]["readiness"]["ready"] is True
    assert ready["presentation"]["sonic_classification"]["status"] == "confirmed"


def test_keymaker_partitions_hard_dihedrals_into_independent_ga_basins(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.classify_sonic_coordinates(
        [
            {"label": "D-soft", "classification": "soft", "rationale": "low curvature torsion"},
            {
                "label": "D-hard",
                "classification": "hard",
                "rationale": "separate conformational basins",
            },
            {
                "label": "D-hard-2",
                "classification": "hard",
                "rationale": "separate conformational basins",
            },
        ]
    )
    snapshot = pipeline.configure_exploration(
        soft_coordinates=[{"label": "D-soft"}],
        hard_coordinates=[
            {"label": "D-hard", "values": [-60, 180]},
            {"label": "D-hard-2", "values": [60, 180]},
        ],
    )
    plan = snapshot["presentation"]["exploration_plan"]
    assert plan["owner"] == "KEYMAKER"
    assert plan["basin_count"] == 4
    assert plan["repetitions_per_basin"] == 3
    assert plan["run_count"] == 12
    assert len(plan["runs"]) == 12
    assert {item["repetition"] for item in plan["runs"]} == {1, 2, 3}
    assert all(run["active_soft_dihedrals"] == ["D-soft"] for run in plan["runs"])
    assert {tuple(run["fixed_hard_dihedrals"].values()) for run in plan["runs"]} == {
        (-60.0, 60.0),
        (-60.0, 180.0),
        (180.0, 60.0),
        (180.0, 180.0),
    }
    assert plan["postprocessing"]["owner"] == "CYPHER"


def test_keymaker_uses_generic_zero_one_eighty_hard_basin_defaults(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.classify_sonic_coordinates(
        [
            {"label": "phi-soft", "classification": "soft"},
            {"label": "psi-hard", "classification": "hard"},
        ]
    )
    plan = pipeline.configure_exploration(
        soft_coordinates=[{"label": "phi-soft"}],
        hard_coordinates=[{"label": "psi-hard"}],
    )["presentation"]["exploration_plan"]
    assert plan["default_hard_basin_values_degrees"] == [0.0, 180.0]
    assert plan["basin_count"] == 2


def test_keymaker_screens_all_glycine_medoids_as_fixed_l0_targets(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    medoids = [
        {
            "id": f"glycine-medoid-{index}",
            "cluster": index,
            "sample_index": index,
            "coordinates_angstrom": [[0.0, 0.0, 0.0]],
        }
        for index in range(1, 8)
    ]
    prepared = pipeline.prepare_medoid_l0_targets(medoids, energy_window_kcal_mol=5.0)
    assert len(prepared["presentation"]["medoid_l0_screening"]["targets"]) == 7
    results = [
        {"id": f"glycine-medoid-{index}", "energy_hartree": -100.0 + (index - 1) * 0.001}
        for index in range(1, 8)
    ]
    screened = pipeline.register_medoid_l0_results(results)
    screening = screened["presentation"]["medoid_l0_screening"]
    assert screening["status"] == "complete"
    assert len(screening["exploitation_targets"]) == 7
    assert all(item["geometry_policy"] == "FIXED" for item in screening["targets"])
    assert screening["targets"][0]["energy_kcal_mol_relative"] == 0.0


def test_decision_checkpoint_blocks_next_step_until_resolved(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    created = pipeline.create_decision_checkpoint(
        checkpoint_type="medoid_selection",
        menu="exploration",
        prompt="Select medoids",
        choices=[{"artifact_id": "m1"}, {"artifact_id": "m2"}],
        blocks=["exploitation"],
    )
    checkpoint = created["operations"]["checkpoints"]["checkpoints"][0]

    assert any(
        "medoid_selection" in item
        for item in created["menus"]["exploitation"]["readiness"]["missing"]
    )
    resolved = pipeline.resolve_decision_checkpoint(
        checkpoint["checkpoint_id"],
        selection=["m1"],
        rationale="lowest-energy representative",
    )

    assert resolved["operations"]["checkpoints"]["checkpoints"][0]["status"] == "resolved"
    assert resolved["operations"]["decision_history"][0]["rationale"] == (
        "lowest-energy representative"
    )


def test_cypher_medoid_visual_is_automatically_available(tmp_path):
    image = tmp_path / "medoid.png"
    image.write_bytes(b"PNG-test-placeholder")
    pipeline = KeymakerPipeline(tmp_path)

    snapshot = pipeline.record_artifacts(
        "exploration",
        outputs=[{"role": "medoid_image", "path": str(image)}],
        status="complete",
    )

    assert snapshot["operations"]["automatic_views_available"][0]["label"] == "CYPHER medoid"


def test_standard_graphic_contract_is_shared_by_every_tool(tmp_path):
    image = tmp_path / "spectrum.png"
    image.write_bytes(b"png")
    valid = validate_graphic_artifact_contract(
        {
            "graphic_schema": "matrix.keymaker.graphic_artifact.v1",
            "role": "spectrum_plot",
            "path": str(image),
            "title": "IR spectrum",
            "caption": "",
            "producer": "MATRIX ROVIB",
            "source_artifact_ids": ["sha256:frequencies"],
            "axes": [
                {"label": "wavenumber", "unit": "cm-1"},
                {"label": "intensity", "unit": "relative"},
            ],
            "uncertainty_encoding": "band",
        }
    )
    invalid = validate_graphic_artifact_contract({"role": "spectrum_plot", "path": str(image)})

    assert valid["valid"] is True
    assert invalid["valid"] is False
    assert "producer" in invalid["missing"]


def test_v2_structure_graphic_contract_binds_scientific_context(tmp_path):
    image = tmp_path / "structure.svg"
    image.write_text("<svg />", encoding="utf-8")
    valid = validate_graphic_artifact_contract(
        {
            "graphic_schema": "matrix.keymaker.graphic_artifact.v2",
            "role": "structure_figure",
            "path": str(image),
            "title": "Reference structure",
            "producer": "SWITCH",
            "source_artifact_ids": ["sha256:geometry"],
            "molecular_context": {
                "geometry_id": "geometry:water:l0",
                "charge": 0,
                "multiplicity": 1,
                "stereochemistry": "fully-specified",
                "geometry_level": "L0",
            },
        }
    )
    invalid = validate_graphic_artifact_contract(
        {
            "graphic_schema": "matrix.keymaker.graphic_artifact.v2",
            "role": "structure_figure",
            "path": str(image),
            "title": "Reference structure",
            "producer": "SWITCH",
            "source_artifact_ids": ["sha256:geometry"],
        }
    )

    assert valid["valid"] is True
    assert "molecular_context object" in invalid["missing"]


def test_graphic_contract_accepts_scientific_annotations(tmp_path):
    image = tmp_path / "annotated.svg"
    image.write_text("<svg />", encoding="utf-8")
    result = validate_graphic_artifact_contract(
        {
            "graphic_schema": "matrix.keymaker.graphic_artifact.v2",
            "role": "symmetry_overlay",
            "path": str(image),
            "title": "Symmetry and CM5",
            "producer": "ORACLE/APOC",
            "source_artifact_ids": ["sha256:geometry", "sha256:apoc"],
            "molecular_context": {
                "geometry_id": "geometry:water:l0",
                "charge": 0,
                "multiplicity": 1,
                "stereochemistry": "none-declared",
                "geometry_level": "L0",
            },
            "annotations": [
                {"kind": "symmetry", "label": "C2v", "color": "#174B67"},
                {
                    "kind": "cm5",
                    "label": "O charge",
                    "atom_indices": [0],
                    "value": -0.8,
                    "unit": "e",
                },
            ],
        }
    )

    assert result["valid"] is True


def test_visual_quality_detects_missing_units_duplicates_and_bad_images(tmp_path):
    image = tmp_path / "plot.png"
    image.write_bytes(b"not-a-real-png")
    common = {
        "graphic_schema": "matrix.keymaker.graphic_artifact.v1",
        "role": "spectrum_plot",
        "path": str(image),
        "title": "Spectrum",
        "producer": "ROVIB",
        "source_artifact_ids": ["source"],
        "axes": [{"label": "x", "unit": ""}, {"label": "y", "unit": ""}],
    }

    report = visual_quality_report([common, {**common, "role": "population_plot"}])

    assert report["valid"] is False
    assert report["error_count"] >= 2
    assert any("axes" in item["message"] for item in report["issues"])
    assert any("unreadable" in item["message"] for item in report["issues"])


def test_visual_quality_checks_svg_and_pdf_signatures(tmp_path):
    svg = tmp_path / "bad.svg"
    pdf = tmp_path / "bad.pdf"
    svg.write_text("not svg", encoding="utf-8")
    pdf.write_bytes(b"not pdf")
    base = {
        "graphic_schema": "matrix.keymaker.graphic_artifact.v1",
        "path": str(svg),
        "title": "visual",
        "producer": "test",
        "source_artifact_ids": ["source"],
    }
    report = visual_quality_report(
        [
            {**base, "role": "spectrum_plot", "axes": [{"unit": "x"}, {"unit": "y"}]},
            {
                **base,
                "role": "spectrum_plot",
                "path": str(pdf),
                "axes": [{"unit": "x"}, {"unit": "y"}],
            },
        ]
    )

    assert report["valid"] is False
    assert any("SVG" in item["message"] or "PDF" in item["message"] for item in report["issues"])


def test_two_sessions_compare_matching_and_changed_artifacts(tmp_path):
    roots = (tmp_path / "first", tmp_path / "second")
    for root in roots:
        root.mkdir()
        geometry = root / "geometry.xyz"
        geometry.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
        KeymakerPipeline(root).prepare_input(
            source_type="XYZ",
            source=str(geometry),
            molecule_count=1,
            open_in_avogadro=False,
        )
    first_energy = roots[0] / "energy.json"
    second_energy = roots[1] / "energy.json"
    first_energy.write_text('{"energy":-1.0}\n', encoding="utf-8")
    second_energy.write_text('{"energy":-1.1}\n', encoding="utf-8")
    common_files = (roots[0] / "common.json", roots[1] / "common.json")
    for common in common_files:
        common.write_text('{"method":"L1"}\n', encoding="utf-8")
    KeymakerPipeline(roots[0]).record_artifacts(
        "prediction_assignment",
        outputs=[
            {"role": "energy_result", "path": str(first_energy)},
            {"role": "method_record", "path": str(common_files[0])},
        ],
        status="complete",
    )
    KeymakerPipeline(roots[1]).record_artifacts(
        "prediction_assignment",
        outputs=[
            {"role": "energy_result", "path": str(second_energy)},
            {"role": "method_record", "path": str(common_files[1])},
        ],
        status="complete",
    )

    comparison = compare_keymaker_sessions(*roots)

    assert comparison["summary"]["identical"] >= 1
    assert (
        next(item for item in comparison["artifacts"] if item["role"] == "energy_result")["status"]
        == "changed"
    )


def test_session_archive_roundtrip_is_self_contained_and_verified(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    geometry = source / "geometry.xyz"
    geometry.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    KeymakerPipeline(source).prepare_input(
        source_type="XYZ",
        source=str(geometry),
        molecule_count=1,
        open_in_avogadro=False,
    )
    archive = export_session_archive(source, tmp_path / "session.zip")

    imported = import_session_archive(archive, tmp_path / "imported")
    restored = KeymakerPipeline(imported["root"]).snapshot()
    artifact = restored["operations"]["artifact_registry"]["artifacts"][0]

    assert imported["verified"] is True
    assert imported["artifact_count"] >= 1
    assert Path(artifact["path"]).is_file()
    assert str(artifact["path"]).startswith(str(tmp_path / "imported"))


def test_presentation_mode_is_persistent_and_reversible(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)

    enabled = pipeline.set_presentation_mode(True)
    restored = KeymakerPipeline(tmp_path).snapshot()
    disabled = KeymakerPipeline(tmp_path).set_presentation_mode(False)

    assert enabled["presentation"]["mode"] == "presentation"
    assert restored["presentation"]["mode"] == "presentation"
    assert disabled["presentation"]["mode"] == "interactive"


def test_five_menu_protocol_is_independent_and_sequential():
    protocol = keymaker_five_menu_protocol()

    assert protocol["menu_order"] == list(MENU_ORDER)
    assert protocol["independent_entry"] is True
    assert protocol["sequential_handoff"] is True
    assert set(protocol["menus"]) == set(MENU_ORDER)


def test_properties_cover_rotational_morpheus_wmsrot_and_other_branches():
    branches = keymaker_five_menu_protocol()["menus"]["prediction_assignment"]["branches"]

    assert set(branches) == {
        "rotational",
        "wms_rot",
        "morpheus",
        "vibrational",
        "thermodynamics",
        "kinetics",
        "electronic_uv_vis",
        "zaff_force_field",
    }
    assert branches["rotational"]["equilibrium_geometry"] == "PL1"
    assert branches["rotational"]["vibrational_corrections"] == "L0 anharmonic"
    assert branches["wms_rot"]["owner"] == "MATRIX ROVIB · WMS-Rot"
    assert "assigned rotational line list" in branches["wms_rot"]["products"]
    assert branches["morpheus"]["owner"] == "MORPHEUS"
    assert any(
        "leave-one-out final validation" in operation
        for operation in branches["morpheus"]["operations"]
    )
    assert branches["vibrational"]["owner"] == "MATRIX ROVIB"
    assert branches["thermodynamics"]["owner"] == "MATRIX THERMO"
    assert branches["electronic_uv_vis"]["owner"].startswith("MATRIX ET")
    assert any(
        "exactly one imaginary mode" in requirement
        for requirement in branches["kinetics"]["requires"]
    )
    assert branches["zaff_force_field"]["owner"] == "ARCHITECT"
    assert branches["kinetics"]["owners"]["transition_state_search_and_irc"] == "LINK"
    assert "versioned ZAFF force field" in branches["zaff_force_field"]["products"]
    assert "independent validation report" in branches["zaff_force_field"]["products"]


def test_morpheus_and_wmsrot_requests_route_to_the_owning_tools(tmp_path):
    geometry = tmp_path / "minimum.xyz"
    geometry.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    observations = tmp_path / "isotopologues.toml"
    observations.write_text("[molecule]\nname = 'test'\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "session")
    pipeline.register_existing_input(
        "prediction_assignment", role="validated_minimum", path=str(geometry)
    )

    with pytest.raises(ValueError, match="isotopologue_observations"):
        pipeline.prepare_menu_request("prediction_assignment", options={"branch": "morpheus"})

    pipeline.register_existing_input(
        "prediction_assignment",
        role="isotopologue_observations",
        path=str(observations),
    )
    morpheus = pipeline.prepare_menu_request(
        "prediction_assignment", options={"branch": "morpheus"}
    )
    request = json.loads(
        Path(morpheus["menus"]["prediction_assignment"]["request_path"]).read_text(encoding="utf-8")
    )
    assert request["owner"] == "MORPHEUS"
    assert request["action"] == "morpheus.fit_semiexperimental_geometry"
    assert request["execution_policy"]["background_required"] is True

    wmsrot = pipeline.prepare_menu_request("prediction_assignment", options={"branch": "wms_rot"})
    request = json.loads(
        Path(wmsrot["menus"]["prediction_assignment"]["request_path"]).read_text(encoding="utf-8")
    )
    assert request["owner"] == "MATRIX ROVIB · WMS-Rot"
    assert request["action"] == "rovib.wmsrot_simulate_and_render"
    assert request["execution_policy"]["background_required"] is True


def test_contextual_property_form_validates_branch_and_estimates_resources(tmp_path):
    geometry = tmp_path / "minimum.xyz"
    geometry.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    artifact = {"role": "validated_minimum", "path": str(geometry)}

    invalid = validate_property_branch(
        "wms_rot",
        artifacts=[artifact],
        options={"frequency_min_mhz": 200, "frequency_max_mhz": 100},
    )
    valid = validate_property_branch(
        "wms_rot",
        artifacts=[artifact],
        options={"frequency_min_mhz": 100, "frequency_max_mhz": 200},
    )
    estimate = estimate_resources("rovib.wmsrot_simulate_and_render", input_count=1)

    assert invalid["valid"] is False
    assert "frequency_max_mhz > frequency_min_mhz" in invalid["missing"]
    assert valid["valid"] is True
    assert estimate["advisory_only"] is True
    assert estimate["walltime_minutes"] > 0


def test_morpheus_handoff_builds_wmsrot_input_and_decision(tmp_path):
    geometry = tmp_path / "semiexperimental.xyz"
    geometry.write_text("1\nMORPHEUS\nH 0 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "session")
    state = pipeline.record_artifacts(
        "prediction_assignment",
        outputs=[
            {
                "role": "semiexperimental_geometry",
                "path": str(geometry),
            }
        ],
        status="complete",
    )
    artifact_id = state["menus"]["prediction_assignment"]["outputs"][0]["artifact_id"]

    promoted = pipeline.promote_morpheus_to_wmsrot(artifact_id)

    assert promoted["presentation"]["morpheus_wmsrot_handoff"]["status"] == "accepted"
    assert any(
        item["role"] == "semiexperimental_geometry"
        for item in promoted["menus"]["prediction_assignment"]["inputs"]
    )
    assert promoted["operations"]["decision_history"][-1]["decision_type"] == (
        "morpheus_wmsrot_handoff"
    )


def test_provenance_cache_diagnostics_and_storyboard_are_visual_contracts(tmp_path):
    figure = tmp_path / "figure.svg"
    figure.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
    artifacts = [
        {
            "artifact_id": "a",
            "role": "structure_figure",
            "path": str(figure),
            "producer": "ORACLE",
            "dependencies": [],
        },
        {
            "artifact_id": "b",
            "role": "spectrum_plot",
            "path": str(figure),
            "producer": "WMS-Rot",
            "dependencies": ["a"],
        },
    ]
    graph = provenance_graph(artifacts)
    impact = cache_impact(
        {
            "fp-a": {"dependency_ids": ["a"], "option_keys": ["temperature_k"]},
            "fp-b": {"dependency_ids": ["b"], "option_keys": ["state_count"]},
        },
        changed_artifact_ids=["a"],
    )
    diagnostic = diagnose_job(
        {"job_id": "j1", "status": "failed", "request": "request.json"},
        log_text="SCF failed to converge after maximum iterations",
    )
    storyboard = session_storyboard(
        {"prediction_assignment": {"status": "complete", "message": "done"}},
        artifacts,
    )

    assert any(edge["kind"] == "depends_on" for edge in graph["edges"])
    assert [item["fingerprint"] for item in impact["invalidated"]] == ["fp-a"]
    assert diagnostic["category"] == "convergence"
    assert storyboard["frames"][0]["visuals"]


def test_properties_batch_presets_and_accessible_graphics(tmp_path):
    geometry = tmp_path / "minimum.xyz"
    geometry.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    observations = tmp_path / "isotopologues.toml"
    observations.write_text("[molecule]\nname='test'\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "session")
    pipeline.register_existing_input(
        "prediction_assignment", role="validated_minimum", path=str(geometry)
    )
    pipeline.register_existing_input(
        "prediction_assignment",
        role="isotopologue_observations",
        path=str(observations),
    )

    batch = pipeline.prepare_properties_batch(
        ["rotational", "morpheus"],
        shared_options={"final_validation": True},
    )
    saved = pipeline.save_operational_preset(
        "microwave",
        branch="wms_rot",
        options={"frequency_max_mhz": 500000},
    )
    defaults = accessible_graphic_defaults()

    request_path = Path(batch["presentation"]["properties_batch"]["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["execution_policy"]["reuse_shared_artifacts"] is True
    assert request["branches"] == ["rotational", "morpheus"]
    assert saved["operations"]["presets"]["presets"][0]["name"] == "microwave"
    assert defaults["palette"] == "okabe-ito"
    assert defaults["require_alt_text"] is True


def test_properties_batch_executes_children_sequentially_in_background(tmp_path):
    shared = tmp_path / "minimum.xyz"
    shared.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    request_path = batch_dir / "request.json"
    request_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.properties_batch.v1",
                "shared_inputs": [{"role": "validated_minimum", "path": str(shared)}],
                "shared_options": {},
                "children": [
                    {"branch": "rotational", "owner": "ROVIB", "action": "rovib.rot"},
                    {"branch": "thermodynamics", "owner": "THERMO", "action": "thermo.run"},
                ],
            }
        ),
        encoding="utf-8",
    )
    executor = PropertiesBatchExecutor(tmp_path)
    registered = executor.register(request_path)
    script = (
        "import json,os,pathlib;"
        "r=json.load(open(os.environ['MATRIX_KEYMAKER_REQUEST']));"
        "pathlib.Path(r['expected_result']).write_text("
        "json.dumps({'schema':'matrix.keymaker.menu_result.v1','menu':'properties',"
        "'status':'complete','outputs':[]}),encoding='utf-8');"
        "print('MATRIX_PROGRESS 1/1 complete')"
    )

    launched = executor.launch(
        registered["batch_id"],
        commands={
            "rotational": (sys.executable, "-c", script),
            "thermodynamics": (sys.executable, "-c", script),
        },
        max_parallel=1,
    )
    assert sum(child["status"] == "running" for child in launched["children"]) == 1
    deadline = time.monotonic() + 30.0
    while True:
        state = executor.snapshot()
        batch = state["batches"][0]
        if batch["status"] == "complete" or time.monotonic() >= deadline:
            break
        time.sleep(0.03)
    assert batch["status"] == "complete"
    assert {child["status"] for child in batch["children"]} == {"complete"}


def test_session_fork_copies_state_and_indexes_destination(tmp_path):
    source = tmp_path / "source"
    (source / "state").mkdir(parents=True)
    (source / "state" / "keymaker-five-menu.json").write_text(
        json.dumps({"schema": PIPELINE_SCHEMA}),
        encoding="utf-8",
    )
    destination = tmp_path / "fork"

    result = SessionForkManager(source).fork(
        destination,
        checkpoint_id="checkpoint-1",
        label="variant A",
    )
    index = SessionArchiveIndex(source)
    indexed = index.add(destination, label="variant A", metadata={"molecule": "water"})

    assert result["checkpoint_id"] == "checkpoint-1"
    assert (destination / "state" / "keymaker-five-menu.json").is_file()
    assert index.search("water")["results"][0]["session_id"] == indexed["session_id"]


def test_decision_undo_and_redo_preserve_append_only_ledger(tmp_path):
    ledger = DecisionLedger(tmp_path)
    original = ledger.append(
        decision_type="test_choice",
        selection={"value": 1},
        rationale="initial",
    )
    manager = DecisionUndoManager(tmp_path, ledger)

    undone = manager.undo(original["decision_id"])
    redone = manager.redo()

    assert original["decision_id"] in undone["undone"]
    assert original["decision_id"] not in redone["undone"]
    assert [item["decision_type"] for item in ledger.records()] == [
        "test_choice",
        "decision_undo",
        "decision_redo",
    ]
    assert ledger.verify()["valid"] is True


def test_session_migration_creates_backup_and_completes_missing_state(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    path = state_dir / "keymaker-five-menu.json"
    path.write_text(json.dumps({"schema": "legacy.keymaker.v0"}), encoding="utf-8")
    migrator = SessionMigrator(tmp_path)

    report = migrator.migrate()
    migrated = json.loads(path.read_text(encoding="utf-8"))

    assert report["migrated"] is True
    assert Path(report["backup_path"]).is_file()
    assert migrated["schema"] == PIPELINE_SCHEMA
    assert set(migrated["menus"]) == set(MENU_ORDER)


def test_pipeline_reads_legacy_properties_menu_as_prediction_assignment(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    legacy_menu = {
        "status": "complete",
        "inputs": [],
        "outputs": [{"role": "spectrum_plot", "path": "spectrum.png"}],
        "message": "legacy result",
        "readiness": {},
        "request_path": "",
        "result_path": "",
        "attempts": 1,
    }
    menus = {
        name: {
            "status": "not_started",
            "inputs": [],
            "outputs": [],
            "message": "",
            "readiness": {},
            "request_path": "",
            "result_path": "",
            "attempts": 0,
        }
        for name in MENU_ORDER[:-1]
    }
    menus["properties"] = legacy_menu
    (state_dir / "keymaker-five-menu.json").write_text(
        json.dumps(
            {
                "schema": PIPELINE_SCHEMA,
                "active_menu": "properties",
                "menus": menus,
                "species": [],
                "seed_funnel": {},
                "presentation": {},
            }
        ),
        encoding="utf-8",
    )

    restored = KeymakerPipeline(tmp_path).snapshot()

    assert restored["active_menu"] == "prediction_assignment"
    assert "properties" not in restored["menus"]
    assert restored["menus"]["prediction_assignment"]["status"] == "complete"
    assert restored["menus"]["prediction_assignment"]["message"] == "legacy result"


def test_storage_cleanup_is_confirmed_and_recoverable(tmp_path):
    (tmp_path / "keep.xyz").write_text("essential", encoding="utf-8")
    log = tmp_path / "background-job.log"
    log.write_text("regenerable", encoding="utf-8")
    manager = StorageManager(tmp_path)
    report = manager.report(quota_gb=0.1)

    with pytest.raises(ValueError, match="confirmation token"):
        manager.cleanup("wrong", quota_gb=0.1)
    cleaned = manager.cleanup(report["confirmation_token"], quota_gb=0.1)

    assert (tmp_path / "keep.xyz").is_file()
    assert not log.exists()
    assert cleaned["recoverable"] is True
    assert Path(cleaned["moved"][0]["to"]).is_file()


def test_remote_dashboard_parses_read_only_probe(monkeypatch, tmp_path):
    observed = []

    def fake_probe(machine):
        observed.append(machine)
        return HostCapabilitySnapshot(
            name=machine.name,
            kind="remote",
            host=machine.host,
            observed_at_utc="2026-08-02T12:00:00+00:00",
            reachable=True,
            operating_system="macos" if machine.name == "MAC-STUDIO" else "linux",
            architecture="arm64" if machine.name == "MAC-STUDIO" else "x86_64",
            python_version="3.13.5",
            python_abi="cpython-313",
            matrix_commit="abc1234",
            dirty_files=2,
            packages=("matrix-core",),
            capabilities=("WORKSPACE_MANAGEMENT",),
            programs=(),
            native_backends=(),
            limits=MachineLimits(processors=16, memory_gb=64.0),
        )

    monkeypatch.setattr(
        "matrix_gui.keymaker_session_control.probe_remote_host_capabilities",
        fake_probe,
    )
    monitor = RemoteNodeMonitor(
        tmp_path,
        profile=MatrixEnvironment(
            matrix_root=str(tmp_path),
            projects_root=str(tmp_path / "projects"),
            programs=(),
            local_limits=MachineLimits(),
            remote_machines=(
                RemoteMachine("MAC-STUDIO", "mac"),
                RemoteMachine("ORACLE", "oracle"),
            ),
        ),
    )

    payload = monitor.refresh()

    assert len(payload["nodes"]) == 2
    assert all(item["reachable"] for item in payload["nodes"])
    assert payload["nodes"][0]["limits"]["processors"] == 16
    assert payload["nodes"][0]["architecture"] == "arm64"
    assert payload["nodes"][0]["dirty_files"] == 2
    assert [machine.host for machine in observed] == ["mac", "oracle"]


def test_manifest_signature_detects_tampering(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"value": 1}\n', encoding="utf-8")
    signer = ManifestSigner(tmp_path)

    signed = signer.sign(manifest)
    assert signer.verify(manifest, signed["signature_path"])["valid"] is True
    manifest.write_text('{"value": 2}\n', encoding="utf-8")
    assert signer.verify(manifest, signed["signature_path"])["valid"] is False


def test_profile_signature_detects_contract_drift(tmp_path):
    signer = ManifestSigner(tmp_path)
    contract = {"name": "ORACLE", "qm_root": "~/MATRIX", "engines": ["psi4"]}
    signed = signer.sign_profile_contract(contract)
    assert signer.verify_profile_contract(signed)["valid"] is True
    signed["profile"]["qm_root"] = "~/matrix"
    assert signer.verify_profile_contract(signed)["valid"] is False


def test_unified_viewer_classifies_scientific_artifacts():
    manifest = unified_viewer_manifest(
        [
            {"artifact_id": "g", "role": "validated_minimum", "path": "g.xyz"},
            {"artifact_id": "m", "role": "normal_mode", "path": "mode.json"},
            {"artifact_id": "s", "role": "spectrum_plot", "path": "spectrum.svg"},
            {"artifact_id": "r", "role": "reaction_profile", "path": "reaction.svg"},
        ]
    )

    assert [item["category"] for item in manifest["views"]] == [
        "structure",
        "normal_mode",
        "spectrum",
        "reaction",
    ]


def test_pipeline_persists_independent_menu_artifacts(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.record_artifacts(
        "prediction_assignment",
        inputs=[{"role": "PL1 geometry", "path": "pl1.xyz"}],
        outputs=[{"role": "UV-Vis spectrum", "path": "uv-vis.csv"}],
        status="complete",
    )

    restored = KeymakerPipeline(tmp_path).snapshot()

    assert restored["active_menu"] == "input"
    assert restored["menus"]["prediction_assignment"]["status"] == "complete"
    assert restored["menus"]["prediction_assignment"]["outputs"][0]["path"] == "uv-vis.csv"


def test_input_accepts_xyz_and_records_molecule_count(tmp_path):
    xyz = tmp_path / "water-dimer.xyz"
    xyz.write_text(
        "6\nwater dimer\nO 0 0 0\nH 0 0 1\nH 1 0 0\nO 3 0 0\nH 3 0 1\nH 4 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)

    state = pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=2,
        geometry_level="L1",
        open_in_avogadro=False,
    )

    geometry = state["menus"]["input"]["outputs"][0]
    assert geometry["molecule_count"] == 2
    assert geometry["geometry_level"] == "L1"
    assert Path(geometry["path"]).is_file()


def test_good_input_geometry_skips_lcb26_and_matrix_gfn2(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nvalidated water\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.24\n",
        encoding="utf-8",
    )

    state = KeymakerPipeline(tmp_path / "session").prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        geometry_quality="GOOD",
        open_in_avogadro=False,
    )

    outputs = state["menus"]["input"]["outputs"]
    geometry = next(item for item in outputs if item["role"] == "system_geometry")
    provenance = next(item for item in outputs if item["role"] == "initialization_provenance")
    payload = json.loads(Path(provenance["path"]).read_text(encoding="utf-8"))
    assert geometry["geometry_quality"] == "good"
    assert provenance["route"] == "provided_good"
    assert payload["lcb25_skipped"] is True
    assert payload["lcb26_skipped"] is True
    assert payload["matrix_gfn2_skipped"] is True
    assert payload["oracle_deferred"] is True


def test_declared_bad_input_uses_cartesian_matrix_gfn2_before_oracle(tmp_path, monkeypatch):
    xyz = tmp_path / "rough.xyz"
    xyz.write_text("2\nrough ion\nH 0 0 0\nH 0 0 0.90\n", encoding="utf-8")
    calls = []

    def fake_preoptimization(source_xyz, *, output_xyz, charge, multiplicity):
        calls.append((Path(source_xyz), Path(output_xyz), charge, multiplicity))
        return {
            "route": "matrix_gfn2_cartesian",
            "summary_path": str(tmp_path / "optimizer_summary.json"),
            "attempts": [
                {
                    "route": "matrix_gfn2_cartesian",
                    "status": "completed",
                    "message": "",
                }
            ],
            "topology_fixed": False,
        }

    monkeypatch.setattr(
        KeymakerPipeline,
        "_preoptimize_cartesian_geometry",
        staticmethod(fake_preoptimization),
    )
    state = KeymakerPipeline(tmp_path / "session").prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        geometry_quality="requires_preoptimization",
        charge=-1,
        multiplicity=2,
        open_in_avogadro=False,
    )

    provenance = next(
        item
        for item in state["menus"]["input"]["outputs"]
        if item["role"] == "initialization_provenance"
    )
    payload = json.loads(Path(provenance["path"]).read_text(encoding="utf-8"))
    assert len(calls) == 1
    assert calls[0][2:] == (-1, 2)
    assert provenance["route"] == "matrix_gfn2_cartesian"
    assert payload["matrix_gfn2_skipped"] is False
    assert payload["oracle_deferred"] is False
    assert payload["sonic_deferred"] is True
    assert payload["sonic_topology_reusable"] is True
    assert Path(payload["sonic_oracle_topology"]).is_file()


@pytest.mark.parametrize(
    ("program", "source_kind"),
    (
        ("Gaussian", "gaussian"),
        ("Molpro", "molpro"),
        ("MRCC", "mrcc"),
        ("ORCA", "orca"),
        ("PySCF", "pyscf"),
        ("XTB", "xtb"),
        ("eT", "et"),
    ),
)
def test_qm_output_selection_uses_the_matching_matrix_parser(
    tmp_path, monkeypatch, program, source_kind
):
    output = tmp_path / f"{source_kind}.out"
    output.write_text("program output\n", encoding="utf-8")
    selected = []

    def fake_reader(path, kind):
        selected.append((Path(path), kind))
        return MolecularGeometry(
            atoms=("H", "H"),
            coordinates_angstrom=np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]]),
            source_format=f"{kind}_output",
            source_path=Path(path),
        )

    monkeypatch.setattr(
        "matrix_gui.owner_engines.keymaker_pipeline.read_geometry_with_kind",
        fake_reader,
    )

    KeymakerPipeline(tmp_path / "session").prepare_input(
        source_type="QM_OUTPUT",
        source=str(output),
        program=program,
        molecule_count=1,
        open_in_avogadro=False,
    )

    assert selected == [(output.resolve(), source_kind)]


def test_new_input_invalidates_all_downstream_results(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.record_artifacts(
        "perception",
        outputs=[{"role": "oracle_report", "path": str(xyz)}],
        status="complete",
    )
    pipeline.record_artifacts(
        "exploitation",
        outputs=[{"role": "optimized_geometry", "path": str(xyz)}],
        status="complete",
    )

    state = pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )

    for name in MENU_ORDER[1:]:
        assert state["menus"][name]["status"] == "not_started"
        assert state["menus"][name]["outputs"] == []
        assert state["menus"][name]["request_path"] == ""
        assert state["menus"][name]["result_path"] == ""


def test_multispecies_input_requires_counts_charge_and_multiplicity(tmp_path):
    xyz = tmp_path / "complex.xyz"
    xyz.write_text(
        "4\ncomplex\nO 0 0 0\nH 0 0 1\nH 1 0 0\nNa 3 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)

    state = pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=2,
        species=[
            {"label": "water", "count": 1, "charge": 0, "multiplicity": 1},
            {"label": "sodium", "count": 1, "charge": 1, "multiplicity": 1},
        ],
        open_in_avogadro=False,
    )

    assert [item["label"] for item in state["species"]] == ["water", "sodium"]
    assert state["menus"]["input"]["readiness"]["ready"] is True
    with pytest.raises(ValueError, match="sum of species counts"):
        pipeline.prepare_input(
            source_type="XYZ",
            source=str(xyz),
            molecule_count=3,
            species=[{"label": "water", "count": 1, "multiplicity": 1}],
            open_in_avogadro=False,
        )


def test_readiness_and_versioned_restartable_menu_requests(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    assert pipeline.snapshot()["menus"]["perception"]["readiness"]["ready"] is False
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )

    first = pipeline.prepare_menu_request("perception")
    first_path = Path(first["menus"]["perception"]["request_path"])
    second = pipeline.prepare_menu_request("perception")
    second_path = Path(second["menus"]["perception"]["request_path"])
    second_payload = json.loads(second_path.read_text(encoding="utf-8"))

    assert first_path.is_file() and second_path.is_file()
    assert first_path != second_path
    assert second_payload["attempt"] == 2
    assert second_payload["restart_of"] == str(first_path)
    assert second_payload["owner"] == "ORACLE"


def test_perception_stages_oracle_before_smith(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )
    oracle_report = tmp_path / "oracle.json"
    oracle_report.write_text(
        json.dumps({"geometry": {"projection_status": "NOT_REQUIRED_EXACT_SYMMETRY"}}),
        encoding="utf-8",
    )
    pipeline.record_artifacts(
        "perception",
        outputs=[
            {"role": "oracle_geometry", "path": str(xyz)},
            {"role": "oracle_report", "path": str(oracle_report)},
        ],
        status="complete",
    )

    state = pipeline.prepare_menu_request(
        "perception",
        options={"phase": "smith", "symmetrize_sonic": True},
    )
    payload = json.loads(
        Path(state["menus"]["perception"]["request_path"]).read_text(encoding="utf-8")
    )

    assert payload["owner"] == "SMITH"
    assert payload["action"] == "smith.build_sonic"
    assert payload["dag"]["nodes"][0]["owner"] == "SMITH"
    assert any(item["role"] == "oracle_geometry" for item in payload["inputs"])


def test_perception_blocks_smith_until_cartesian_symmetry_is_resolved(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
    report = tmp_path / "oracle.json"
    report.write_text(
        json.dumps({"geometry": {"projection_status": "AWAITING_USER_CONFIRMATION"}}),
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ", source=str(xyz), molecule_count=1, open_in_avogadro=False
    )
    pipeline.record_artifacts(
        "perception",
        outputs=[
            {"role": "oracle_geometry", "path": str(xyz)},
            {"role": "oracle_report", "path": str(report)},
        ],
        status="complete",
    )

    with pytest.raises(ValueError, match="Cartesian symmetry decision"):
        pipeline.prepare_menu_request(
            "perception", options={"phase": "smith", "symmetrize_sonic": True}
        )


def test_later_menu_can_start_from_an_existing_artifact(tmp_path):
    minimum = tmp_path / "minimum.xyz"
    minimum.write_text(
        "3\nminimum\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)

    state = pipeline.register_existing_input(
        "prediction_assignment",
        role="validated_minimum",
        path=str(minimum),
    )
    request = pipeline.prepare_menu_request(
        "prediction_assignment",
        options={"branch": "thermodynamics"},
    )

    assert state["menus"]["prediction_assignment"]["readiness"]["ready"] is True
    payload = json.loads(
        Path(request["menus"]["prediction_assignment"]["request_path"]).read_text(encoding="utf-8")
    )
    assert payload["options"]["branch"] == "thermodynamics"
    assert payload["action"] == "thermo.conformer_ensemble"
    with pytest.raises(FileNotFoundError):
        pipeline.register_existing_input(
            "prediction_assignment",
            role="validated_minimum",
            path=str(tmp_path / "missing.xyz"),
        )


def test_menu_result_requires_real_artifacts(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )
    state = pipeline.prepare_menu_request("perception")
    result_path = Path(state["menus"]["perception"]["result_path"])
    definitive = result_path.parent / "definitive.xyz"
    definitive.write_text(xyz.read_text(encoding="utf-8"), encoding="utf-8")
    result_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_result.v1",
                "menu": "perception",
                "status": "complete",
                "outputs": [{"role": "definitive_geometry", "path": str(definitive)}],
            }
        ),
        encoding="utf-8",
    )

    completed = pipeline.refresh_menu_result("perception")

    assert completed["menus"]["perception"]["status"] == "complete"
    assert completed["menus"]["exploration"]["readiness"]["ready"] is True


def test_oracle_result_can_wait_for_cartesian_symmetry_decision(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ", source=str(xyz), molecule_count=1, open_in_avogadro=False
    )
    state = pipeline.prepare_menu_request(
        "perception", options={"phase": "oracle", "cartesian_symmetry_decision": "inspect"}
    )
    result_path = Path(state["menus"]["perception"]["result_path"])
    result_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_result.v1",
                "menu": "perception",
                "status": "blocked",
                "message": "ORACLE awaits the Cartesian symmetry decision",
                "outputs": [{"role": "oracle_geometry", "path": str(xyz)}],
            }
        ),
        encoding="utf-8",
    )

    blocked = pipeline.refresh_menu_result("perception")

    assert blocked["menus"]["perception"]["status"] == "blocked"
    assert blocked["menus"]["perception"]["outputs"][0]["role"] == "oracle_geometry"


def test_keymaker_oracle_decision_then_smith_end_to_end(tmp_path):
    source = (
        Path(__file__).resolve().parents[1]
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "quasi_symmetric_water.xyz"
    )

    def run_phase(name, inputs, options):
        run_dir = tmp_path / name
        run_dir.mkdir()
        result = run_dir / "result.json"
        request = run_dir / "request.json"
        request.write_text(
            json.dumps(
                {
                    "menu": "perception",
                    "inputs": inputs,
                    "options": options,
                    "expected_result": str(result),
                }
            ),
            encoding="utf-8",
        )
        assert _run_perception(request) == 0
        return json.loads(result.read_text(encoding="utf-8"))

    original_input = [{"role": "system_geometry", "path": str(source), "source_type": "XYZ"}]
    inspected = run_phase(
        "inspect",
        original_input,
        {"phase": "oracle", "cartesian_symmetry_decision": "inspect"},
    )
    assert inspected["status"] == "blocked"

    accepted = run_phase(
        "retain",
        original_input,
        {"phase": "oracle", "cartesian_symmetry_decision": "retain"},
    )
    assert accepted["status"] == "complete"
    accepted_outputs = accepted["outputs"]
    report_path = Path(
        next(item["path"] for item in accepted_outputs if item["role"] == "oracle_report")
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["geometry"]["proposed_point_group"] == "C2v"
    assert report["geometry"]["point_group"] == "Cs"

    smith = run_phase(
        "smith",
        accepted_outputs,
        {"phase": "smith", "symmetrize_sonic": True},
    )
    assert smith["status"] == "complete"
    assert any(item["role"] == "sonic_diagnostics" for item in smith["outputs"])


def test_request_contains_contract_dag_dry_run_and_stable_cache_key(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )

    first = pipeline.prepare_menu_request("exploitation")
    first_payload = json.loads(
        Path(first["menus"]["exploitation"]["request_path"]).read_text(encoding="utf-8")
    )
    second = pipeline.prepare_menu_request("exploitation")
    second_payload = json.loads(
        Path(second["menus"]["exploitation"]["request_path"]).read_text(encoding="utf-8")
    )

    assert first_payload["contract_schema"] == "matrix.keymaker.menu_contract.v1"
    assert first_payload["dry_run"]["ready"] is True
    assert first_payload["execution_policy"]["background_required"] is True
    assert all(node["execution_mode"] == "background" for node in first_payload["dag"]["nodes"])
    assert first_payload["fingerprint"] == second_payload["fingerprint"]


def test_exploitation_routes_gfn2_xtb_alias_to_resident_matrix_gfn2(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    _write_remote_backend_profile(tmp_path, "mac-studio", "xtb")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )

    prepared = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "program": "XTB",
            "qm_program": "XTB",
            "optimizer": "link",
            "xtb_model": "GFN-xTB",
            "execution_target": "mac-studio",
            "cpu_cores": 6,
            "memory_gb": 24,
        },
    )

    outputs = prepared["menus"]["exploitation"]["outputs"]
    qm_input = next(item for item in outputs if item["role"] == "qm_input")
    launch_spec = next(item for item in outputs if item["role"] == "qm_launch_spec")
    assert Path(qm_input["path"]).read_text(encoding="utf-8").startswith("3\n")
    specification = json.loads(Path(launch_spec["path"]).read_text(encoding="utf-8"))
    assert specification["program"] == "matrix-gfn2"
    assert specification["optimizer"] == "link"
    assert specification["xtb_model"] == ""
    assert specification["xtb_route"] == ""
    assert specification["execution_target"] == "mac-studio"
    assert specification["cpu_cores"] == 6
    assert specification["memory_gb"] == 24


def test_native_xtb_requests_one_hessian_only_after_optimization(tmp_path, monkeypatch, capsys):
    from matrix_gui.keymaker_exploitation import run_exploitation
    import matrix_xtb

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    result_path = tmp_path / "result.json"
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps(
            {
                "inputs": [{"role": "system_geometry", "path": str(xyz)}],
                "species": [{"charge": 0, "multiplicity": 1}],
                "options": {
                    "program": "XTB",
                    "qm_program": "XTB",
                    "optimizer": "native",
                    "xtb_model": "GFN-FF",
                    "request_hessian": True,
                    "cpu_cores": 2,
                    "memory_gb": 4,
                },
                "expected_result": str(result_path),
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_run(workdir, *, input_path, extra_args=(), **_kwargs):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        arguments = tuple(extra_args)
        calls.append((Path(input_path), arguments))
        output = workdir / "xtb.out"
        output.write_text(
            "*** GEOMETRY OPTIMIZATION CONVERGED AFTER 7 ITERATIONS ***\n"
            "normal termination of xtb\n",
            encoding="utf-8",
        )
        if "--opt" in arguments:
            (workdir / "xtbopt.xyz").write_text(xyz.read_text(encoding="utf-8"), encoding="utf-8")
        if "--hess" in arguments:
            (workdir / "hessian").write_text("$hessian\n", encoding="utf-8")
        return SimpleNamespace(success=True, output_path=output, message="complete")

    monkeypatch.setattr(matrix_xtb, "run_xtb_job", fake_run)

    assert run_exploitation(request_path) == 0
    assert len(calls) == 2
    assert "--opt" in calls[0][1]
    assert "--hess" not in calls[0][1]
    assert calls[1][0].name == "xtb.xyz"
    assert "--hess" in calls[1][1]
    assert "--opt" not in calls[1][1]
    progress = capsys.readouterr().out
    assert "Computing one final Hessian on optimized geometry" in progress
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert [item["role"] for item in result["outputs"]].count("final_hessian") == 1
    assert result["message"] == "Native QM-program optimization completed in 7 steps."


def test_native_gdv_opt_freq_exposes_the_log_as_the_analytic_hessian(
    tmp_path, monkeypatch
):
    from matrix_gui.keymaker_exploitation import run_exploitation
    import matrix_gaussian

    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
    result_path = tmp_path / "result.json"
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps({
            "inputs": [{"role": "system_geometry", "path": str(xyz)}],
            "species": [{"charge": 0, "multiplicity": 1}],
            "options": {
                "program": "gdv",
                "qm_program": "gdv",
                "optimizer": "native",
                "route": "#p MP2/def2TZVP Freq",
                "request_hessian": True,
                "cpu_cores": 2,
                "memory_gb": 4,
            },
            "expected_result": str(result_path),
        }),
        encoding="utf-8",
    )

    def fake_run(workdir, *, input_path, **_kwargs):
        log = Path(workdir) / "gauin.log"
        log.write_text("Normal termination of Gaussian\n", encoding="utf-8")
        return SimpleNamespace(success=True, log_path=log, message="complete")

    monkeypatch.setattr(matrix_gaussian, "run_gaussian_job", fake_run)
    monkeypatch.setattr(
        matrix_gaussian,
        "summarize_gaussian_log",
        lambda _path: SimpleNamespace(optimization_steps=2),
    )
    assert run_exploitation(request_path) == 0
    result = json.loads(result_path.read_text(encoding="utf-8"))
    roles = [item["role"] for item in result["outputs"]]
    assert roles.count("qm_output") == 1
    assert roles.count("final_hessian") == 1
    assert result["outputs"][0]["path"] == result["outputs"][1]["path"]


def test_exploitation_prepares_real_et_input_with_selected_resources(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    _write_remote_backend_profile(tmp_path, "oracle-linux", "et")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )

    prepared = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "program": "eT",
            "qm_program": "eT",
            "optimizer": "link",
            "execution_target": "oracle-linux",
            "cpu_cores": 8,
            "memory_gb": 32,
        },
    )

    outputs = prepared["menus"]["exploitation"]["outputs"]
    qm_input = next(item for item in outputs if item["role"] == "qm_input")
    launch_spec = next(item for item in outputs if item["role"] == "qm_launch_spec")
    input_text = Path(qm_input["path"]).read_text(encoding="utf-8")
    specification = json.loads(Path(launch_spec["path"]).read_text(encoding="utf-8"))
    assert "available: 32" in input_text
    assert "basis: cc-pVDZ" in input_text
    assert specification["program"] == "et"
    assert specification["execution_target"] == "oracle-linux"
    assert specification["cpu_cores"] == 8
    assert specification["memory_gb"] == 32


def test_long_menu_job_runs_in_background_and_persists_progress(tmp_path):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "request = json.loads(Path(os.environ['MATRIX_KEYMAKER_REQUEST']).read_text())\n"
        "print('MATRIX_PROGRESS ' + json.dumps({'current': 1, 'total': 2, 'detail': 'L0'}), flush=True)\n"
        "output = Path(request['expected_result']).with_name('minimum.xyz')\n"
        "output.write_text('1\\nH\\nH 0 0 0\\n')\n"
        "Path(request['expected_result']).write_text(json.dumps({'schema': 'matrix.keymaker.menu_result.v1', 'menu': request['menu'], 'status': 'complete', 'outputs': [{'role': 'validated_minimum', 'path': str(output)}]}))\n"
        "print('MATRIX_PROGRESS ' + json.dumps({'current': 2, 'total': 2, 'detail': 'done'}), flush=True)\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path)
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin

    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    pipeline.register_existing_input(
        "exploitation",
        role="system_geometry",
        path=xyzin,
    )
    pipeline.prepare_menu_request("exploitation")

    staged = pipeline.launch_menu_background("exploitation", command=(sys.executable, str(worker)))
    assert staged["menus"]["exploitation"]["status"] == "awaiting_authorization"
    assert not (
        Path(staged["menus"]["exploitation"]["request_path"]).parent / "background-job.json"
    ).exists()
    pending = staged["presentation"]["pending_calculation_launches"]["exploitation"]
    launched = pipeline.launch_menu_background(
        "exploitation",
        command=(sys.executable, str(worker)),
        approved_plan_sha256=pending["plan_sha256"],
    )
    job_path = (
        Path(launched["menus"]["exploitation"]["request_path"]).parent / "background-job.json"
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        job = read_background_job(job_path)
        if job["status"] in {"complete", "failed", "interrupted"}:
            break
        time.sleep(0.05)
    else:
        pytest.fail("background KEYMAKER job did not finish")

    assert job["status"] == "complete"
    assert job["progress_current"] == 2
    assert job["progress_total"] == 2
    completed = pipeline.refresh_menu_result("exploitation")
    assert completed["menus"]["exploitation"]["status"] == "complete"
    assert completed["operations"]["jobs"]["exploitation"]["heartbeat_at_utc"]


def test_completed_result_is_cached_and_final_manifest_is_auditable(tmp_path):
    xyz = tmp_path / "minimum.xyz"
    xyz.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.register_existing_input(
        "prediction_assignment", role="validated_minimum", path=str(xyz)
    )
    state = pipeline.prepare_menu_request(
        "prediction_assignment", options={"branch": "thermodynamics"}
    )
    result_path = Path(state["menus"]["prediction_assignment"]["result_path"])
    thermo = result_path.with_name("thermo.json")
    thermo.write_text('{"temperature_K":298.15}\n', encoding="utf-8")
    result_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_result.v1",
                "menu": "prediction_assignment",
                "status": "complete",
                "outputs": [
                    {
                        "role": "thermodynamic_properties",
                        "path": str(thermo),
                        "units": "SI",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pipeline.refresh_menu_result("prediction_assignment")
    cached = pipeline.prepare_menu_request(
        "prediction_assignment", options={"branch": "thermodynamics"}
    )
    manifested = pipeline.write_properties_manifest()

    assert cached["menus"]["prediction_assignment"]["status"] == "complete"
    assert "cache" in cached["menus"]["prediction_assignment"]["message"].lower()
    final = next(
        item
        for item in manifested["menus"]["prediction_assignment"]["outputs"]
        if item["role"] == "final_manifest"
    )
    payload = json.loads(Path(final["path"]).read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.keymaker.final_manifest.v1"
    assert payload["complete_provenance"] is True


def test_requested_session_report_is_delivered_as_latex_and_pdf(tmp_path):
    geometry = tmp_path / "minimum.xyz"
    geometry.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(geometry),
        molecule_count=1,
        open_in_avogadro=False,
    )

    with pytest.raises(ValueError, match="approvazione finale"):
        pipeline.write_session_results_report()
    checkpoint = next(
        item
        for item in pipeline.snapshot()["operations"]["checkpoints"]["checkpoints"]
        if item["checkpoint_type"] == "final_results_approval"
    )
    pipeline.resolve_decision_checkpoint(
        checkpoint["checkpoint_id"],
        selection="approved",
        rationale="principal results reviewed",
    )
    snapshot = pipeline.write_session_results_report()
    reports = {
        item["format"]: Path(item["path"])
        for item in snapshot["menus"]["prediction_assignment"]["outputs"]
        if str(item["role"]).startswith("session_report_")
    }

    assert reports["latex"].is_file()
    assert "\\section{Principal results}" in reports["latex"].read_text(encoding="utf-8")
    assert reports["pdf"].read_bytes().startswith(b"%PDF")


def test_seed_funnel_tracks_thresholds_and_explicit_exclusions(tmp_path):
    pipeline = KeymakerPipeline(tmp_path)
    configured = pipeline.configure_seed_funnel(
        [{"id": "a", "path": "a.xyz"}, {"id": "b", "path": "b.xyz"}],
        energy_window_kcal_mol=3.5,
        equivalence_rmsd_angstrom=0.08,
        imaginary_frequency_cutoff_cm1=-12.0,
    )
    updated = pipeline.update_seed_funnel(
        "harmonic_minimum",
        [
            {"id": "a", "decision": "retained", "minimum_frequency_cm1": 18.0},
            {
                "id": "b",
                "decision": "excluded",
                "reason": "imaginary frequency below cutoff",
                "minimum_frequency_cm1": -41.0,
            },
        ],
    )

    assert configured["seed_funnel"]["thresholds"]["energy_window_kcal_mol"] == 3.5
    assert updated["seed_funnel"]["counts"]["excluded"] == 1
    excluded = next(item for item in updated["seed_funnel"]["records"] if item["id"] == "b")
    assert excluded["reason"] == "imaginary frequency below cutoff"
    with pytest.raises(ValueError, match="explicit reason"):
        pipeline.update_seed_funnel(
            "unique_minimum",
            [{"id": "a", "decision": "excluded"}],
        )
