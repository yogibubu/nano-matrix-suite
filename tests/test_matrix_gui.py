from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import matrix_gui

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationLaunchError,
    CalculationResources,
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    ProvenanceLedger,
    RemoteMachine,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    build_workflow_plan,
    ensure_workspace,
    read_workflow_plan,
    write_workflow_plan,
    write_calculation_authorization_bundle,
)
from matrix_core.entrypoints import matrix_command
from matrix_gui import (
    apoc_analyze_action,
    architect_build_action,
    architect_inspect_action,
    architect_library_action,
    architect_surface_fit_action,
    fragments_assemble_action,
    fragments_contract_action,
    JobRequest,
    JobStatus,
    MatrixJobRunner,
    ToolAction,
    WorkflowCoordinator,
    capability_coverage_report,
    estimate_qm_resources,
    runtime_capabilities_from_environment,
    matrix_tool_window,
    matrix_tool_windows,
    workflow_tool_window_key,
    open_matrix_project,
    inspect_oracle,
    inspect_smith,
    link_mock_action,
    link_optimize_action,
    lock_spectral_fit_action,
    lock_lam_rotation_action,
    lock_qm_seed_action,
    lock_predict_action,
    lock_fields_action,
    lock_rovibronic_action,
    lock_variational_rovibronic_action,
    lock_effective_fit_action,
    morpheus_fit_action,
    oracle_import_action,
    oracle_complete_report_action,
    oracle_refine_l1_action,
    oracle_reanalyze_action,
    oracle_remote_qm_monitor_action,
    oracle_smiles_import_action,
    rotational_analysis_action,
    rotational_spectrum_action,
    rovibrational_dos_action,
    single_reaction_kinetics_action,
    smith_build_action,
    smith_gaussian_input_action,
    smith_motions_action,
    sentinel_cycle_action,
    trinity_gf_action,
    trinity_vpt2_vci_action,
    thermochemistry_action,
    vibrational_dos_action,
    vibrational_spectrum_action,
)
from matrix_gui.app import build_parser
from matrix_gui.app import run as run_matrix_gui
from matrix_gui.molecule_viewer import (
    avogadro_command,
    clean_xyz_for_avogadro,
    molecule_png,
    smiles_from_xyzin,
)
from matrix_gui.owner_engines.motion_data import (
    load_cartesian_normal_mode_collection,
    load_sonic_hessian_normal_mode_collection,
    load_sonic_motion_collection,
)
from matrix_gui.remote_link import RemoteLinkError, run_remote_link_optimization
from matrix_gui.dashboards import apoc_dashboard, architect_dashboard, sentinel_dashboard


def _matrix_args(command: tuple[str, ...]) -> tuple[str, ...]:
    prefix = matrix_command()
    assert command[: len(prefix)] == prefix
    return command[len(prefix) :]


def _authorize_remote_link(monkeypatch, tmp_path, source, *, host="oracle"):
    plan = build_calculation_launch_plan(
        backend="LINK/test",
        host=host,
        input_path=source,
        command=("python3", "-m", "matrix_gui.remote_link", str(source)),
        resources=CalculationResources(1, 2, 4.0),
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "link-calculation-authorization.json",
        plan,
        authorization,
    )
    monkeypatch.setenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle))


def test_matrix_gui_public_facade_is_complete_and_unique():
    assert len(matrix_gui.__all__) == len(set(matrix_gui.__all__))
    assert all(hasattr(matrix_gui, name) for name in matrix_gui.__all__)
    assert {
        "AdaptiveRuntimeEstimator",
        "GlobalPreflight",
        "RemoteTransferManager",
        "RING_RECONSTRUCTION_SCHEMA",
        "RingReconstructionWorkflow",
    } <= set(matrix_gui.__all__)


def test_matrix_gui_help_is_available_without_importing_qt():
    help_text = build_parser().format_help()

    assert "MATRIX desktop shell" in help_text
    assert "ORACLE" in help_text


def test_matrix_gui_registry_has_one_canonical_window_per_scientific_tool():
    specs = matrix_tool_windows()

    assert tuple(spec.key for spec in specs) == (
        "oracle",
        "apoc",
        "fragments",
        "smith",
        "architect",
        "link",
        "sentinel",
        "morpheus",
        "trinity",
        "rotational_spectroscopy",
        "vibrational_spectroscopy",
        "bane",
        "thermochemistry_kinetics",
    )
    assert matrix_tool_window("gicforge").key == "smith"
    assert matrix_tool_window("sefit").key == "morpheus"
    assert matrix_tool_window("gf").key == "trinity"
    assert matrix_tool_window("zaff").key == "architect"
    assert matrix_tool_window("rotational").key == "rotational_spectroscopy"
    assert matrix_tool_window("vibspec").key == "vibrational_spectroscopy"
    assert matrix_tool_window("thermo").key == "thermochemistry_kinetics"
    assert matrix_tool_window("link").owned_sections == ("LINK",)
    assert matrix_tool_window("link").compatibility_sections == ()
    assert matrix_tool_window("link").compatibility_commands == ()

    canonical_owners = {section: spec.key for spec in specs for section in spec.owned_sections}
    assert len(canonical_owners) == sum(len(spec.owned_sections) for spec in specs)
    assert canonical_owners["SYMMETRY"] == "oracle"
    assert canonical_owners["PRIMITIVES"] == "oracle"
    assert canonical_owners["ACCURACY_LADDER_REFINEMENT"] == "oracle"
    assert "PIC_FORCE_FIELD" not in canonical_owners
    assert canonical_owners["GIC"] == "smith"
    assert canonical_owners["ZAFF_FORCE_FIELD"] == "architect"
    assert canonical_owners["PROPERTY_SURFACE"] == "architect"
    assert matrix_tool_window("architect").compatibility_sections == ("PIC_FORCE_FIELD",)
    assert canonical_owners["GF_PED"] == "trinity"
    assert canonical_owners["ROTATIONAL_SPECTRUM"] == "rotational_spectroscopy"
    assert canonical_owners["VIBRATIONAL_SPECTRUM"] == "vibrational_spectroscopy"
    assert canonical_owners["THERMO"] == "thermochemistry_kinetics"
    assert canonical_owners["KINETICS"] == "bane"
    for spec in specs:
        logo = Path(matrix_gui.__file__).resolve().parent / "assets" / f"{spec.key}.png"
        assert logo.is_file()
        assert logo.read_bytes().startswith(b"\x89PNG")
    matrix_logo = Path(matrix_gui.__file__).resolve().parent / "assets" / "matrix.png"
    assert matrix_logo.read_bytes().startswith(b"\x89PNG")


def test_every_keymaker_workflow_step_routes_to_a_scientific_panel():
    from matrix_core import workflow_recipes

    routed = {
        step.tool: workflow_tool_window_key(step.tool)
        for recipe in workflow_recipes()
        for step in recipe.steps
    }

    assert routed
    assert routed["apoc"] == "apoc"
    assert routed["fragments"] == "fragments"
    assert routed["sentinel"] == "sentinel"
    assert routed["qm_adapters"] == "oracle"
    assert all(matrix_tool_window(key) for key in routed.values())


def test_matrix_gui_project_reads_xyzin_sections_and_tool_readiness(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "1\nproject\nH 0 0 0\n#BASIC\nSCHEMA=oracle.xyz.basic.v1\n"
        "#SYMMETRY\nSCHEMA=oracle.xyz.symmetry.v1\n#TOPOLOGY\nSCHEMA=oracle.xyz.topology.v1\n"
        "#SYNTHONS\nSCHEMA=oracle.xyz.synthons.v1\n",
        encoding="utf-8",
    )

    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    assert project.xyzin == xyzin.resolve()
    assert project.sections == ("BASIC", "SYMMETRY", "TOPOLOGY", "SYNTHONS")
    assert project.ready("smith")
    assert not project.ready("link")
    assert project.missing_sections("link") == ("GIC",)
    assert project.workspace.runs.is_dir()
    assert project.workspace.logs.is_dir()


def test_matrix_gui_job_runner_writes_log_and_shared_manifest(tmp_path):
    workspace = ensure_workspace(tmp_path / "workspace")
    runner = MatrixJobRunner(max_workers=1)
    request = JobRequest(
        tool="smith",
        command=(sys.executable, "-c", "print('SMITH GUI JOB OK')"),
        workspace=workspace,
        cwd=tmp_path,
        parameters={"profile": "test"},
    )

    queued = runner.submit(request)
    finished = runner.wait(queued.job_id, timeout=20.0)
    runner.shutdown()

    assert finished.status == JobStatus.COMPLETE
    assert finished.returncode == 0
    assert finished.log_path.read_text(encoding="utf-8").strip() == "SMITH GUI JOB OK"
    manifest = json.loads(finished.manifest_path.read_text(encoding="utf-8"))
    assert manifest["framework"] == "MATRIX"
    assert manifest["workflow"] == "gui:smith"
    assert manifest["status"] == "complete"
    assert manifest["parameters"] == {"profile": "test"}
    assert manifest["command"] == list(request.command)
    events = ProvenanceLedger(workspace).events()
    assert [event.event_type for event in events] == [
        "job.queued",
        "job.running",
        "job.completed",
    ]
    assert {event.subject_id for event in events} == {finished.job_id}


def test_gui_workflow_coordinator_binds_jobs_and_persists_lifecycle(tmp_path):
    workspace = ensure_workspace(tmp_path / "project")
    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Build SONIC coordinates",
        project_id="water",
        present_artifacts=("matrix.input.structure.v1",),
    )
    write_workflow_plan(plan, workspace)
    project = open_matrix_project(workdir=workspace.root)
    coordinator = WorkflowCoordinator(project)
    action = ToolAction(
        label="ORACLE test action",
        request=JobRequest(
            tool="oracle",
            command=(sys.executable, "-c", "print('oracle complete')"),
            workspace=workspace,
            parameters={"action": "import"},
        ),
    )
    runner = MatrixJobRunner(max_workers=1)
    try:
        prospective = coordinator.validate(action)
        assert prospective == "oracle_perception"
        queued = runner.submit(action.request)
        assert coordinator.bind(action, queued) == "oracle_perception"
        assert read_workflow_plan(workspace).steps[0].status == "running"
        finished = runner.wait(queued.job_id, timeout=30.0)
        assert finished.status == JobStatus.COMPLETE
        assert coordinator.finalize(finished) == "oracle_perception"
        restored = read_workflow_plan(workspace)
        assert restored.steps[0].status == "completed"
        assert restored.steps[1].status == "ready"
    finally:
        runner.shutdown()


def test_architect_gui_actions_cover_zaff_and_property_surfaces(tmp_path):
    xyzin = tmp_path / "model.xyzin"
    xyzin.write_text(
        "1\nARCHITECT GUI\nH 0 0 0\n"
        "#PRIMITIVES\nSCHEMA=oracle.xyz.primitives.v1\n"
        "#SYNTHONS\nSCHEMA=oracle.xyz.synthons.v1\n"
        "#CARTESIAN_HESSIAN\nUNITS HARTREE_PER_BOHR2\n1 1 1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    zaff = tmp_path / "model.zaff.json"
    build = architect_build_action(
        project,
        zaff,
        coupling_policy="exact",
        workers=4,
        subtract_uff_vdw=False,
    )
    assert build.request.tool == "architect"
    assert build.request.command[3] == "build"
    assert "--coupling-policy" in build.request.command
    assert "--no-uff-vdw" in build.request.command

    problem = tmp_path / "dipole.json"
    problem.write_text("{}\n", encoding="utf-8")
    result = tmp_path / "dipole.result.json"
    fit = architect_surface_fit_action(project, problem, result, property_surface=True)
    assert "fit-property-surface" in fit.request.command
    assert fit.request.parameters["property_surface"] is True

    zaff.write_text("{}\n", encoding="utf-8")
    inspect = architect_inspect_action(project, zaff)
    assert inspect.request.command[-1] == "--json"


def test_architect_gui_requires_oracle_hessian_contract(tmp_path):
    xyzin = tmp_path / "incomplete.xyzin"
    xyzin.write_text("1\nincomplete\nH 0 0 0\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    with pytest.raises(ValueError, match="PRIMITIVES, SYNTHONS, CARTESIAN_HESSIAN"):
        architect_build_action(project, tmp_path / "field.json")


def test_new_scientific_gui_actions_use_canonical_cli_contracts(tmp_path):
    xyzin = tmp_path / "model.xyzin"
    xyzin.write_text(
        "1\nGUI contracts\nH 0 0 0\n"
        "#TOPOLOGY\nSCHEMA=oracle.xyz.topology.v1\n"
        "#SYNTHONS\nSCHEMA=oracle.xyz.synthons.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    qm_source = tmp_path / "calculation.log"
    qm_source.write_text("QM source\n", encoding="utf-8")
    fragment = tmp_path / "fragment.xyz"
    fragment.write_text("1\nfragment\nH 0 0 0\n", encoding="utf-8")
    sentinel_request = tmp_path / "request.json"
    sentinel_request.write_text("{}\n", encoding="utf-8")
    sentinel_config = tmp_path / "config.json"
    sentinel_config.write_text("{}\n", encoding="utf-8")
    library = tmp_path / "zaff-library.json"
    library.write_text("{}\n", encoding="utf-8")

    apoc = apoc_analyze_action(project, qm_source, source_format="gaussian")
    assert _matrix_args(apoc.request.command)[:2] == ("apoc", "analyze")
    assert "--xyzin" in apoc.request.command

    fragments = fragments_contract_action(project, "build")
    assert _matrix_args(fragments.request.command)[:2] == ("fragments", "build")
    assembly = fragments_assemble_action(
        project,
        "[H]",
        tmp_path / "assembled.xyz",
        fragments=(fragment,),
        strict_quality=True,
    )
    assert "assemble-overlap" in assembly.request.command
    assert "--strict-quality" in assembly.request.command

    sentinel = sentinel_cycle_action(
        project,
        sentinel_request,
        tmp_path / "response.json",
        sentinel_config,
    )
    assert _matrix_args(sentinel.request.command)[:2] == ("sentinel", "run")

    resolve = architect_library_action(
        project,
        "resolve",
        library=library,
        geometry=fragment,
    )
    assert resolve.request.command[3:5] == ("library", "resolve")


def test_scientific_dashboards_read_persisted_artifacts(tmp_path):
    apoc = tmp_path / "apoc.json"
    apoc.write_text(
        json.dumps(
            {
                "schema": "matrix.apoc.analysis.v1",
                "backend": "gaussian",
                "atoms": ["H", "F"],
                "electron_count": 10.0,
                "molecular_charge": 0.0,
                "hirshfeld_charges": [0.2, -0.2],
                "cm5_charges": [0.3, -0.3],
                "mayer_bond_orders": [[1, 2, 0.92]],
            }
        ),
        encoding="utf-8",
    )
    zaff = tmp_path / "field.json"
    zaff.write_text(
        json.dumps(
            {
                "schema": "matrix.zaff.force_field.v1",
                "atoms": ["H", "F"],
                "active_zoom_level": "H1",
                "zoom_levels": [
                    {
                        "identifier": "H1",
                        "coordinate_basis": "local-SONIC",
                        "parameter_count": 4,
                        "coupling_count": 1,
                        "relative_l2_eigenvalue_error": 0.01,
                        "sign_mismatch_count": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sentinel = tmp_path / "sentinel.json"
    sentinel.write_text(
        json.dumps(
            {
                "schema": "matrix.link.sentinel.response.v1",
                "run_id": "ensemble",
                "cycle": 4,
                "status": "continue",
                "evaluations": [
                    {"point_id": "c2", "status": "completed", "energy_hartree": -9.99},
                    {"point_id": "c1", "status": "completed", "energy_hartree": -10.0},
                ],
                "next_points": [{"point_id": "c3"}],
            }
        ),
        encoding="utf-8",
    )

    assert apoc_dashboard(apoc).rows[0][-1] == "+0.300000"
    assert architect_dashboard(zaff).rows[0][0] == "H1"
    ensemble = sentinel_dashboard(sentinel)
    assert ensemble.rows[0][0] == "c1"
    assert ensemble.rows[0][-1] == "0.0000"


def test_gui_backend_choices_follow_environment_and_remote_resources(tmp_path):
    executable = tmp_path / "xtb"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram("xtb", "xTB", "qm", str(executable), True),
            ExternalProgram("orca", "ORCA", "qm", "", False),
        ),
        local_limits=MachineLimits(
            processors=16,
            memory_gb=64.0,
            gpu_count=1,
            max_concurrent_jobs=3,
        ),
        remote_machines=(
            RemoteMachine(
                name="cluster",
                host="user@cluster",
                engines=("orca",),
                limits=MachineLimits(processors=128, memory_gb=512.0),
            ),
        ),
    )

    capabilities = runtime_capabilities_from_environment(environment)

    assert capabilities.backend("xtb").local
    assert capabilities.backend("orca").remote_machines == ("cluster",)
    assert capabilities.backend("orca").available
    assert capabilities.environment.local_limits.max_concurrent_jobs == 3
    assert "16 CPU" in capabilities.resource_summary
    estimate = estimate_qm_resources(
        capabilities,
        atom_count=24,
        derivative_order=2,
        remote_machine="cluster",
    )
    assert estimate.processors <= 128
    assert estimate.available_memory_gb == 512.0
    assert "Planning estimate" in estimate.summary


def test_architect_gui_bridge_accepts_complete_project_contract(tmp_path):
    xyzin = tmp_path / "complete.xyzin"
    xyzin.write_text(
        "1\ncomplete ARCHITECT contract\nH 0.0 0.0 0.0\n"
        "#PRIMITIVES\nSTATUS READY\n"
        "#SYNTHONS\nSTATUS READY\n"
        "#CARTESIAN_HESSIAN\nSTATUS READY\n",
        encoding="utf-8",
    )
    force_field = tmp_path / "complete.zaff.json"
    force_field.write_text("{}\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "architect-workspace")

    assert project.ready("architect")
    assert project.missing_sections("architect") == ()
    action = architect_inspect_action(project, force_field)
    assert action.request.tool == "architect"
    assert action.request.command[-2:] == (str(force_field), "--json")


def test_matrix_gui_job_runner_tracks_structured_progress(tmp_path):
    workspace = ensure_workspace(tmp_path / "workspace")
    runner = MatrixJobRunner(max_workers=1)
    code = (
        "import json; "
        "print('MATRIX_PROGRESS '+json.dumps({'current': 1, 'total': 2, 'detail': 'one'}), "
        "flush=True); "
        "print('MATRIX_PROGRESS '+json.dumps({'current': 2, 'total': 2, 'detail': 'two'}), "
        "flush=True)"
    )
    queued = runner.submit(
        JobRequest(
            tool="smith",
            command=(sys.executable, "-u", "-c", code),
            workspace=workspace,
        )
    )
    finished = runner.wait(queued.job_id, timeout=20.0)
    runner.shutdown()

    assert finished.status == JobStatus.COMPLETE
    assert (finished.progress_current, finished.progress_total) == (2, 2)
    assert finished.progress_detail == "two"
    manifest = json.loads(finished.manifest_path.read_text(encoding="utf-8"))
    assert manifest["backend"]["progress_current"] == 2


def test_matrix_gui_job_runner_cancels_process_group_and_retains_progress(tmp_path):
    workspace = ensure_workspace(tmp_path / "workspace")
    runner = MatrixJobRunner(max_workers=1)
    code = (
        "import json,time; "
        "print('MATRIX_PROGRESS '+json.dumps({'current': 1, 'total': 10, "
        "'detail': 'cached checkpoint'}), flush=True); time.sleep(30)"
    )
    queued = runner.submit(
        JobRequest(
            tool="smith",
            command=(sys.executable, "-u", "-c", code),
            workspace=workspace,
        )
    )
    deadline = time.monotonic() + 10.0
    while runner.record(queued.job_id).progress_current != 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert runner.cancel(queued.job_id)
    finished = runner.wait(queued.job_id, timeout=10.0)
    runner.shutdown()

    assert finished.status == JobStatus.CANCELLED
    assert finished.progress_current == 1
    assert finished.progress_detail == "cached checkpoint"


def test_matrix_gui_qt_shell_starts_offscreen(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    assert run_matrix_gui(["--workdir", str(tmp_path / "workspace"), "--smoke-test"]) == 0


def test_capability_coverage_audit_is_complete(capsys):
    report = capability_coverage_report()

    assert report.complete, report.issues
    assert report.workflow_recipes == 15
    assert report.workflow_steps >= report.workflow_recipes
    assert run_matrix_gui(["--coverage-report"]) == 0
    assert "Capability coverage complete" in capsys.readouterr().out


def test_all_registered_scientific_windows_start_offscreen(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    for spec in matrix_tool_windows():
        assert (
            run_matrix_gui([spec.key, "--workdir", str(tmp_path / spec.key), "--smoke-test"]) == 0
        )


def test_all_scientific_windows_are_bilingual_and_have_clean_layouts(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    from PySide6.QtWidgets import QApplication
    from matrix_gui.project import open_matrix_project
    from matrix_gui.ui_audit import audit_window_layout
    from matrix_gui.windows import create_tool_window

    application = QApplication.instance() or QApplication([])
    translated_windows: set[str] = set()
    for spec in matrix_tool_windows():
        project = open_matrix_project(None, workdir=tmp_path / spec.key)
        for locale in ("en", "it"):
            window = create_tool_window(spec, project, lambda _action: None, locale=locale)
            window.resize(1280, 900)
            report = audit_window_layout(window, locale)
            assert report.visible_controls > 0, (spec.key, locale)
            assert report.complete, (spec.key, locale, report)
            if report.translated_controls:
                translated_windows.add(spec.key)
            window.close()
            application.processEvents()

    assert translated_windows == {spec.key for spec in matrix_tool_windows()}


def test_architect_qt_window_starts_offscreen(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    assert (
        run_matrix_gui(["architect", "--workdir", str(tmp_path / "workspace"), "--smoke-test"]) == 0
    )


def test_gui_job_runner_resolves_private_job_directory_token(tmp_path):
    workspace = ensure_workspace(tmp_path / "workspace")
    runner = MatrixJobRunner(max_workers=1)
    request = JobRequest(
        tool="link",
        command=(sys.executable, "-c", "import sys; print(sys.argv[1])", "{gui_job_dir}"),
        workspace=workspace,
    )

    queued = runner.submit(request)
    finished = runner.wait(queued.job_id, timeout=20.0)
    runner.shutdown()

    assert finished.status == JobStatus.COMPLETE
    assert finished.log_path.read_text(encoding="utf-8").strip() == str(finished.run_dir)
    assert finished.request.command[-1] == str(finished.run_dir)


def test_oracle_smith_link_windows_share_one_real_project_contract(
    tmp_path, authorized_test_calculation_parent
):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nGUI extraction integration\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.000000 0.000000 0.970000\n"
        "H 0.930000 0.000000 -0.250000\n",
        encoding="utf-8",
    )
    output = tmp_path / "water.xyzin"
    workspace = tmp_path / "workspace"
    project = open_matrix_project(workdir=workspace)
    runner = MatrixJobRunner(max_workers=2)

    oracle = oracle_import_action(project, source, output)
    oracle_result = runner.wait(runner.submit(oracle.request).job_id, timeout=30.0)
    assert oracle_result.status == JobStatus.COMPLETE
    project = open_matrix_project(output, workdir=workspace)
    oracle_state = inspect_oracle(output)
    assert oracle_state.atoms == 3
    assert oracle_state.point_group == "Cs"
    assert {"BASIC", "SYMMETRY", "TOPOLOGY", "SYNTHONS"}.issubset(project.sections)

    smith = smith_build_action(
        project,
        symmetrize=False,
        fragment_mode="none",
    )
    smith_result = runner.wait(runner.submit(smith.request).job_id, timeout=30.0)
    assert smith_result.status == JobStatus.COMPLETE
    project = open_matrix_project(output, workdir=workspace)
    smith_state = inspect_smith(output)
    assert smith_state.ready
    assert smith_state.rank == 3
    assert "GIC" in project.sections

    link = link_mock_action(
        project,
        mode="scan-1d",
        requested_properties=("energy", "gradient", "hessian"),
        workflow_run_dir=tmp_path / "link-protocol",
    )
    assert link.request.command[link.request.command.index("--retained-group") + 1] == "C1"
    link_result = runner.wait(runner.submit(link.request).job_id, timeout=30.0)
    runner.shutdown()
    summary = json.loads(
        (tmp_path / "link-protocol" / "external_driver_summary.json").read_text(encoding="utf-8")
    )

    assert link_result.status == JobStatus.COMPLETE
    assert summary["status"] == "complete"
    assert summary["point_count"] == 4
    assert summary["pes_exploration"]["retained_group"] == "C1"


def test_smith_motion_data_loads_sonic_displacements_and_mass_weighted_modes(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_gaussian import hessian_input_from_gaussian_fchk
    from matrix_smith import write_gicforge_build_sections, write_sonic_diagnostics
    from matrix_qm import (
        cartesian_hessian_section_from_hessian_input,
        write_cartesian_hessian_section,
    )

    root = Path(__file__).resolve().parents[1]
    source = root / "tests/fixtures/test_molecules/molecules/h2ocart.inp"
    fchk = root / "tests/fixtures/gf/h2o.fchk"
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    write_sonic_diagnostics(xyzin)

    sonic = load_sonic_motion_collection(xyzin)
    assert len(sonic.motions) == len(definition.gics) == 3
    assert sonic.motions[0].minus_coordinates_angstrom.shape == (3, 3)
    assert "Δ=" in sonic.motions[0].detail

    sonic_hessian = tmp_path / "water.sonic-hessian.json"
    sonic_hessian.write_text(
        json.dumps(
            {
                "schema": "matrix.smith.sonic_hessian.v1",
                "hessian": np.eye(len(definition.gics)).tolist(),
            }
        ),
        encoding="utf-8",
    )
    from_sonic_hessian = load_sonic_hessian_normal_mode_collection(xyzin, sonic_hessian)
    assert len(from_sonic_hessian.motions) == 3
    assert "frozen SONIC Hessian" in from_sonic_hessian.motions[0].detail

    hessian_input = hessian_input_from_gaussian_fchk(fchk)
    write_cartesian_hessian_section(
        xyzin,
        cartesian_hessian_section_from_hessian_input(hessian_input),
    )
    normal = load_cartesian_normal_mode_collection(xyzin)
    assert len(normal.motions) == 3
    assert all("cm⁻¹" in motion.label for motion in normal.motions)
    assert not np.allclose(
        normal.motions[0].minus_coordinates_angstrom,
        normal.motions[0].plus_coordinates_angstrom,
    )


def test_smith_motion_action_uses_shared_cli_contract(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nSMITH motions\nH 0 0 0\n#GIC\nSCHEMA test\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    action = smith_motions_action(project)

    assert _matrix_args(action.request.command)[:3] == (
        "smith",
        "motions",
        str(xyzin.resolve()),
    )
    assert action.request.command[-6:] == (
        "--metric",
        "euclidean",
        "--mass-source",
        "auto",
        "--topology-workers",
        "auto",
    )
    assert action.request.parameters["action"] == "sonic-motions"
    assert action.request.parameters["cartesian_metric"] == "euclidean"
    assert action.request.parameters["mass_source"] == "auto"
    assert action.request.parameters["topology_workers"] == "auto"
    assert action.request.parameters["use_topology_cache"] is True
    assert action.target_xyzin == xyzin.resolve()


def test_smith_gaussian_export_defaults_to_native_readallgic(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nSMITH export\nH 0 0 0\n#GIC\nSCHEMA test\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    action = smith_gaussian_input_action(
        project,
        tmp_path / "molecule.gjf",
        route="#p HF/STO-3G Opt=ReadAllGIC",
    )

    assert "--no-g16" in action.request.command
    assert action.request.parameters["g16"] is False


def test_smith_gui_action_exposes_local_pseudosymmetry_thresholds(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "1\nSMITH thresholds\nH 0 0 0\n"
        "#SYMMETRY\nPOINT_GROUP C1\n"
        "#TOPOLOGY\nSCHEMA test\n"
        "#SYNTHONS\nSCHEMA test\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    action = smith_build_action(
        project,
        local_salc=True,
        local_zeff_tolerance=0.08,
        local_distance_tolerance=0.04,
        local_template_rms_threshold=0.15,
        local_template_margin=0.03,
        local_angle_class_tolerance=0.025,
    )

    command = action.request.command
    assert "--local-salc" in command
    assert command[command.index("--local-zeff-tolerance") + 1] == "0.08"
    assert command[command.index("--local-distance-tolerance") + 1] == "0.04"
    assert command[command.index("--local-template-rms-threshold") + 1] == "0.15"
    assert command[command.index("--local-template-margin") + 1] == "0.03"
    assert command[command.index("--local-angle-class-tolerance") + 1] == "0.025"


def test_smith_inspector_reads_frozen_local_template_diagnostics(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import LocalSALCSettings, write_gicforge_build_sections

    source = Path(__file__).resolve().parents[1] / "examples/local_pseudosymmetry/sf6_distorted.xyz"
    xyzin = tmp_path / "sf6.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(
        xyzin,
        local_salc=True,
        local_salc_settings=LocalSALCSettings(
            zeff_tolerance=0.1,
            distance_tolerance_angstrom=0.05,
        ),
    )

    snapshot = inspect_smith(xyzin)

    assert snapshot.ready
    assert any(row[0] == "CENTER:1" for row in snapshot.local_domains)
    assert any(row[2] == "Oh" for row in snapshot.local_domains)
    assert any(row[3] == "OCTAHEDRAL" for row in snapshot.local_domains)
    assert any(row[4] == "FROZEN" for row in snapshot.local_domains)
    assert all(row[5] for row in snapshot.local_domains if row[3] == "OCTAHEDRAL")


def test_oracle_gui_imports_smiles_and_materializes_2d_and_avogadro_views(tmp_path):
    workspace = tmp_path / "workspace"
    output = tmp_path / "benzene.xyzin"
    project = open_matrix_project(workdir=workspace)
    action = oracle_smiles_import_action(project, "c1ccccc1", output, title="benzene")

    source = workspace / "inputs" / "benzene.smi"
    assert source.read_text(encoding="utf-8").startswith("c1ccccc1 benzene")
    assert action.request.parameters["source_kind"] == "smiles"

    runner = MatrixJobRunner(max_workers=1)
    result = runner.wait(runner.submit(action.request).job_id, timeout=30.0)
    runner.shutdown()
    assert result.status == JobStatus.COMPLETE
    assert smiles_from_xyzin(output) == "c1ccccc1"
    assert molecule_png(output).startswith(b"\x89PNG")
    xyz_lines = output.read_text(encoding="utf-8").splitlines()
    assert xyz_lines[0] == "12"
    assert sum(line.split()[0] == "H" for line in xyz_lines[2:14]) == 6

    avogadro_xyz = clean_xyz_for_avogadro(output, tmp_path / "benzene.avogadro.xyz")
    avogadro_text = avogadro_xyz.read_text(encoding="utf-8")
    assert avogadro_text.splitlines()[0] == "12"
    assert "#TOPOLOGY" not in avogadro_text

    with output.open("a", encoding="utf-8") as handle:
        handle.write("\n#GIC\nSCHEMA stale.coordinate.contract\n")
    project = open_matrix_project(output, workdir=workspace)
    reanalysis = oracle_reanalyze_action(project, avogadro_xyz)
    runner = MatrixJobRunner(max_workers=1)
    result = runner.wait(runner.submit(reanalysis.request).job_id, timeout=30.0)
    runner.shutdown()
    assert result.status == JobStatus.COMPLETE
    refreshed = open_matrix_project(output, workdir=workspace)
    assert {"TOPOLOGY", "SYNTHONS", "SYMMETRY"}.issubset(refreshed.sections)
    assert "GIC" not in refreshed.sections


def test_lcb26_catalog_uses_switch_smiles_previews_for_phe_and_pending_tyr(tmp_path):
    from matrix_gui.web_app import KeymakerApplicationState

    root = Path(__file__).resolve().parents[1] / "data" / "lcb26"
    state = KeymakerApplicationState(tmp_path / "catalog-session")
    catalog = state.lcb26_catalog_with_previews(root)
    choices = {item["three_letter"]: item for item in catalog["families"]["amino_acids"]["choices"]}
    # Catalog previews use the same Qt/QPainter renderer as SONIC.
    for code in ("PHE", "TYR"):
        for artifact in choices[code]["artifacts"]:
            preview = artifact["preview_url"]
            assert preview
            image = Path(preview.split("path=", 1)[1])
            assert image.suffix == ".png"
            assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_oracle_remote_qm_action_runs_background_monitor_contract(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nremote test\nH 0 0 0\n", encoding="utf-8")
    qm_input = tmp_path / "molecule.inp"
    qm_input.write_text("! HF STO-3G Opt\n* xyz 0 1\nH 0 0 0\n*\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    action = oracle_remote_qm_monitor_action(
        project,
        qm_input,
        engine="orca",
        host="oracle",
        destination=tmp_path / "results",
        poll_seconds=30,
        promote="auto",
    )

    assert action.request.parameters["action"] == "remote-qm-monitor"
    assert action.target_xyzin == xyzin.resolve()
    assert _matrix_args(action.request.command)[:2] == ("qm", "remote-run-monitor")
    assert "--poll-seconds" in action.request.command
    assert "30.0" in action.request.command

    gdv_input = tmp_path / "molecule.gjf"
    gdv_input.write_text("#p HF/STO-3G SP\n\nGDV\n\n0 1\nH 0 0 0\n\n", encoding="utf-8")
    gdv_action = oracle_remote_qm_monitor_action(
        project,
        gdv_input,
        engine="gdv32",
        host="oracle",
        destination=tmp_path / "gdv-results",
    )
    engine_index = gdv_action.request.command.index("--engine")
    assert gdv_action.request.command[engine_index + 1] == "gdv32"


def test_oracle_gui_actions_expose_l1_pl1_report_and_architect_handoff(tmp_path):
    xyzin = tmp_path / "molecule-l1.xyzin"
    xyzin.write_text(
        "2\nORACLE application controls\nC 0 0 0\nO 1.2 0 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#SYNTHONS\nSCHEMA oracle.xyz.synthons.v1\n"
        "#CARTESIAN_HESSIAN\nSCHEMA oracle.xyz.cartesian_hessian.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    output = tmp_path / "molecule-pl1.xyzin"

    refinement = oracle_refine_l1_action(
        project,
        output,
        include_hydrogen_bonds=False,
        cv_weight_threshold=0.85,
        tolerance=1.0e-9,
        max_iterations=80,
    )
    assert refinement.target_xyzin == output.resolve()
    assert _matrix_args(refinement.request.command)[:3] == (
        "oracle",
        "refine-l1",
        str(xyzin.resolve()),
    )
    assert "--no-hydrogen-bonds" in refinement.request.command
    assert "--no-core-valence" not in refinement.request.command
    assert refinement.request.parameters["cv_weight_threshold"] == pytest.approx(0.85)

    report = oracle_complete_report_action(project)
    assert _matrix_args(report.request.command)[:3] == (
        "oracle",
        "report",
        str(xyzin.resolve()),
    )
    assert "--human-output" in report.request.command
    assert "--json-output" in report.request.command

    zaff = architect_build_action(project, tmp_path / "molecule.zaff.json", workers=2)
    assert zaff.request.tool == "architect"
    assert zaff.request.parameters["workers"] == 2


def test_avogadro_launcher_prefers_native_avogadro2_with_working_force_fields(
    tmp_path, monkeypatch
):
    import matrix_gui.molecule_viewer as viewer

    classic = tmp_path / "Avogadro.app"
    modern = tmp_path / "Avogadro2.app"
    classic.mkdir()
    modern.mkdir()
    xyz = tmp_path / "water.xyz"
    xyz.write_text("0\nwater\n", encoding="utf-8")

    monkeypatch.setattr(viewer.sys, "platform", "darwin")
    monkeypatch.setattr(viewer, "_MACOS_AVOGADRO_APPS", (modern, classic))
    monkeypatch.delenv("MATRIX_AVOGADRO2_EXE", raising=False)
    monkeypatch.delenv("MATRIX_AVOGADRO1_EXE", raising=False)

    assert avogadro_command(xyz) == (
        "open",
        "-a",
        str(modern),
        str(xyz.resolve()),
    )


def test_oracle_2d_view_uses_perceived_topology_without_smiles(tmp_path):
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 0.96\nH 0.92 0 -0.24\n"
        "#TOPOLOGY\nSCHEMA oracle.xyz.topology.v1\nINDEXING ATOMS=ONE_BASED\n"
        "[BONDS]\n1 2\n1 3\n[RINGS]\nNONE\n",
        encoding="utf-8",
    )

    assert smiles_from_xyzin(xyzin) == ""
    assert molecule_png(xyzin).startswith(b"\x89PNG")


def test_oracle_smiles_2d_view_draws_explicit_hydrogens(tmp_path):
    from PIL import Image
    from io import BytesIO

    xyzin = tmp_path / "methane.xyzin"
    xyzin.write_text(
        "5\nmethane\nC 0 0 0\nH 1 0 0\nH -1 0 0\nH 0 1 0\nH 0 -1 0\n"
        "#SMILES\nSCHEMA oracle.xyz.smiles.v1\nVALUE C\n",
        encoding="utf-8",
    )
    payload = molecule_png(xyzin)
    assert payload.startswith(b"\x89PNG")
    image = Image.open(BytesIO(payload)).convert("RGB")
    assert image.getbbox() == (0, 0, image.width, image.height)
    assert len(set(image.get_flattened_data())) > 2


def test_link_optimizer_action_exposes_backend_keywords_and_output(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "1\nLINK optimizer\nH 0 0 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    output = tmp_path / "optimized.xyzin"
    action = link_optimize_action(
        project,
        backend="orca",
        run_dir=tmp_path / "run",
        optimized_xyzin=output,
        method="PBE0",
        basis="def2-TZVP",
        route="TightSCF Grid5",
        extra_args=("--nprocs", "8"),
        charge=-1,
        multiplicity=2,
        coordinate_kind="sonic",
        coordinates=("R1",),
        convergence="tight",
        electronic_state=1,
        excited_states=3,
        state_spin="singlet",
        freeze_core=True,
        backend_workers=4,
        fd_parallel_workers=6,
        backend_timeout=600.0,
        fixed_atoms=(1,),
        step_model="auto",
        lbfgs_history=9,
        lbfgs_min_active_coordinates=300,
        lbfgs_dense_memory_limit_mb=192.0,
        optimizer_checkpoint_interval=2,
        resume=True,
        core_valence_exponential=True,
        # Exercise the expert/raw LINK action contract.  Human Keymaker paths
        # leave the canonical initialization protocol enabled.
        initialization_protocol=False,
    )
    command = action.request.command

    assert action.target_xyzin == output.resolve()
    assert _matrix_args(command)[:2] == ("link", "optimize")
    for value in (
        "--backend",
        "orca",
        "--method",
        "PBE0",
        "--basis",
        "def2-TZVP",
        "--route",
        "TightSCF Grid5",
        "--extra-arg=--nprocs",
        "--extra-arg=8",
        "--coordinate",
        "--step-model",
        "auto",
        "--lbfgs-history",
        "9",
        "--lbfgs-min-active-coordinates",
        "300",
        "--lbfgs-dense-memory-limit-mb",
        "192.0",
        "--optimizer-checkpoint-interval",
        "2",
        "--timeout",
        "600.0",
        "--fixed-atom",
        "1",
        "R1",
        "--optimized-xyzin",
        str(output.resolve()),
        "--resume",
        "--electronic-state",
        "1",
        "--excited-states",
        "3",
        "--freeze-core",
        "--backend-workers",
        "4",
        "--fd-parallel-workers",
        "6",
        "--core-valence-exponential",
        "--backtransform-continuation-step",
        "0.12",
        "--backtransform-max-substeps",
        "32",
    ):
        assert value in command

    gaussian = link_optimize_action(
        project,
        backend="gdv",
        run_dir=tmp_path / "gaussian-run",
        optimized_xyzin=tmp_path / "gaussian-optimized.xyzin",
        method="PBE0",
        basis="def2-SVP",
        initialization_protocol=False,
    )
    assert "--route" not in gaussian.request.command
    backend_index = gaussian.request.command.index("--backend")
    assert gaussian.request.command[backend_index + 1] == "gdv"

    et_basis = tmp_path / "cc-pVDZ.g94"
    et_basis.write_text("****\nH 0\nS 1 1.0\n1.0 1.0\n****\n", encoding="utf-8")
    et = link_optimize_action(
        project,
        backend="et",
        run_dir=tmp_path / "et-run",
        optimized_xyzin=tmp_path / "et-optimized.xyzin",
        method="CCSD",
        basis="cc-pVDZ",
        basis_file=et_basis,
        initialization_protocol=False,
    )
    assert "--extra-arg=-basis" in et.request.command
    assert f"--extra-arg={tmp_path}" in et.request.command

    force_field = tmp_path / "zaff.json"
    force_field.write_text("{}\n", encoding="utf-8")
    zaff = link_optimize_action(
        project,
        backend="zaff",
        force_field=force_field,
        run_dir=tmp_path / "zaff-run",
        optimized_xyzin=tmp_path / "zaff-optimized.xyzin",
        initialization_protocol=False,
    )
    assert "zaff" in zaff.request.command
    assert "--force-field" in zaff.request.command


def test_link_optimizer_action_emits_native_adaptive_hybrid(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "2\nhybrid\nH 0 0 0\nH 0 0 0.74\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    action = link_optimize_action(
        project,
        backend="matrix-gfn2",
        run_dir=tmp_path / "run",
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method="MATRIX-GFN2",
        coordinate_kind="hybrid",
        step_model="lbfgs",
        chart_lifecycle=True,
        initialization_protocol=False,
    )
    command = action.request.command

    assert command[command.index("--coordinate-kind") + 1] == "sonic"
    assert "--automatic-sycarts" in command
    assert command[command.index("--sycart-probe-interval") + 1] == "10"
    assert command[command.index("--sycart-max-steps") + 1] == "36"
    assert "--chart-lifecycle" in command
    assert "--symmetry-reduction" in command


def test_keymaker_link_action_binds_frozen_composite_protocol_hash(tmp_path):
    from matrix_link import load_composite_protocol

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "1\nLINK optimizer\nH 0 0 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    protocol = load_composite_protocol("ppcs2-mrcc")
    action = link_optimize_action(
        project,
        backend=protocol.selector,
        run_dir=tmp_path / "run",
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method=protocol.model,
        basis="jun-cc-pVTZ",
        gradient_mode="hybrid",
        numerical_gradient_stencil="forward",
        composite_protocol_id=protocol.protocol_id,
        composite_protocol_sha256=protocol.sha256,
        initialization_protocol=False,
    )

    command = action.request.command
    assert command[command.index("--backend") + 1] == "ppcs2-mrcc"
    assert command[command.index("--composite-protocol-id") + 1] == protocol.protocol_id
    assert command[command.index("--composite-protocol-sha256") + 1] == protocol.sha256
    assert command[command.index("--initial-hessian-seed-backend") + 1] == "orca"
    assert "--initial-hessian-seed-route=B3LYP 6-31G* VeryTightSCF Freq" in command
    assert "--symmetry-reduction" in command
    assert "--method" not in command
    assert "--basis" not in command
    assert "--basis-file" not in command
    assert "None" not in command
    remote = link_optimize_action(
        project,
        backend=protocol.selector,
        execution="remote",
        remote_host="oracle",
        run_dir=tmp_path / "remote-composite-run",
        optimized_xyzin=tmp_path / "remote-composite.xyzin",
        method=protocol.model,
        basis="jun-cc-pVTZ",
        gradient_mode="hybrid",
        numerical_gradient_stencil="forward",
        composite_protocol_id=protocol.protocol_id,
        composite_protocol_sha256=protocol.sha256,
    )
    remote_command = remote.request.command
    assert remote_command[remote_command.index("--backend") + 1] == "ppcs2-mrcc"
    assert remote_command[remote_command.index("--composite-protocol-id") + 1] == (
        protocol.protocol_id
    )
    assert remote_command[remote_command.index("--initial-hessian-mode") + 1] == "seed"
    assert "--symmetry-reduction" in remote_command
    with pytest.raises(ValueError, match="rejects overrides"):
        link_optimize_action(
            project,
            backend=protocol.selector,
            run_dir=tmp_path / "bad-run",
            optimized_xyzin=tmp_path / "bad.xyzin",
            method=protocol.model,
            basis="cc-pVDZ",
            composite_protocol_id=protocol.protocol_id,
            composite_protocol_sha256=protocol.sha256,
            initialization_protocol=False,
        )
    with pytest.raises(ValueError, match="symmetry-preserving SONIC minimum"):
        link_optimize_action(
            project,
            backend=protocol.selector,
            run_dir=tmp_path / "cartesian-run",
            optimized_xyzin=tmp_path / "cartesian.xyzin",
            method=protocol.model,
            basis="jun-cc-pVTZ",
            coordinate_kind="cartesian",
            composite_protocol_id=protocol.protocol_id,
            composite_protocol_sha256=protocol.sha256,
            initialization_protocol=False,
        )


def test_keymaker_preserves_an_explicit_basis_file(tmp_path, monkeypatch):
    from matrix_gui.owner_engines.geometry_optimization import (
        GeometryOptimizationWorkflow,
        LinkOptimizationSettings,
    )

    executable = tmp_path / "gdv"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    basis_file = tmp_path / "custom.gbs"
    basis_file.write_text("****\nH 0\nS 1 1.0\n1.0 1.0\n****\n", encoding="utf-8")
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path),
        programs=(ExternalProgram("gdv", "GDV", "qm", str(executable), True),),
        local_limits=MachineLimits(processors=8, memory_gb=32),
    )
    workflow = object.__new__(GeometryOptimizationWorkflow)
    monkeypatch.setattr(workflow, "_runtime_environment", lambda: environment)

    resolved = workflow.prepare_qm_settings(
        LinkOptimizationSettings(
            backend="gdv",
            method="HF",
            basis="custom",
            basis_file=str(basis_file),
            backend_reason="explicit test backend",
        )
    )
    assert resolved.basis_file == str(basis_file.resolve())

    with pytest.raises(FileNotFoundError, match="explicit basis file does not exist"):
        workflow.prepare_qm_settings(
            LinkOptimizationSettings(
                backend="gdv",
                method="HF",
                basis="custom",
                basis_file=str(tmp_path / "missing.gbs"),
                backend_reason="explicit test backend",
            )
        )


def test_keymaker_preserves_native_gaussian_def2_basis_and_ecp(tmp_path, monkeypatch):
    from matrix_gui.owner_engines.geometry_optimization import (
        GeometryOptimizationWorkflow,
        LinkOptimizationSettings,
    )

    executable = tmp_path / "gdv"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path),
        programs=(ExternalProgram("gdv", "GDV", "qm", str(executable), True),),
        local_limits=MachineLimits(processors=8, memory_gb=32),
    )
    workflow = object.__new__(GeometryOptimizationWorkflow)
    monkeypatch.setattr(workflow, "_runtime_environment", lambda: environment)
    settings = LinkOptimizationSettings(
        backend="gdv",
        method="revDSDPBEP86D3",
        basis="def2-TZVP",
        backend_reason="explicit test backend",
    )

    resolved = workflow.prepare_qm_settings(settings)
    assert resolved.basis_file == ""
    assert resolved.basis == "def2-TZVP"
    assert "matching engine ECP retained" in resolved.backend_reason

    repeated = workflow.prepare_qm_settings(resolved)
    assert repeated.backend_reason.count("matching engine ECP retained") == 1


def test_keymaker_binds_the_default_junchs_gdv_library_protocol(tmp_path, monkeypatch):
    from matrix_gui.owner_engines.geometry_optimization import (
        GeometryOptimizationWorkflow,
        LinkOptimizationSettings,
    )
    from matrix_link import load_composite_protocol

    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.75 0.58 0\nH -0.75 0.58 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    gdv = tmp_path / "gdv"
    gdv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    gdv.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path),
        programs=(ExternalProgram("gdv", "GDV", "qm", str(gdv), True),),
        local_limits=MachineLimits(processors=8, memory_gb=32),
    )
    workflow = object.__new__(GeometryOptimizationWorkflow)
    monkeypatch.setattr(workflow, "_runtime_environment", lambda: environment)
    resolved = workflow.prepare_qm_settings(
        LinkOptimizationSettings(backend="auto", method="jun-ChS", basis="def2-SVP")
    )
    protocol = load_composite_protocol("junchs-gdv")
    assert resolved.backend == protocol.selector
    assert resolved.method == protocol.model
    assert resolved.basis == "jun-cc-pVTZ"
    assert resolved.gradient_mode == "hybrid"
    assert resolved.numerical_gradient_stencil == "forward"
    assert resolved.composite_protocol_id == protocol.protocol_id
    assert resolved.composite_protocol_sha256 == protocol.sha256

    action = link_optimize_action(
        project,
        backend=resolved.backend,
        run_dir=tmp_path / "run",
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method=resolved.method,
        basis=resolved.basis,
        gradient_mode=resolved.gradient_mode,
        numerical_gradient_stencil=resolved.numerical_gradient_stencil,
        composite_protocol_id=resolved.composite_protocol_id,
        composite_protocol_sha256=resolved.composite_protocol_sha256,
        initial_hessian_seed_executable=str(gdv),
        initialization_protocol=False,
    )
    command = action.request.command
    assert command[command.index("--backend") + 1] == "junchs-gdv"
    assert command[command.index("--initial-hessian-seed-backend") + 1] == "gdv"
    assert command[command.index("--initial-hessian-seed-executable") + 1] == str(gdv)
    assert "--initial-hessian-seed-route=# B3LYP/6-31G* Freq" in command
    assert "--method" not in command
    assert "--basis" not in command
    with pytest.raises(RuntimeError, match="identifier is absent"):
        link_optimize_action(
            project,
            backend="junchs-gdv",
            run_dir=tmp_path / "unbound-run",
            optimized_xyzin=tmp_path / "unbound.xyzin",
            method="jun-ChS",
            basis="jun-cc-pVTZ",
            initialization_protocol=False,
        )


def test_keymaker_composite_menu_defaults_and_ppcs2_choice() -> None:
    from matrix_gui.composite_menu import resolve_keymaker_composite_selection

    junchs = resolve_keymaker_composite_selection("jun-ChS")
    assert junchs is not None
    assert (junchs.selector, junchs.program, junchs.model) == (
        "l2-mp2-g16",
        "g16",
        "L2-MP2",
    )
    pcs2 = resolve_keymaker_composite_selection("PCS2")
    assert pcs2 is not None
    assert (pcs2.selector, pcs2.program) == ("pcs2-orca", "orca")
    junchs_molpro = resolve_keymaker_composite_selection("jun-ChS", "MOLPRO")
    assert junchs_molpro is not None
    assert (
        junchs_molpro.selector,
        junchs_molpro.program,
        junchs_molpro.gradient_mode,
    ) == ("junchs-molpro", "molpro", "analytic")
    l2_mp2 = resolve_keymaker_composite_selection("L2-MP2")
    assert l2_mp2 is not None
    assert (l2_mp2.selector, l2_mp2.program, l2_mp2.gradient_mode) == (
        "l2-mp2-g16",
        "g16",
        "hybrid",
    )
    l2_mp2_cfour = resolve_keymaker_composite_selection("L2-MP2", "CFOUR")
    assert l2_mp2_cfour is not None
    assert (l2_mp2_cfour.selector, l2_mp2_cfour.gradient_mode) == (
        "junchs-cfour",
        "analytic",
    )
    l2_f12 = resolve_keymaker_composite_selection("L2-F12")
    assert l2_f12 is not None
    assert (l2_f12.selector, l2_f12.program) == ("pcs2-orca", "orca")
    pl2_mp2 = resolve_keymaker_composite_selection("PL2-MP2")
    assert pl2_mp2 is not None
    assert (pl2_mp2.selector, pl2_mp2.program, pl2_mp2.basis, pl2_mp2.gradient_mode) == (
        "pl2-mp2-orca",
        "orca",
        "def2-TZVPP",
        "hybrid",
    )
    assert pl2_mp2.core_valence_exponential is False
    fast = resolve_keymaker_composite_selection("FL2")
    assert fast is not None
    assert (fast.selector, fast.program, fast.basis, fast.gradient_mode) == (
        "fast-molpro",
        "molpro",
        "def2-SVP",
        "hybrid",
    )
    assert fast.core_valence_exponential is True
    ppcs2_default = resolve_keymaker_composite_selection("PPCS2")
    assert ppcs2_default is not None
    assert (ppcs2_default.selector, ppcs2_default.implementation_key) == (
        "pl2-f12-orca",
        "dlpno-orca",
    )
    ppcs2_pno = resolve_keymaker_composite_selection("PPCS2", "PNO-MOLPRO")
    assert ppcs2_pno is not None
    assert (ppcs2_pno.selector, ppcs2_pno.program) == ("pl2-f12-molpro", "molpro")
    fpa_q5 = resolve_keymaker_composite_selection("FPA-Q5/T+CV")
    assert fpa_q5 is not None
    assert (fpa_q5.selector, fpa_q5.program, fpa_q5.gradient_mode) == (
        "fpa-q5-t-cv-molpro",
        "molpro",
        "analytic",
    )
    fpa_haq5 = resolve_keymaker_composite_selection("FPA-haQ5/haT+CV")
    assert fpa_haq5 is not None
    assert (fpa_haq5.selector, fpa_haq5.program, fpa_haq5.gradient_mode) == (
        "fpa-haq5-hat-cv-molpro",
        "molpro",
        "analytic",
    )
    with pytest.raises(ValueError, match="DLPNO/ORCA or PNO/MOLPRO"):
        resolve_keymaker_composite_selection("PPCS2", "LNO-MRCC")


def test_keymaker_resolves_ppcs2_mrcc_to_the_frozen_contract(tmp_path, monkeypatch):
    from matrix_gui.owner_engines.geometry_optimization import (
        GeometryOptimizationWorkflow,
        LinkOptimizationSettings,
    )
    from matrix_link import load_composite_protocol

    xyzin = tmp_path / "resolver-molecule.xyzin"
    xyzin.write_text(
        "1\nLINK optimizer\nH 0 0 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "resolver-workspace")

    executable = tmp_path / "dmrcc"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    orca = tmp_path / "orca"
    orca.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    orca.chmod(0o755)
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path),
        programs=(
            ExternalProgram("mrcc", "MRCC", "qm", str(executable), True),
            ExternalProgram("orca", "ORCA", "qm", str(orca), True),
        ),
        local_limits=MachineLimits(processors=8, memory_gb=32),
    )
    workflow = object.__new__(GeometryOptimizationWorkflow)
    monkeypatch.setattr(workflow, "_runtime_environment", lambda: environment)

    resolved = workflow.prepare_qm_settings(
        LinkOptimizationSettings(backend="mrcc", method="PPCS2", basis="def2-SVP")
    )
    protocol = load_composite_protocol("ppcs2-mrcc")

    assert resolved.backend == "ppcs2-mrcc"
    assert resolved.method == "PPCS2"
    assert resolved.basis == "jun-cc-pVTZ"
    assert resolved.gradient_mode == "hybrid"
    assert resolved.numerical_gradient_stencil == "forward"
    assert resolved.composite_protocol_id == protocol.protocol_id
    assert resolved.composite_protocol_sha256 == protocol.sha256
    assert resolved.executable == str(executable)

    oracle_zaff = link_optimize_action(
        project,
        backend="zaff",
        run_dir=tmp_path / "oracle-zaff-run",
        optimized_xyzin=tmp_path / "oracle-zaff-optimized.xyzin",
        initialization_protocol=False,
    )
    assert "zaff" in oracle_zaff.request.command
    assert "--force-field" not in oracle_zaff.request.command

    library = tmp_path / "zaff-library.json"
    library.write_text(
        '{"entries":[],"schema":"matrix.zaff.force_field_library.v1"}\n',
        encoding="utf-8",
    )
    library_zaff = link_optimize_action(
        project,
        backend="zaff",
        zaff_library=library,
        run_dir=tmp_path / "library-zaff-run",
        optimized_xyzin=tmp_path / "library-zaff-optimized.xyzin",
        initialization_protocol=False,
    )
    assert library_zaff.request.command[
        library_zaff.request.command.index("--zaff-library") + 1
    ] == str(library)

    remote = link_optimize_action(
        project,
        backend="xtb",
        execution="remote",
        remote_host="oracle",
        remote_root="~/matrix-source",
        remote_poll_seconds=30,
        run_dir=tmp_path / "remote-run",
        optimized_xyzin=tmp_path / "remote-optimized.xyzin",
    )
    assert remote.request.command[1:3] == ("-m", "matrix_gui.remote_link")
    assert "oracle" in remote.request.command
    assert "~/matrix-source" in remote.request.command
    assert remote.request.parameters["execution"] == "remote"

    from matrix_core.cli import build_parser as build_matrix_parser

    parsed = build_matrix_parser().parse_args(
        [
            "link",
            "optimize",
            str(xyzin),
            "--run-dir",
            str(tmp_path / "parse-only"),
            "--engine-command",
            "evaluator {xyz} {result}",
            "--core-valence-exponential",
        ]
    )
    assert parsed.core_valence_exponential is True
    assert parsed.backtransform_continuation_step == pytest.approx(0.12)
    assert parsed.backtransform_max_substeps == 32


def test_remote_link_monitor_fetches_persistent_background_result(tmp_path, monkeypatch):
    source = tmp_path / "source.xyzin"
    source.write_text("1\nremote LINK\nH 0 0 0\n", encoding="utf-8")
    basis_file = tmp_path / "custom-H.g94"
    basis_file.write_text("****\nH 0\nS 1 1.0\n1.0 1.0\n****\n", encoding="utf-8")
    run_dir = tmp_path / "remote-run"
    optimized = tmp_path / "optimized.xyzin"
    commands: list[tuple[str, ...]] = []
    environment_fetches = 0
    _authorize_remote_link(monkeypatch, tmp_path, source)
    backend_launcher = {
        "executable": "/cluster/envs/nwchem/bin/nwchem",
        "runner": "/cluster/bin/micromamba",
        "arguments": ["run", "-n", "nwchem", "{executable}"],
    }

    def fake_runner(command, **_kwargs):
        nonlocal environment_fetches
        command = tuple(str(item) for item in command)
        commands.append(command)
        stdout = ""
        if command[0] == "ssh":
            script = command[-1]
            if "&& pwd" in script:
                stdout = "/remote/matrix\n"
            elif "nohup bash" in script:
                stdout = "4321\n"
            elif "kill -0" in script:
                stdout = "FINISHED 0\n"
        elif command[0] == "scp" and ":" not in command[-1]:
            destination = Path(command[-1])
            remote_source = command[-2]
            if remote_source.endswith("/environment.log"):
                environment_fetches += 1
                if environment_fetches == 1:
                    return subprocess.CompletedProcess(
                        command,
                        255,
                        stdout="",
                        stderr="Connection reset by peer",
                    )
            if remote_source.endswith("/run/."):
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "optimizer_summary.json").write_text(
                    '{"schema":"matrix.link.optimizer.summary.v1","converged":true}\n',
                    encoding="utf-8",
                )
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text("fetched\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    result = run_remote_link_optimization(
        source,
        run_dir=run_dir,
        optimized_xyzin=optimized,
        host="oracle",
        remote_root="~/matrix",
        backend="et",
        basis="custom-H",
        basis_file=basis_file,
        backend_launcher=backend_launcher,
        stationary_point="transition-state",
        initialization_protocol=True,
        poll_seconds=1.0,
        runner=fake_runner,
        sleeper=lambda _seconds: None,
    )

    assert result.exit_code == 0
    assert environment_fetches == 2
    assert optimized.is_file()
    assert (run_dir / "optimizer_summary.json").is_file()
    assert (run_dir / "remote-link.json").is_file()
    initialization_request = json.loads(
        (run_dir / "remote-initialization-request.json").read_text(encoding="utf-8")
    )
    optimizer_settings = initialization_request["optimizer_settings"]
    assert optimizer_settings["compute_final_hessian"] is True
    assert optimizer_settings["require_exact_final_hessian"] is False
    assert optimizer_settings["verify_irc"] is False
    assert initialization_request["final_backend"]["basis"] == "custom-H"
    assert initialization_request["final_backend"]["basis_file"].endswith(
        "/basis/custom-H.g94"
    )
    assert initialization_request["final_backend"]["launcher"] == backend_launcher
    assert any(command[0] == "ssh" and "nohup bash" in command[-1] for command in commands)
    assert any(
        command[0] == "scp"
        and str(basis_file) in command
        and command[-1].endswith("/basis/custom-H.g94")
        for command in commands
    )
    submission = next(
        command[-1] for command in commands if command[0] == "ssh" and "nohup bash" in command[-1]
    )
    assert "initialization-request.json" in submission
    assert CALCULATION_AUTHORIZATION_BUNDLE_ENV in submission


def test_remote_link_failure_fetches_diagnostics_without_requiring_run_artifacts(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.xyzin"
    source.write_text("1\nremote LINK failure\nH 0 0 0\n", encoding="utf-8")
    run_dir = tmp_path / "remote-run"
    optimized = tmp_path / "optimized.xyzin"
    commands: list[tuple[str, ...]] = []
    _authorize_remote_link(monkeypatch, tmp_path, source)

    def fake_runner(command, **_kwargs):
        command = tuple(str(item) for item in command)
        commands.append(command)
        stdout = ""
        if command[0] == "ssh":
            script = command[-1]
            if "&& pwd" in script:
                stdout = "/remote/matrix\n"
            elif "nohup bash" in script:
                stdout = "4321\n"
            elif "kill -0" in script:
                stdout = "FINISHED 2\n"
        elif command[0] == "scp" and command[-2].endswith("/link.log"):
            destination = Path(command[-1])
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("backend failed\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    with pytest.raises(RemoteLinkError, match="exited with status 2"):
        run_remote_link_optimization(
            source,
            run_dir=run_dir,
            optimized_xyzin=optimized,
            host="oracle",
            remote_root="~/matrix",
            backend="gdv",
            poll_seconds=1.0,
            runner=fake_runner,
            sleeper=lambda _seconds: None,
        )

    assert (run_dir / "link.log").read_text(encoding="utf-8") == "backend failed\n"
    assert any(command[0] == "scp" and command[-2].endswith("/run/.") for command in commands)


def test_remote_link_rejects_unauthorized_submission_before_ssh(tmp_path):
    source = tmp_path / "source.xyzin"
    source.write_text("1\nremote LINK\nH 0 0 0\n", encoding="utf-8")
    commands = []

    def fake_runner(command, **_kwargs):
        commands.append(tuple(command))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with pytest.raises(CalculationLaunchError, match="specifically authorized"):
        run_remote_link_optimization(
            source,
            run_dir=tmp_path / "run",
            optimized_xyzin=tmp_path / "optimized.xyzin",
            host="oracle",
            remote_root="~/matrix",
            backend="xtb",
            runner=fake_runner,
        )

    assert commands == []


def test_oracle_and_link_windows_show_application_controls(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from matrix_gui.windows import create_tool_window

    app = QApplication.instance() or QApplication([])
    xyzin = tmp_path / "gui.xyzin"
    xyzin.write_text(
        "1\nGUI controls\nH 0 0 0\n"
        "#PRIMITIVES\nSCHEMA oracle.xyz.primitives.v1\n"
        "#SYNTHONS\nSCHEMA oracle.xyz.synthons.v1\n"
        "#CARTESIAN_HESSIAN\nSCHEMA oracle.xyz.cartesian_hessian.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    oracle = create_tool_window(matrix_tool_window("oracle"), project, lambda _action: None)
    link = create_tool_window(matrix_tool_window("link"), project, lambda _action: None)

    assert oracle.refinement_cv.isChecked()
    assert oracle.refinement_conjugation.isChecked()
    assert oracle.refinement_hbond.isChecked()
    assert oracle.refinement_button.isEnabled()
    assert oracle.architect_button.isEnabled()
    assert oracle.architect_workers.value() == 0
    assert oracle.architect_output.text().endswith("gui.zaff.json")
    assert "Cartesian Hessian is available" in oracle.accuracy_status.text()
    assert not link.optimizer_cv_exponential.isChecked()
    assert link.optimizer_backend.findText("zaff") >= 0
    assert link.optimizer_backend.findText("architect") == -1
    assert link.optimizer_backend.findText("zaff") >= 0
    assert not link.optimizer_force_field.isEnabled()
    assert link.optimizer_backtransform_step.value() == pytest.approx(0.12)
    assert link.optimizer_backtransform_substeps.value() == 32
    link.optimizer_cv_exponential.setChecked(True)
    assert "CV exponential E/G/H will be added" in link.optimizer_status.text()
    assert "finite torsion/fragment predictors" in link.optimizer_status.text()

    oracle.close()
    link.close()
    app.processEvents()


def test_smith_window_and_motion_viewer_expose_operational_tabs_and_sonic_menu(
    tmp_path, monkeypatch
):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_gui.motion_viewer import MotionViewerDialog
    from matrix_gui.windows import create_tool_window
    from matrix_smith import write_gicforge_build_sections, write_sonic_diagnostics

    app = QApplication.instance() or QApplication([])
    source = (
        Path(__file__).resolve().parents[1] / "tests/fixtures/test_molecules/molecules/h2ocart.inp"
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False, local_salc=True)
    write_sonic_diagnostics(xyzin)
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    smith = create_tool_window(matrix_tool_window("smith"), project, lambda _action: None)
    assert [smith.tabs.tabText(index) for index in range(smith.tabs.count())] == [
        "Build ESALC",
        "Local symmetry",
        "Motions",
        "Gaussian 16",
    ]
    assert smith.viewer_source.count() == 3
    assert smith.motion_metric.count() == 2
    assert smith.motion_mass_source.count() == 5
    assert 1 <= smith.motion_topology_workers.value() <= smith.motion_topology_workers.maximum()
    assert smith.motion_auto_workers.isChecked()
    assert smith.motion_topology_cache.isChecked()
    assert "recommended" in smith.motion_auto_workers.text()
    assert not smith.cancel_motions_button.isEnabled()
    assert smith.open_motions_button.isEnabled()

    fake_record = SimpleNamespace(
        job_id="smith-motion-test",
        status=JobStatus.RUNNING,
        progress_current=0,
        progress_total=0,
        progress_detail="",
        message="",
    )
    cancelled: list[str] = []
    smith.submit_action = lambda _action: fake_record
    smith.job_record_action = lambda _job_id: fake_record
    smith.cancel_job_action = lambda job_id: cancelled.append(job_id) is None or True
    smith._regenerate_motions()
    fake_record.progress_current = 2
    fake_record.progress_total = 3
    fake_record.progress_detail = "SONIC 2 topology verified"
    smith._poll_motion_job()
    assert smith.motion_progress.value() == 2
    assert "2/3" in smith.motion_progress.format()
    assert smith.cancel_motions_button.isEnabled()
    smith._cancel_motion_job()
    assert cancelled == ["smith-motion-test"]
    fake_record.status = JobStatus.CANCELLED
    smith._poll_motion_job()
    assert smith.motion_job_id is None
    assert "restart cache retained" in smith.motion_progress_detail.text()

    viewer = MotionViewerDialog(xyzin)
    viewer.show()
    app.processEvents()
    assert viewer.motion_choice.count() == 3
    assert viewer.motion_choice.itemData(0).startswith("GIC")
    assert viewer.filter_count.text() == "3 / 3"
    family = viewer.collection.motions[0].family
    viewer.family_filter.setCurrentIndex(viewer.family_filter.findData(family))
    assert 0 < viewer.motion_choice.count() <= 3
    assert all(
        viewer.collection.motions[index].family == family
        for index in viewer._visible_motion_indices
    )
    viewer.family_filter.setCurrentIndex(0)
    assert viewer.domain_filter.count() > 1
    viewer.symmetry_filter.setCurrentIndex(viewer.symmetry_filter.findData("local-total"))
    assert viewer.motion_choice.count() == 2
    assert all(
        viewer.collection.motions[index].locally_totally_symmetric
        for index in viewer._visible_motion_indices
    )
    viewer.symmetry_filter.setCurrentIndex(0)
    reference = viewer.canvas.coordinates().copy()
    viewer.phase.setValue(100)
    assert not np.allclose(viewer.canvas.coordinates(), reference)
    assert np.max(np.linalg.norm(viewer.canvas.coordinates() - reference, axis=1)) == pytest.approx(
        0.15
    )
    viewer.amplitude.setValue(0.22)
    assert np.max(np.linalg.norm(viewer.canvas.coordinates() - reference, axis=1)) == pytest.approx(
        0.22
    )
    assert "conditioning=" in viewer.detail.text()
    viewer.vectors.setChecked(True)
    assert viewer.canvas.show_vectors

    viewer.close()
    smith.close()
    app.processEvents()


@pytest.mark.parametrize("tool", ("ORACLE", "SMITH", "LINK", "MORPHEUS", "TRINITY"))
def test_extracted_tool_windows_start_offscreen(tmp_path, monkeypatch, tool):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

    assert (
        run_matrix_gui(
            [tool, "--workdir", str(tmp_path / f"workspace-{tool.lower()}"), "--smoke-test"]
        )
        == 0
    )


def test_morpheus_and_trinity_windows_build_service_commands(tmp_path):
    xyzin = tmp_path / "consumer.xyzin"
    xyzin.write_text(
        "1\nconsumer contracts\nH 0 0 0\n"
        "#BASIC\nSCHEMA oracle.xyz.basic.v1\n"
        "#ISOTOPOLOGUES\nSCHEMA oracle.xyz.isotopologues.v1\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n"
        "#CARTESIAN_HESSIAN\nSCHEMA matrix.xyz.cartesian_hessian.v1\n"
        "#QFF\nSCHEMA matrix.xyz.qff.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    morpheus = morpheus_fit_action(
        project,
        outdir=tmp_path / "morpheus",
        robust_loss="huber",
        final_validation=True,
    )
    gf = trinity_gf_action(
        project,
        report=tmp_path / "gf.txt",
        csv_dir=tmp_path / "gf-csv",
        symmetry_blocks=True,
    )
    vpt = trinity_vpt2_vci_action(
        project,
        run_dir=tmp_path / "vpt",
        roots=12,
    )

    assert _matrix_args(morpheus.request.command)[0] == "semiexp"
    assert "--final-validation" in morpheus.request.command
    assert _matrix_args(gf.request.command)[0] == "gf"
    assert "--symmetry-blocks" in gf.request.command
    assert _matrix_args(vpt.request.command)[0] == "vpt2-vci"
    assert vpt.request.parameters["roots"] == 12


def test_spectroscopy_and_state_counting_windows_build_service_commands(tmp_path):
    xyzin = tmp_path / "spectroscopy.xyzin"
    xyzin.write_text(
        "1\nspectroscopy contracts\nH 0 0 0\n"
        "#BASIC\nSCHEMA=oracle.xyz.basic.v1\n"
        "#ROTATIONAL\nSCHEMA=oracle.xyz.rotational.v1\n"
        "#VIBRATIONAL\nSCHEMA=oracle.xyz.vibrational.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")

    rotational = rotational_analysis_action(project, report=tmp_path / "rot.txt")
    rotspec = rotational_spectrum_action(
        project, csv=tmp_path / "rot.csv", plot=tmp_path / "rot.svg", j_max=20
    )
    lines = tmp_path / "assigned.csv"
    lines.write_text("frequency_MHz,uncertainty_MHz\n10000,0.1\n", encoding="utf-8")
    lock_fit = lock_spectral_fit_action(
        project,
        lines=lines,
        vary="A, B, C",
        result=tmp_path / "fit.json",
        fitted_xyzin=tmp_path / "fitted.xyzin",
    )
    lam_surface = tmp_path / "multi-lam-surface.npz"
    lam_surface.write_bytes(b"surface-placeholder")
    lock_lam = lock_lam_rotation_action(
        project,
        surface=lam_surface,
        result=tmp_path / "lam-levels.json",
        lines=tmp_path / "lam-lines.csv",
        j_max=12,
        lam_states=18,
        workers=4,
    )
    qm_seed = tmp_path / "qm-seed.json"
    qm_seed.write_text("{}")
    qm_lines = tmp_path / "qm-lines.json"
    qm_lines.write_text("[]")
    lock_qm = lock_qm_seed_action(
        project, seed=qm_seed, observations=qm_lines,
        request=tmp_path / "qm-fit-request.json", lam_states=24,
        validation_fraction=0.25, workers=4,
    )
    fit_result = tmp_path / "previous-fit.json"
    fit_result.write_text("{}")
    model = tmp_path / "effective-model.json"
    model.write_text("{}")
    fit_request = tmp_path / "effective-fit.json"
    fit_request.write_text("{}")
    lock_prediction = lock_predict_action(
        project, fit_result=fit_result, result=tmp_path / "prediction.json",
        lines=tmp_path / "prediction.csv", dipole_debye=(1.0, 0.0, 0.0),
    )
    lock_fields = lock_fields_action(
        project, model=model, result=tmp_path / "fields.json",
        lines=tmp_path / "fields.csv", dipole_debye=(1.0, 0.0, 0.0),
        electric_field_v_cm=100.0, magnetic_field_t=0.001,
    )
    lock_rovibronic = lock_rovibronic_action(
        project, model=model, result=tmp_path / "rovibronic.json",
        lines=tmp_path / "rovibronic.csv",
    )
    lock_variational = lock_variational_rovibronic_action(
        project, model=model, result=tmp_path / "variational.json",
        j_min=0.5, j_max=3.5, levels_per_block=20,
    )
    lock_effective = lock_effective_fit_action(
        project, model=model, fit_request=fit_request, result=tmp_path / "effective.json",
        fitted_model=tmp_path / "fitted-model.json",
    )
    vibspec = vibrational_spectrum_action(
        project, csv=tmp_path / "ir.csv", plot=tmp_path / "ir.svg"
    )
    thermo = thermochemistry_action(project, report=tmp_path / "thermo.txt")
    vibdos = vibrational_dos_action(
        project,
        out=tmp_path / "vib.dat",
        q_out=tmp_path / "vib_q.dat",
        number_out=tmp_path / "n_vib.dat",
    )
    rovibdos = rovibrational_dos_action(
        project,
        out=tmp_path / "rovib.dat",
        rot_out=tmp_path / "rot.dat",
        q_out=tmp_path / "rovib_q.dat",
        number_out=tmp_path / "n_rovib.dat",
    )

    assert _matrix_args(rotational.request.command)[:2] == ("rovib", "rotational")
    assert _matrix_args(rotspec.request.command)[:2] == ("lock", "rotor-spectrum")
    assert _matrix_args(lock_fit.request.command)[:2] == ("lock", "fit")
    assert _matrix_args(lock_lam.request.command)[:2] == ("lock", "lam-rotation")
    assert lock_lam.request.parameters["lam_states"] == 18
    assert _matrix_args(lock_qm.request.command)[:2] == ("lock", "qm-seed")
    assert "--validation-fraction" in lock_qm.request.command
    assert lock_fit.request.parameters["vary"] == ["A", "B", "C"]
    assert "--catalog" in lock_fit.request.command
    assert "--plot" in lock_fit.request.command
    assert _matrix_args(lock_prediction.request.command)[:2] == ("lock", "predict")
    assert _matrix_args(lock_fields.request.command)[:2] == ("lock", "fields")
    assert _matrix_args(lock_rovibronic.request.command)[:2] == ("lock", "rovibronic")
    assert _matrix_args(lock_variational.request.command)[:2] == (
        "lock", "variational-rovibronic"
    )
    assert _matrix_args(lock_effective.request.command)[:2] == ("lock", "fit-effective")
    assert _matrix_args(vibspec.request.command)[:2] == ("rovib", "vib-spectrum")
    assert _matrix_args(thermo.request.command)[0] == "thermo"
    assert _matrix_args(vibdos.request.command)[:2] == ("rovib", "dos")
    assert _matrix_args(rovibdos.request.command)[:2] == ("rovib", "dos-rovib")


def test_gui_builds_single_reaction_network_ready_kinetics_command(tmp_path):
    reactant = tmp_path / "reactant.xyzin"
    transition_state = tmp_path / "ts.xyzin"
    reactant.write_text("1\nreactant\nH 0 0 0\n#VIBRATIONAL\nfreq_cm1=100\n", encoding="utf-8")
    transition_state.write_text(
        "1\nts\nH 0 0 0\n#VIBRATIONAL\nfreq_cm1=-900 120\n", encoding="utf-8"
    )
    reactant_dos = tmp_path / "reactant.dos"
    ts_dos = tmp_path / "ts.dos"
    reactant_dos.write_text("# format: E_cm1 log_g\n25 0\n", encoding="utf-8")
    ts_dos.write_text("# format: E_cm1 log_g\n25 0\n", encoding="utf-8")
    project = open_matrix_project(reactant, workdir=tmp_path / "workspace")

    action = single_reaction_kinetics_action(
        project,
        transition_state_xyzin=transition_state,
        reactant_dos=reactant_dos,
        transition_state_dos=ts_dos,
        barrier_cm1=1000.0,
        rrkm_out=tmp_path / "R1.csv",
        manifest=tmp_path / "network.json",
        report=tmp_path / "R1.report",
        tunneling="wigner",
    )

    assert _matrix_args(action.request.command)[:2] == ("kinetics", "single")
    assert "--barrier-cm1" in action.request.command
    assert action.target_xyzin == reactant


def test_keymaker_exploration_view_analyzes_common_ga_mc_md_archive(tmp_path):
    from matrix_gui.owner_engines.exploration_view import analyze_exploration_archive

    archive = tmp_path / "exploration.npz"
    np.savez_compressed(
        archive,
        sampler=np.asarray("GENETIC_ALGORITHM"),
        active_variable_values=np.asarray([[-3.13, 0.1], [3.13, 0.12], [0.0, 0.85], [0.03, 0.82]]),
        bounds=np.asarray([[-np.pi, np.pi], [0.0, 1.0]]),
        periodic_indices=np.asarray([0]),
        energy_kcal_per_mol=np.asarray([0.0, 0.2, 1.0, 0.9]),
        objective_values=np.asarray([[0.0, 2.0], [0.2, 1.8], [1.0, 0.0], [0.9, 0.1]]),
    )

    result = analyze_exploration_archive(archive, maximum_representatives=4)

    assert result["analysis_backend"] == "CYPHER"
    assert result["sampler"] == "GENETIC_ALGORITHM"
    assert result["sample_count"] == 4
    assert result["selected_count"] >= 2
    assert len(result["points"]) == 4


def test_sentinel_general_archive_merges_permuted_fragments_by_rmsd():
    from matrix_cypher import reduce_structural_ensemble

    elements = ("N", "H", "O", "H", "H", "O", "H", "H")
    reference = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.7, 0.0],
            [0.7, 3.2, 0.0],
            [-0.7, 3.2, 0.0],
            [3.0, 0.0, 0.0],
            [3.7, 0.5, 0.0],
            [2.3, 0.5, 0.0],
        ]
    )
    permuted = reference.copy()
    permuted[2:5], permuted[5:8] = reference[5:8], reference[2:5]
    permuted[[3, 4]] = permuted[[4, 3]]
    distinct = reference.copy()
    distinct[5:8, 0] += 3.0
    structures = np.asarray([reference, permuted, distinct])

    reduction = reduce_structural_ensemble(
        elements,
        structures,
        np.asarray([1.0, 0.0, 2.0]),
        partition_signatures=np.zeros((3, 1), dtype=int),
        equivalent_fragment_groups=[[[3, 4, 5], [6, 7, 8]]],
        rmsd_threshold_angstrom=0.35,
    )

    assert reduction.representative_indices.tolist() == [1, 2]
    assert reduction.assignment.tolist() == [0, 0, 1]


def test_cypher_reduces_optimized_records_with_identical_fragment_exchange(tmp_path):
    from matrix_cypher import reduce_optimized_structure_records

    solute = tmp_path / "solute.xyz"
    water = tmp_path / "water.xyz"
    solute.write_text("2\nNH\nN 0 0 0\nH 0 1 0\n", encoding="utf-8")
    water.write_text(
        "3\nwater\nO 0 0 0\nH 0.7 0.5 0\nH -0.7 0.5 0\n",
        encoding="utf-8",
    )
    elements = ("N", "H", "O", "H", "H", "O", "H", "H")
    reference = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.7, 0.0],
            [0.7, 3.2, 0.0],
            [-0.7, 3.2, 0.0],
            [3.0, 0.0, 0.0],
            [3.7, 0.5, 0.0],
            [2.3, 0.5, 0.0],
        ]
    )
    permuted = reference.copy()
    permuted[2:5], permuted[5:8] = reference[5:8], reference[2:5]
    permuted[[3, 4]] = permuted[[4, 3]]
    distinct = reference.copy()
    distinct[5:8, 0] += 3.0
    records = [
        {
            "cluster": 0,
            "population": 2,
            "energy_hartree": -10.0,
            "elements": elements,
            "coordinates_angstrom": reference,
        },
        {
            "cluster": 1,
            "population": 3,
            "energy_hartree": -10.1,
            "elements": elements,
            "coordinates_angstrom": permuted,
        },
        {
            "cluster": 2,
            "population": 4,
            "energy_hartree": -9.0,
            "elements": elements,
            "coordinates_angstrom": distinct,
        },
    ]

    reduction = reduce_optimized_structure_records(
        records,
        [
            {"xyz_path": str(solute), "count": 1},
            {"xyz_path": str(water), "count": 2},
        ],
    )

    assert reduction.applied is True
    assert reduction.original_count == 3
    assert reduction.unique_count == 2
    assert reduction.records[0]["cluster"] == 1
    assert reduction.records[0]["population"] == 5
    assert reduction.records[0]["cypher_member_clusters"] == [0, 1]


def test_cypher_reduces_backend_records_using_atoms_and_physical_energy(tmp_path):
    from matrix_cypher import reduce_optimized_structure_records

    molecule = tmp_path / "molecule.xyz"
    molecule.write_text("2\nH2\nH 0 0 0\nH 0.7 0 0\n", encoding="utf-8")
    reference = np.asarray([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    records = [
        {
            "point_id": "higher",
            "atoms": ["H", "H"],
            "coordinates_angstrom": reference.tolist(),
            "physical_energy_hartree": -1.0,
        },
        {
            "point_id": "lower",
            "atoms": ["H", "H"],
            "coordinates_angstrom": (reference + 0.01).tolist(),
            "physical_energy_hartree": -1.1,
        },
    ]

    reduction = reduce_optimized_structure_records(
        records,
        [{"xyz_path": str(molecule), "count": 1}],
        rmsd_threshold_angstrom=0.05,
    )

    assert reduction.applied is True
    assert reduction.unique_count == 1
    assert reduction.records[0]["point_id"] == "lower"
    assert reduction.records[0]["cypher_member_count"] == 2


def test_keymaker_exploration_preview_exposes_shared_cv_bias_contract():
    from matrix_gui.owner_engines.exploration_view import exploration_preview

    md = exploration_preview(
        {
            "sampler": "MD",
            "steps": 2000,
            "walkers": 4,
            "collective_variable_count": 2,
            "enhanced_sampling": "well-tempered-metadynamics",
        }
    )
    assert md["collective_variable_contract"] == "shared"
    assert md["enhanced_sampling"] == "well-tempered-metadynamics"
    assert md["maximum_evaluations"] == 8000

    mc = exploration_preview(
        {
            "sampler": "MC",
            "steps": 100,
            "walkers": 8,
            "collective_variable_count": 1,
            "enhanced_sampling": "umbrella",
        }
    )
    assert mc["enhanced_sampling"] == "umbrella"
    with pytest.raises(ValueError, match="incompatible"):
        exploration_preview(
            {
                "sampler": "MC",
                "steps": 100,
                "walkers": 1,
                "collective_variable_count": 1,
                "enhanced_sampling": "well-tempered-metadynamics",
            }
        )


def test_keymaker_launches_the_executable_mifune_workflow(tmp_path, monkeypatch):
    from matrix_gui.owner_engines.exploration_view import launch_dynamics_exploration

    initial = tmp_path / "initial.npz"
    config = tmp_path / "metadynamics.json"
    output = tmp_path / "trajectory.npz"
    initial.write_bytes(b"npz-placeholder")
    config.write_text("{}", encoding="utf-8")
    calls = {}

    class Process:
        pid = 7342

    def fake_popen(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr("matrix_gui.owner_engines.exploration_view.subprocess.Popen", fake_popen)
    result = launch_dynamics_exploration(
        {
            "sampler": "MD",
            "initial_state": str(initial),
            "config": str(config),
            "evaluator_factory": "backend:build",
            "output": str(output),
        }
    )
    assert result["pid"] == 7342
    assert calls["command"][1:4] == ["-m", "matrix_mifune.cli", "run"]
    assert "--evaluator-factory" in calls["command"]
    assert calls["kwargs"]["start_new_session"]
    job = json.loads((tmp_path / "trajectory.npz.job.json").read_text(encoding="utf-8"))
    assert job["status"] == "running"
