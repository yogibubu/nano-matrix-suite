from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import matrix_gui
from matrix_chem import build_topology_objects, read_geometry
from matrix_chem.topology.elements import atomic_number
from matrix_smith import cremer_pople_cartesian_components
from matrix_core import authorize_calculation_launch
import numpy as np
import pytest

from matrix_gui.keymaker import (
    GUIDED_PHASES,
    KEYMAKER_SCHEMA,
    KeymakerSession,
    end_to_end_workflow_catalog,
    suggested_workflow_request,
)
from matrix_gui.keymaker_cli import run as run_keymaker_cli


def test_keymaker_cli_routes_hdcpt2_without_variational_solver(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_hdcpt2(field, run_dir, *, harmonic_modes, temperature_kelvin, workers):
        calls.append((field, run_dir, harmonic_modes, temperature_kelvin, workers))
        return {"fundamentals_cm-1": [100.0, 200.0]}

    monkeypatch.setattr("matrix_vpt2_vci.run_gfn2_zaff_hdcpt2", fake_hdcpt2)
    field = tmp_path / "field.json"
    run_dir = tmp_path / "hdcpt2"
    assert run_keymaker_cli([
        "--run-hdcpt2-gfn2-zaff", "--zaff-field", str(field),
        "--hdcpt2-run-dir", str(run_dir), "--hdcpt2-harmonic-mode", "1",
    ]) == 0
    assert calls == [(field, run_dir, (0,), None, 1)]
    assert "2 fundamentals" in capsys.readouterr().out
from matrix_gui.owner_engines.geometry_optimization import (
    GeometryOptimizationWorkflow,
    LinkOptimizationSettings,
)
from matrix_gui.owner_engines.geometry_optimization import (
    _validate_link_optimizer_summary,
)
from matrix_gui.structure_to_sonic import StructureToSonicWorkflow
from matrix_gui.semiexperimental_refinement import DELIVERY_FILES, MsrRefinementWorkflow
from matrix_morpheus.msr_import import msr_geometry_policy, read_msr_legacy_input
from matrix_gui.owner_engines.ring_reconstruction import (
    RING_RECONSTRUCTION_SCHEMA,
    RingReconstructionSettings,
    RingReconstructionWorkflow,
    _json_safe,
    audit_tetrahedral_orientation,
)


def test_keymaker_avatar_is_packaged_as_vector_and_raster():
    assets = Path(matrix_gui.__file__).resolve().parent / "assets"
    assert (assets / "keymaker.svg").is_file()
    assert (assets / "keymaker.png").read_bytes().startswith(b"\x89PNG")


def test_keymaker_accepts_approximate_index_one_ts_and_keeps_certification_separate():
    summary = {
        "schema": "matrix.link.optimizer.summary.v1",
        "status": "converged_transition_state",
        "converged": True,
        "stationary_point": "transition_state",
        "final_hessian_index": 1,
        "exact_final_hessian": False,
    }

    _validate_link_optimizer_summary(
        summary,
        expected_stationary_point="transition_state",
    )
    with pytest.raises(RuntimeError, match="approximate index-one"):
        _validate_link_optimizer_summary(
            {**summary, "final_hessian_index": 2},
            expected_stationary_point="transition_state",
        )


def test_keymaker_validates_fetched_remote_symmetry_manifest_by_basename(tmp_path):
    manifest = tmp_path / "link_runtime_method_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "symmetry_verification": (
                    "validated_frozen_initial_group_and_per_iteration_gradient_projection"
                ),
                "optimizer_settings": {
                    "fd_totally_symmetric_only": True,
                    "symmetrize_analytic_gradients": True,
                },
            }
        ),
        encoding="utf-8",
    )
    summary_path = tmp_path / "optimizer_summary.json"
    summary = {
        "schema": "matrix.link.optimizer.summary.v1",
        "status": "converged_gaussian",
        "converged": True,
        "stationary_point": "minimum",
        "runtime_method_manifest": (
            "/remote/scratch/job/run/link_runtime_method_manifest.json"
        ),
        "iterations": [
            {"symmetry_status": "frozen_initial_group_gradient_projection"}
        ],
    }

    _validate_link_optimizer_summary(
        summary,
        expected_stationary_point="minimum",
        expected_point_group="C2v",
        summary_path=summary_path,
    )


def test_keymaker_proposes_canonical_end_to_end_workflows_and_morpheus_request():
    catalog = end_to_end_workflow_catalog()
    assert any(key == "msr_semiexperimental_refinement" for key, _title, _description in catalog)
    assert any(key == "semiexperimental_refinement" for key, _title, _description in catalog)
    assert any(
        key == "hybrid_anharmonic_spectroscopy" for key, _title, _description in catalog
    )
    assert any(key == "ring_reconstruction" for key, _title, _description in catalog)

    request = suggested_workflow_request("msr_semiexperimental_refinement")
    assert "[ABSOLUTE PATH TO THE .msr.inp FILE]" in request
    assert "free fit" in request
    assert "constrained fit" in request
    assert "0.003 angstrom" in request
    assert "must not be recalculated" in request

    hybrid = suggested_workflow_request("hybrid_anharmonic_spectroscopy")
    assert "hybrid DVR/GVPT2" in hybrid
    assert "Stop if the path assignment is ambiguous" in hybrid

    reconstruction = suggested_workflow_request("ring_reconstruction")
    assert "single-anchor component" in reconstruction
    assert "spiro-connected ring" in reconstruction
    assert "proper rotation" in reconstruction


def test_keymaker_cli_lists_workflows_and_suggests_morpheus_request(capsys):
    assert run_keymaker_cli(["--list-workflows"]) == 0
    assert "msr_semiexperimental_refinement" in capsys.readouterr().out

    assert run_keymaker_cli(
        ["--suggest-request", "msr_semiexperimental_refinement"]
    ) == 0
    output = capsys.readouterr().out
    assert "[ABSOLUTE PATH TO THE .msr.inp FILE]" in output
    assert "0.003 angstrom" in output


def test_keymaker_runs_complete_substituted_ring_reconstruction(tmp_path, capsys):
    source = tmp_path / "methylcyclohexane.smi"
    source.write_text("CC1CCCCC1 methylcyclohexane\n", encoding="utf-8")
    geometry = read_geometry(source)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _cg, _dg, ringset, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    ring = tuple(ringset.rings[0].atoms)
    target = cremer_pople_cartesian_components(
        geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
    )
    state = RingReconstructionWorkflow().run(
        RingReconstructionSettings(
            source=source,
            target_cp_components=tuple(target),
            output_dir=tmp_path / "reconstruction",
        )
    )

    assert state.accepted
    assert state.topology_preserved
    assert state.substituent_components
    assert state.substituent_rigidity_error_angstrom < 1.0e-10
    assert state.stereochemistry_preserved
    assert state.maximum_molecular_bond_error_angstrom < 1.0e-9
    payload = json.loads(state.manifest.read_text(encoding="utf-8"))
    assert payload["schema"] == RING_RECONSTRUCTION_SCHEMA
    assert payload["accepted"] is True
    assert payload["orchestration"][0].startswith("ORACLE")
    assert payload["orchestration"][-1].startswith("ORACLE")

    cli_output = tmp_path / "cli-reconstruction"
    assert run_keymaker_cli(
        [
            "--structure",
            str(source),
            "--ring-target-cp=" + ",".join(f"{value:.16g}" for value in target),
            "--ring-output-dir",
            str(cli_output),
            "--json",
        ]
    ) == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["accepted"] is True
    assert Path(cli_payload["manifest"]).is_file()


@pytest.mark.parametrize(
    ("system", "smiles"),
    (
        ("fused-aromatic", "c1ccc2ccccc2c1"),
        ("decalin", "C1CCC2CCCCC2C1"),
        ("norbornane", "C1CC2CCC1C2"),
    ),
)
def test_keymaker_reconstructs_fused_and_bridged_ring_systems_coupled(
    tmp_path, system, smiles
):
    source = tmp_path / f"{system}.smi"
    source.write_text(f"{smiles} {system}\n", encoding="utf-8")
    geometry = read_geometry(source)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _cg, _graph, ringset, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    ring = tuple(int(atom) for atom in ringset.rings[0].atoms)
    reference = cremer_pople_cartesian_components(
        geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
    )
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    state = RingReconstructionWorkflow().run(
        RingReconstructionSettings(
            source=source,
            target_cp_components=tuple(reference + 0.04 * direction),
            output_dir=tmp_path / system,
        )
    )

    assert state.accepted
    assert state.reconstruction_mode == "coupled-ring-system"
    assert state.ring_system_ring_count >= 2
    assert state.cp_residual_norm_angstrom < 1.0e-8
    assert state.maximum_molecular_bond_error_angstrom < 2.0e-9
    assert state.topology_preserved
    assert state.stereochemistry_preserved


@pytest.mark.parametrize(
    ("system", "smiles"),
    (
        ("methyl-decalin", "CC1CCC2CCCCC2C1"),
        ("chloro-norbornane", "ClC1CC2CCC1C2"),
    ),
)
def test_keymaker_composes_coupled_reconstruction_and_substituent_transport(
    tmp_path,
    system,
    smiles,
):
    source = tmp_path / f"{system}.smi"
    source.write_text(f"{smiles} {system}\n", encoding="utf-8")
    geometry = read_geometry(source)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _cg, _graph, ringset, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    ring = tuple(ringset.rings[0].atoms)
    reference = cremer_pople_cartesian_components(
        geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
    )
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    state = RingReconstructionWorkflow().run(
        RingReconstructionSettings(
            source=source,
            target_cp_components=tuple(reference + 0.04 * direction),
            output_dir=tmp_path / system,
        )
    )

    assert state.accepted
    assert state.reconstruction_mode == "coupled-ring-system"
    assert state.ring_system_ring_count >= 2
    assert state.substituent_components
    assert state.substituent_rigidity_error_angstrom < 1.0e-12
    assert state.cp_residual_norm_angstrom < 1.0e-8
    assert state.maximum_molecular_bond_error_angstrom < 2.0e-9
    assert state.topology_preserved
    assert state.stereochemistry_preserved


def test_keymaker_rejects_tetrahedral_orientation_inversion():
    reference = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ),
        dtype=float,
    )
    inverted = reference.copy()
    inverted[[1, 2]] = inverted[[2, 1]]
    audit = audit_tetrahedral_orientation(
        reference,
        inverted,
        ((0, 1), (0, 2), (0, 3), (0, 4)),
    )

    assert audit["centers_one_based"] == [1]
    assert audit["preserved"] is False


def _complete_interview(session: KeymakerSession):
    session.answer("Predict the rotational spectrum of a flexible microsolvated molecule")
    session.answer("Assigned transitions with uncertainty")
    session.answer("An XYZ structure and an experimental spectrum")
    session.answer("Blind comparison with isotope-resolved measurements")
    return session.answer("flexible-spectrum")


def test_keymaker_creates_named_auditable_matrix_project(tmp_path):
    session = KeymakerSession(tmp_path)

    reply = _complete_interview(session)

    root = tmp_path / "flexible-spectrum"
    assert reply.project_root == root
    assert root.is_dir()
    assert {"inputs", "runs", "outputs", "reports", "cache", "logs", "state"}.issubset(
        path.name for path in root.iterdir() if path.is_dir()
    )
    manifest = json.loads((root / "matrix-project.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == KEYMAKER_SCHEMA
    assert manifest["project"]["objective"].startswith("Predict the rotational spectrum")
    assert manifest["current_phase"] == GUIDED_PHASES[0][0]
    assert manifest["workflow"] == "state/matrix-workflow.json"
    assert manifest["state_contract"] == "state/matrix-state.json"
    assert manifest["workflow_recipe"] == "semiexperimental_refinement"
    assert manifest["provenance"] == "state/keymaker-provenance.jsonl"
    assert manifest["lifecycle"] == "state/project-lifecycle.json"
    assert manifest["preservation"]["project"] == "retain"
    assert manifest["preservation"]["temporary_artifacts"] == "remove_on_close"
    assert set(manifest["reproducibility"]) == {
        "intent", "workflow", "environment", "state_contract"
    }
    lifecycle = json.loads((root / manifest["lifecycle"]).read_text(encoding="utf-8"))
    assert lifecycle["status"] == "committed"
    assert lifecycle["destination_name"] == "flexible-spectrum"
    assert (root / "project-brief.md").is_file()
    assert (root / "project-plan.md").is_file()
    workflow = json.loads((root / "state" / "matrix-workflow.json").read_text(encoding="utf-8"))
    assert workflow["schema"] == "matrix.workflow.v1"
    assert workflow["recipe_key"] == "semiexperimental_refinement"
    state_contract = json.loads(
        (root / manifest["state_contract"]).read_text(encoding="utf-8")
    )
    assert state_contract["schema"] == "matrix.state_contract.v1"
    project_artifact = next(
        artifact
        for artifact in state_contract["artifacts"]
        if artifact["id"] == "keymaker.project"
    )
    assert project_artifact["status"] == "verified"
    capabilities = json.loads(
        (root / "state" / "matrix-environment.json").read_text(encoding="utf-8")
    )
    assert capabilities["schema"] == "matrix.environment.v1"
    transcript = (root / "state" / "keymaker-conversation.jsonl").read_text(encoding="utf-8")
    assert "Describe the complete calculation" in transcript
    assert "flexible-spectrum" in transcript
    provenance = [
        json.loads(line)
        for line in (root / manifest["provenance"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event_type"] for event in provenance] == [
        "project.created",
        "intent.compiled",
        "workflow.planned",
        "environment.recorded",
    ]
    assert all(event["project_id"] == "flexible-spectrum" for event in provenance)


def test_keymaker_project_creation_is_rolled_back_if_an_artifact_write_fails(
    tmp_path, monkeypatch
):
    session = KeymakerSession(tmp_path)
    session.answer("Predict the rotational spectrum of a flexible microsolvated molecule")
    session.answer("Assigned transitions with uncertainty")
    session.answer("An XYZ structure and an experimental spectrum")
    session.answer("Blind comparison with isotope-resolved measurements")

    def fail_workflow_write(*_args, **_kwargs):
        raise RuntimeError("controlled artifact failure")

    monkeypatch.setattr("matrix_gui.keymaker.write_workflow_plan", fail_workflow_write)
    with pytest.raises(RuntimeError, match="controlled artifact failure"):
        session.answer("transactional-failure")

    assert session.project_root is None
    assert not (tmp_path / "transactional-failure").exists()
    assert not tuple(tmp_path.glob(".transactional-failure.matrix-staging-*"))


def _write_water_msr(path: Path) -> Path:
    path.write_text(
        """#m optim=method=gaun geom=coord=zmat source=PCS2
 errors=(outlier=active,condition=active,propagation=allred)
#d niso=3

O 0.00000000 0.00000000 0.00000000
H 0.00000000 0.00000000 0.95720000
H 0.92660000 0.00000000 -0.23960000

16
1
1

16
2
1

16
1
2

bexp
822180.189172425 437776.592728178 285669.514220614
694359.880378719 273873.309148471 196405.824791153
694235.688276868 273922.302455036 196421.080030022

dbvib
0 0 0
0 0 0
0 0 0

weights
1 1 1
1 1 1
1 1 1
""",
        encoding="utf-8",
    )
    return path


def test_msr_geometry_policy_requires_declared_supported_method(tmp_path):
    source = _write_water_msr(tmp_path / "water.msr")
    assert read_msr_legacy_input(source).source_method == "PCS2"
    assert read_msr_legacy_input(source).explicit_vibrational_corrections is True
    for method in ("PCS2", "PPCS2", "BDPCS3", "McGlone_BDPCS3"):
        assert msr_geometry_policy(method) == "aligned_atom_0.003_A"
    for method in ("", "DPCS3", "r0_FitB", "rs", "McGlone_DPCS3"):
        assert msr_geometry_policy(method) == "parameter_review_required"
    missing = tmp_path / "water-missing-dbvib.msr"
    missing.write_text(
        source.read_text(encoding="utf-8").replace("dbvib\n0 0 0\n0 0 0\n0 0 0\n", ""),
        encoding="utf-8",
    )
    assert read_msr_legacy_input(missing).explicit_vibrational_corrections is False


def _create_msr_project(tmp_path: Path):
    session = KeymakerSession(tmp_path)
    session.answer("Obtain a semiexperimental equilibrium structure")
    session.answer("A reliable structure to share with a coauthor")
    session.answer("I have a legacy MSR file")
    session.answer("Rank, conditioning and structural-displacement gates")
    return session.answer("water-msr")


def test_keymaker_selects_dedicated_executable_recipe_when_user_has_msr(tmp_path):
    reply = _create_msr_project(tmp_path)

    assert reply.project_root is not None
    plan = json.loads(
        (reply.project_root / "state" / "matrix-workflow.json").read_text(encoding="utf-8")
    )
    assert plan["recipe_key"] == "msr_semiexperimental_refinement"
    assert [step["id"] for step in plan["steps"]] == [
        "morpheus_import_msr",
        "morpheus_refine",
    ]


def test_keymaker_executes_complete_reliable_msr_contract(tmp_path):
    source = _write_water_msr(tmp_path / "water.inp")
    reply = _create_msr_project(tmp_path)
    assert reply.project_root is not None

    workflow = MsrRefinementWorkflow(reply.project_root)
    try:
        workflow.start(source)
        state = workflow.wait(timeout=90.0)
    finally:
        workflow.close()

    assert state.phase == "completed", state.last_error
    delivery = Path(state.output_directory)
    assert {item.name for item in delivery.iterdir()} == DELIVERY_FILES | {source.name}
    assert Path(state.preserved_input).parent == reply.project_root / "inputs"
    assert Path(state.input_copy).read_bytes() == source.read_bytes()
    reliability = json.loads(Path(state.reliability).read_text(encoding="utf-8"))
    assert reliability["reliable"] is True
    assert reliability["limit_A"] == pytest.approx(0.003)
    comparison = json.loads(Path(state.fit_comparison).read_text(encoding="utf-8"))
    assert comparison["schema"] == "matrix.morpheus.fit_comparison.v1"
    assert comparison["observation_policy"] == "explicit_exclusion_only"
    assert comparison["displacement_limit_A"] == pytest.approx(0.003)
    assert {"free_fit", "constrained_fit", "constraint_model"} <= comparison.keys()
    assert Path(state.latex_report).read_text(encoding="utf-8").rstrip().endswith(
        "\\end{document}"
    )
    assert "Free versus constrained refinement" in Path(state.latex_report).read_text(
        encoding="utf-8"
    )
    assert Path(state.pdf_report).read_bytes().startswith(b"%PDF-")
    plan = json.loads(
        (reply.project_root / "state" / "matrix-workflow.json").read_text(encoding="utf-8")
    )
    assert plan["status"] == "completed"


def test_keymaker_msr_safety_gate_is_explicit_without_legacy_condition(tmp_path):
    source = _write_water_msr(tmp_path / "water-no-condition.msr")
    source.write_text(source.read_text().replace("condition=active", "condition=inactive"))
    reply = _create_msr_project(tmp_path)
    assert reply.project_root is not None

    workflow = MsrRefinementWorkflow(reply.project_root)
    try:
        workflow.start(source)
        state = workflow.wait(timeout=90.0)
    finally:
        workflow.close()

    assert state.phase == "completed", state.last_error
    safety = json.loads(Path(state.reliability).read_text(encoding="utf-8"))
    assert safety["limit_A"] == pytest.approx(0.003)
    assert safety["reliable"] is True


def test_keymaker_msr_other_method_keeps_fit_for_parameter_review(tmp_path):
    source = _write_water_msr(tmp_path / "water-other-method.msr")
    source.write_text(
        source.read_text(encoding="utf-8").replace("source=PCS2", "source=DPCS3"),
        encoding="utf-8",
    )
    reply = _create_msr_project(tmp_path)
    assert reply.project_root is not None

    workflow = MsrRefinementWorkflow(reply.project_root)
    try:
        workflow.start(source)
        state = workflow.wait(timeout=90.0)
    finally:
        workflow.close()

    assert state.phase == "failed"
    assert "parameter-specific geometry review" in state.last_error
    safety = json.loads(Path(state.reliability).read_text(encoding="utf-8"))
    assert safety["policy"] == "parameter_review_required"
    assert safety["limit_A"] is None
    assert safety["reliable"] is False
    comparison = json.loads(Path(state.fit_comparison).read_text(encoding="utf-8"))
    assert comparison["displacement_limit_A"] is None
    assert Path(state.html_report).is_file()
    assert Path(state.pdf_report).read_bytes().startswith(b"%PDF-")


def test_keymaker_cli_executes_msr_contract_without_manual_morpheus_options(tmp_path, capsys):
    source = _write_water_msr(tmp_path / "water-cli.inp")
    reply = _create_msr_project(tmp_path)
    assert reply.project_root is not None

    result = run_keymaker_cli(
        [
            "--project-root",
            str(reply.project_root),
            "--msr",
            str(source),
            "--msr-fit-regularization-scale",
            "1.5",
            "--optimization-timeout",
            "90",
        ]
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "Semiexperimental geometry:" in output
    assert "Coauthor LaTeX:" in output
    assert "Coauthor PDF:" in output
    assert "Reliability contract:" in output


def test_keymaker_window_reveals_complete_msr_contract(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from matrix_gui.keymaker_window import KeymakerWindow

    application = QApplication.instance() or QApplication([])
    window = KeymakerWindow(tmp_path, open_project=lambda _root, _xyzin: None)
    msr_index = window.end_to_end_workflow.findData("msr_semiexperimental_refinement")
    assert msr_index >= 0
    window.end_to_end_workflow.setCurrentIndex(msr_index)
    window._suggest_workflow_request()
    assert "[ABSOLUTE PATH TO THE .msr.inp FILE]" in window.message.text()
    for answer in (
        "Obtain a semiexperimental equilibrium structure",
        "A reliable structure for a coauthor",
        "I have a legacy MSR file",
        "Rank, conditioning and displacement gates",
        "gui-msr",
    ):
        window.message.setText(answer)
        window._send()

    assert window.msr_workflow is not None
    assert not window.msr_box.isHidden()
    assert window.msr_run_button.text() == "Run MORPHEUS fit and delivery checks"
    assert "geometry criteria pass" in window.msr_status.text()

    window.close()
    application.processEvents()


def test_keymaker_window_renders_every_registered_workflow_plan(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication
    from matrix_core import build_workflow_plan, workflow_recipes
    from matrix_gui.keymaker_window import KeymakerWindow

    application = QApplication.instance() or QApplication([])
    window = KeymakerWindow(tmp_path, open_project=lambda _root, _xyzin: None)
    for recipe in workflow_recipes():
        window.session.workflow_plan = build_workflow_plan(
            recipe,
            objective=f"Smoke {recipe.key}",
            project_id=f"smoke-{recipe.key}",
        )
        window._render_workflow_plan()
        assert window.plan_table.rowCount() == len(recipe.steps)
    window.close()
    application.processEvents()


def test_keymaker_guides_and_persists_every_phase(tmp_path):
    session = KeymakerSession(tmp_path)
    _complete_interview(session)

    for key, _description in GUIDED_PHASES:
        session.answer(f"Decision for {key}")

    root = tmp_path / "flexible-spectrum"
    decisions = [
        json.loads(line)
        for line in (root / "state" / "phase-decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["phase"] for record in decisions] == [key for key, _ in GUIDED_PHASES]
    manifest = json.loads((root / "matrix-project.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "ready-for-review"
    assert session.stage == "complete"


def test_keymaker_never_overwrites_an_existing_project(tmp_path):
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "important.txt").write_text("keep", encoding="utf-8")
    session = KeymakerSession(tmp_path)
    session.answer("Construct SONIC coordinates for a molecule")
    session.answer("A human-readable coordinate report")
    session.answer("An XYZ file")
    session.answer("Experiment")

    reply = session.answer("occupied")

    assert reply.project_root is None
    assert session.stage == "name"
    assert (occupied / "important.txt").read_text(encoding="utf-8") == "keep"


def test_keymaker_resumes_persistent_interview_plan_and_phase(tmp_path):
    session = KeymakerSession(tmp_path)
    _complete_interview(session)
    session.answer("Decision for the scientific question")
    assert session.project_root is not None

    restored = KeymakerSession.resume(session.project_root)

    assert restored.project_root == session.project_root
    assert restored.brief == session.brief
    assert restored.workflow_plan == session.workflow_plan
    assert restored.intent_compilation == session.intent_compilation
    assert restored.stage == "guide"
    assert restored.phase_index == 1
    assert "Resumed project" in restored.transcript[-1]["text"]


def test_keymaker_executes_verified_oracle_to_smith_workflow(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\n"
        "O  0.000000  0.000000  0.000000\n"
        "H  0.758602  0.000000  0.504284\n"
        "H -0.758602  0.000000  0.504284\n",
        encoding="utf-8",
    )
    session = KeymakerSession(tmp_path)
    session.answer("Construct and visualize the SONIC internal coordinates")
    session.answer("A complete human-readable SONIC definition")
    session.answer("An XYZ structure")
    session.answer("Full rank and Cartesian displacement checks")
    reply = session.answer("water-sonic")
    assert reply.project_root is not None

    workflow = StructureToSonicWorkflow(reply.project_root)
    try:
        workflow.start_file(source)
        state = workflow.wait(timeout=90.0)
        assert state.phase == "ready_to_visualize", state.last_error
        assert Path(state.xyzin).is_file()
        assert Path(state.oracle_human_report).is_file()
        assert Path(state.coordinate_report).is_file()
        assert Path(state.aggregate_trajectory).is_file()
        workflow.mark_visualized()
        assert workflow.plan.status == "completed"
    finally:
        workflow.close()


@pytest.mark.parametrize(
    "fixture",
    (
        "tests/fixtures/publication/pagodane.xyz",
        "tests/fixtures/golden_corpus/formic_acid_water.xyz",
    ),
)
def test_keymaker_acceptance_ring_and_non_covalent_complex(
    tmp_path,
    fixture,
):
    source = Path(__file__).resolve().parents[1] / fixture
    geometry = read_geometry(source)
    expected_rank = 3 * len(geometry.atoms) - 6
    session = KeymakerSession(tmp_path)
    session.answer("Construct and visualize SONIC coordinates")
    session.answer("A complete human-readable coordinate definition")
    session.answer("An XYZ structure")
    session.answer("Full rank and Cartesian motion checks")
    reply = session.answer(f"acceptance-{source.stem}")
    assert reply.project_root is not None

    workflow = StructureToSonicWorkflow(reply.project_root)
    try:
        workflow.start_file(source)
        state = workflow.wait(timeout=180.0)
        assert state.phase == "ready_to_visualize", state.last_error
        snapshot = matrix_gui.inspect_smith(state.xyzin)
        assert snapshot.rank == expected_rank
        assert snapshot.target_rank == expected_rank
    finally:
        workflow.close()


def test_keymaker_window_reveals_executable_structure_to_sonic_path(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from matrix_gui.keymaker_window import KeymakerWindow

    application = QApplication.instance() or QApplication([])
    opened: list[tuple[Path, Path | None]] = []
    window = KeymakerWindow(tmp_path, open_project=lambda root, xyzin: opened.append((root, xyzin)))
    for answer in (
        "Construct and visualize the SONIC internal coordinates",
        "A complete human-readable SONIC definition",
        "An XYZ structure",
        "Full rank and Cartesian displacement checks",
        "gui-sonic",
    ):
        window.message.setText(answer)
        window._send()

    assert window.structure_workflow is not None
    assert not window.workflow_box.isHidden()
    assert window.workflow_run_button.isEnabled()
    assert not window.view_sonic_button.isEnabled()
    window.open_button.click()
    assert opened == [(tmp_path / "gui-sonic", None)]

    window.close()
    application.processEvents()


def test_keymaker_window_reveals_link_backend_and_authorization_path(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from matrix_gui.keymaker_window import KeymakerWindow

    application = QApplication.instance() or QApplication([])
    window = KeymakerWindow(tmp_path, open_project=lambda _root, _xyzin: None)
    for answer in (
        "Optimize a molecular geometry with LINK",
        "A converged minimum",
        "An XYZ structure",
        "Gradient and final-topology checks",
        "gui-link",
    ):
        window.message.setText(answer)
        window._send()

    assert window.geometry_workflow is not None
    assert not window.optimization_box.isHidden()
    assert window.optimization_backend.findText("zaff") >= 0
    assert window.optimization_backend.findText("architect") == -1
    assert window.optimization_backend.findText("zaff") >= 0
    assert window.optimization_execution.findText("remote") >= 0
    assert [
        window.optimization_scope.itemText(index)
        for index in range(window.optimization_scope.count())
    ] == ["totally symmetric ESALC", "full ESALC", "partial ESALC", "Cartesian"]
    assert window.optimization_backend_threads.value() == 4
    assert window.optimization_backend_workers.value() == 0
    assert window.optimization_backend_workers.specialValueText() == "Auto"
    assert window.optimization_excited_states.value() == 3
    assert window.optimization_run_button.text() == "Prepare topology and ESALCs"
    assert [
        window.optimization_composite_method.itemData(index)
        for index in range(window.optimization_composite_method.count())
        ] == [
            "",
            "pcs2-molpro",
            "l2-lite-f12-molpro",
            "l2fpa-lite-molpro",
            "cheap-lite-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-f12-molpro",
            "l2-lite-db-molpro",
            "pl2-lite-db-molpro",
        ]
    window.optimization_composite_method.setCurrentIndex(2)
    assert window.optimization_backend.currentText() == "molpro"
    assert window.optimization_gradient_mode.currentText() == "hybrid"
    window.optimization_composite_method.setCurrentIndex(6)
    assert window.optimization_composite_implementation.isHidden()
    assert not window.optimization_backend.isEnabled()
    assert not window.optimization_method.isEnabled()
    assert window.optimization_gradient_mode.currentText() == "hybrid"

    window.close()
    application.processEvents()


def test_keymaker_cli_runs_the_same_verified_structure_path(tmp_path, capsys):
    source = tmp_path / "hydrogen.xyz"
    source.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    session = KeymakerSession(tmp_path)
    session.answer("Construct SONIC coordinates")
    session.answer("A verified coordinate definition")
    session.answer("An XYZ structure")
    session.answer("Full Cartesian rank")
    reply = session.answer("hydrogen-sonic")

    assert reply.project_root is not None
    result = run_keymaker_cli(
        [
            "--project-root",
            str(reply.project_root),
            "--structure",
            str(source),
            "--timeout",
            "90",
        ]
    )

    assert result == 0
    assert "Native project:" in capsys.readouterr().out
    assert (reply.project_root / "state" / "structure-to-sonic.json").is_file()


def test_keymaker_cli_requires_and_accepts_explicit_link_authorization(
    tmp_path, capsys, monkeypatch
):
    # The external point evaluator is a unit-test double, not an approved
    # production backend.  Backend-protocol coverage is owned separately by
    # test_matrix_backend_execution_protocol.py; isolate only that gate here
    # so this test continues to exercise the launch-plan authorization path.
    monkeypatch.setattr(
        "matrix_gui.owner_engines.geometry_optimization.load_backend_execution_protocol",
        lambda: {"backend_contracts": {"external": {"test_double": True}}},
    )
    source = tmp_path / "hydrogen-cli.xyz"
    source.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.75\n", encoding="utf-8")
    evaluator = tmp_path / "stationary_h2.py"
    evaluator.write_text(
        "\n".join(
            (
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "n = int(xyz.read_text(encoding='utf-8').splitlines()[0])",
                "out.write_text(json.dumps({",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': -1.0,",
                "  'gradient_hartree_per_bohr': [0.0] * (3*n),",
                "}) + '\\n', encoding='utf-8')",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    session = KeymakerSession(tmp_path)
    session.answer("Optimize a molecular geometry with LINK")
    session.answer("A converged minimum")
    session.answer("An XYZ structure")
    session.answer("Gradient and topology checks")
    reply = session.answer("cli-link")
    assert reply.project_root is not None

    arguments = [
        "--project-root",
        str(reply.project_root),
        "--structure",
        str(source),
        "--backend",
        "external",
        "--engine-command",
        f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        "--backend-memory-gb",
        "1",
        "--timeout",
        "90",
        "--optimization-timeout",
        "90",
    ]
    preflight = run_keymaker_cli(arguments)
    preflight_output = capsys.readouterr().out
    digest_line = next(
        line for line in preflight_output.splitlines() if "Launch plan SHA-256:" in line
    )
    digest = digest_line.rsplit(":", 1)[1].strip()

    result = run_keymaker_cli(
        [*arguments, "--authorize-launch-plan-sha256", digest]
    )

    assert preflight == 1
    assert result == 0
    output = capsys.readouterr().out
    assert "prepared calculation" in output
    assert "Final optimized project:" in output


def test_geometry_workflow_reconciles_a_stale_persisted_job(tmp_path):
    session = KeymakerSession(tmp_path)
    session.answer("Optimize a molecular geometry with LINK")
    session.answer("A converged minimum")
    session.answer("An XYZ structure")
    session.answer("Gradient and topology checks")
    reply = session.answer("stale-link-job")
    assert reply.project_root is not None

    workflow = GeometryOptimizationWorkflow(reply.project_root)
    state_path = workflow.state_path
    workflow.close()
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    payload.update(
        phase="link_running",
        active_step="link_optimize",
        active_job_id="detached-job",
    )
    state_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    recovered = GeometryOptimizationWorkflow(reply.project_root)
    try:
        assert recovered.active is False
        assert recovered.state.phase == "failed"
        assert "persisted artifacts" in recovered.state.last_error
    finally:
        recovered.close()


def test_keymaker_smiles_path_adds_hydrogens_before_sonic_construction(tmp_path):
    session = KeymakerSession(tmp_path)
    session.answer("Construct and visualize SONIC coordinates")
    session.answer("A verified coordinate definition")
    session.answer("A SMILES string")
    session.answer("Full Cartesian rank")
    reply = session.answer("smiles-water")
    assert reply.project_root is not None

    workflow = StructureToSonicWorkflow(reply.project_root)
    try:
        workflow.start_smiles("O")
        state = workflow.wait(timeout=90.0)
        assert state.phase == "ready_to_visualize", state.last_error
        xyzin_lines = Path(state.xyzin).read_text(encoding="utf-8").splitlines()
        assert xyzin_lines[0].strip() == "3"
        assert Path(state.source).suffix == ".smi"
    finally:
        workflow.close()


def test_keymaker_executes_verified_oracle_smith_link_oracle_workflow(
    tmp_path, monkeypatch
):
    # See the CLI authorization test above: this injects a test-only point
    # evaluator without adding ``external`` to the production protocol.
    monkeypatch.setattr(
        "matrix_gui.owner_engines.geometry_optimization.load_backend_execution_protocol",
        lambda: {"backend_contracts": {"external": {"test_double": True}}},
    )
    source = tmp_path / "hydrogen.xyz"
    source.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.75\n", encoding="utf-8")
    evaluator = tmp_path / "harmonic_bond.py"
    evaluator.write_text(
        "\n".join(
            (
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "lines = xyz.read_text(encoding='utf-8').splitlines()",
                    "p1 = [float(value) for value in lines[2].split()[1:4]]",
                    "p2 = [float(value) for value in lines[3].split()[1:4]]",
                    "delta = [right - left for left, right in zip(p1, p2)]",
                    "r = sum(value * value for value in delta) ** 0.5",
                    "dedr = 2.0 * (r - 0.70)",
                    "scale = 0.52917721092",
                    "unit = [value / r for value in delta]",
                    "gradient = [-dedr*scale*value for value in unit] + "
                    "[dedr*scale*value for value in unit]",
                "out.write_text(json.dumps({",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (r - 0.70) ** 2,",
                "  'gradient_hartree_per_bohr': gradient,",
                "}) + '\\n', encoding='utf-8')",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    session = KeymakerSession(tmp_path)
    session.answer("Optimize the molecular geometry with LINK")
    session.answer("A converged minimum and final topology")
    session.answer("An XYZ structure")
    session.answer("Gradient and full-rank checks")
    reply = session.answer("hydrogen-link")
    assert reply.project_root is not None

    workflow = GeometryOptimizationWorkflow(reply.project_root)
    try:
        workflow.start_file(source)
        prepared = workflow.wait_for_idle(timeout=90.0)
        assert prepared.phase == "awaiting_link_confirmation", prepared.last_error
        oracle_manifest = json.loads(
            next(reply.project_root.glob("runs/*gui-oracle*/manifest.json")).read_text(
                encoding="utf-8"
            )
        )
        oracle_command = oracle_manifest["command"]
        symmetry_option = oracle_command.index("--cartesian-symmetrization")
        assert oracle_command[symmetry_option + 1] == "apply"
        launch = workflow.prepare_link_calculation(
            LinkOptimizationSettings(
                backend="external",
                engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
                max_steps=20,
                backend_memory_gb=1,
            )
        )
        assert launch.launch_plan.host == "local"
        workflow.authorize_link(
            launch,
            authorize_calculation_launch(
                launch.launch_plan,
                approved_plan_sha256=launch.launch_plan.sha256,
            ),
        )
        final = workflow.wait_for_idle(timeout=90.0)
        assert final.phase == "completed", final.last_error
        assert Path(final.optimized_xyzin).is_file()
        summary = json.loads(Path(final.link_summary).read_text(encoding="utf-8"))
        assert summary["converged"] is True
        final_coordinates = summary["final_coordinates_angstrom"]
        final_distance = float(
            np.linalg.norm(np.asarray(final_coordinates[1]) - np.asarray(final_coordinates[0]))
        )
        assert final_distance == pytest.approx(0.7, abs=2.0e-4)
        assert workflow.plan.status == "completed"
    finally:
        workflow.close()


def test_ring_reconstruction_manifest_normalizes_sdf_bond_metadata():
    metadata = {
        "explicit_bond_orders": {(0, 1): 1.0, (1, 2): np.float64(2.0)},
        "labels": ("sdf", "explicit"),
    }

    assert _json_safe(metadata) == {
        "explicit_bond_orders": {"(0,1)": 1.0, "(1,2)": 2.0},
        "labels": ["sdf", "explicit"],
    }
