from __future__ import annotations

import json

import pytest

from matrix_core import (
    WORKFLOW_SCHEMA,
    build_workflow_plan,
    complete_workflow_step,
    confirm_workflow_step,
    ensure_workspace,
    fail_workflow_step,
    read_workflow_plan,
    recommend_workflow_recipe,
    restart_workflow_step,
    start_workflow_step,
    tool_contract,
    workflow_recipe,
    workflow_recipes,
    workflow_schema_path,
    workflow_step,
    workflow_step_readiness,
    write_workflow_plan,
)


STRUCTURE_ARTIFACT = "matrix.input.structure.v1"


def _complete(plan, step_id: str):
    plan = start_workflow_step(plan, step_id, run_id=f"run-{step_id}")
    return complete_workflow_step(plan, step_id)


def test_recipe_registry_uses_known_tools_and_unique_acyclic_steps():
    recipes = workflow_recipes()

    assert len(recipes) == 15
    assert len({recipe.key for recipe in recipes}) == len(recipes)
    for recipe in recipes:
        ids = {step.id for step in recipe.steps}
        assert len(ids) == len(recipe.steps)
        for step in recipe.steps:
            assert tool_contract(step.tool).key == step.tool
            assert set(step.depends_on).issubset(ids)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Costruisci le coordinate SONIC", "structure_to_sonic"),
        ("Analisi di popolazione APOC con cariche CM5", "electronic_population_analysis"),
        ("Assemblaggio frammenti nano-lego", "fragment_assembly"),
        ("Ottimizzazione della geometria con LINK", "geometry_optimization"),
        ("Ottimizzazione ONIOM QM/MM", "oniom_qmmm_optimization"),
        ("Ottimizzazione stratificata QM1 QM2", "qm1_qm2_optimization"),
        ("Esplorazione PES con algoritmo genetico SENTINEL", "pes_exploration"),
        ("Calcola frequenze e modi vibrazionali", "vibrational_analysis"),
        ("Costruisci un campo di forza ZAFF", "zaff_force_field"),
        ("Risolvi la libreria ZAFF condivisa", "zaff_library_resolution"),
        ("Raffinamento semisperimentale degli isotopologi", "semiexperimental_refinement"),
        ("Miglioramento strutturale core valence", "structural_improvement"),
        ("Spettro anarmonico ibrido DVR GVPT2", "hybrid_anharmonic_spectroscopy"),
    ],
)
def test_recipe_recommendation_is_deterministic_in_italian_and_english(query, expected):
    recommendation = recommend_workflow_recipe(query)

    assert recommendation.recipe_key == expected
    assert recommendation.score > 0
    assert recommendation.confidence > 0.5


def test_structure_to_sonic_readiness_follows_verified_outputs():
    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Generate SONIC coordinates",
        project_id="benzene",
    )
    oracle = workflow_step_readiness(plan, "oracle_perception")
    assert workflow_step(plan, "oracle_perception").status == "blocked"
    assert oracle.missing_artifacts == (STRUCTURE_ARTIFACT,)

    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Generate SONIC coordinates",
        project_id="benzene",
        present_artifacts=(STRUCTURE_ARTIFACT,),
    )
    assert workflow_step(plan, "oracle_perception").status == "ready"
    assert workflow_step(plan, "smith_sonic").status == "blocked"

    plan = _complete(plan, "oracle_perception")
    assert workflow_step(plan, "smith_sonic").status == "ready"
    plan = _complete(plan, "smith_sonic")
    assert workflow_step(plan, "smith_visualize").status == "ready"
    plan = _complete(plan, "smith_visualize")
    assert plan.status == "completed"


def test_costly_backend_is_gated_by_explicit_confirmation():
    plan = build_workflow_plan(
        "geometry_optimization",
        objective="Optimize the structure",
        project_id="glycine",
        present_artifacts=(STRUCTURE_ARTIFACT,),
    )
    plan = _complete(plan, "oracle_perception")
    plan = _complete(plan, "smith_sonic")

    link = workflow_step(plan, "link_optimize")
    readiness = workflow_step_readiness(plan, "link_optimize")
    assert link.status == "awaiting_confirmation"
    assert link.backend.role == "energy-gradient-hessian"
    assert link.backend.provider == "user-select"
    assert readiness.confirmation_required
    with pytest.raises(ValueError, match="not ready"):
        start_workflow_step(plan, "link_optimize", run_id="premature")

    plan = confirm_workflow_step(plan, "link_optimize")
    assert workflow_step(plan, "link_optimize").status == "ready"


def test_failed_step_can_restart_without_losing_attempt_count():
    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Generate SONIC coordinates",
        project_id="indane",
        present_artifacts=(STRUCTURE_ARTIFACT,),
    )
    plan = start_workflow_step(plan, "oracle_perception", run_id="oracle-1")
    plan = fail_workflow_step(plan, "oracle_perception", error="backend unavailable")
    assert plan.status == "failed"
    failed = workflow_step(plan, "oracle_perception")
    assert failed.attempts == 1
    assert failed.last_error == "backend unavailable"

    plan = restart_workflow_step(plan, "oracle_perception")
    restarted = workflow_step(plan, "oracle_perception")
    assert restarted.status == "ready"
    assert restarted.attempts == 1
    assert restarted.last_error == ""
    plan = start_workflow_step(plan, "oracle_perception", run_id="oracle-2")
    assert workflow_step(plan, "oracle_perception").attempts == 2


def test_workflow_plan_round_trip_uses_workspace_state(tmp_path):
    workspace = ensure_workspace(tmp_path / "project")
    plan = build_workflow_plan(
        "pes_exploration",
        objective="Explore a two-dimensional PES",
        project_id="scan-01",
        present_artifacts=(STRUCTURE_ARTIFACT,),
    )

    path = write_workflow_plan(plan, workspace)
    restored = read_workflow_plan(workspace)

    assert workspace.state.is_dir()
    assert path == workspace.state / "matrix-workflow.json"
    assert not path.with_suffix(".json.tmp").exists()
    assert restored == plan


def test_packaged_schema_matches_serialized_contract():
    schema = json.loads(workflow_schema_path().read_text(encoding="utf-8"))
    plan = build_workflow_plan(
        workflow_recipe("structural_improvement"),
        objective="Improve the structure",
        project_id="test",
        present_artifacts=(STRUCTURE_ARTIFACT,),
    ).to_dict()

    assert schema["properties"]["schema"]["const"] == WORKFLOW_SCHEMA
    assert set(schema["required"]).issubset(plan)
    assert plan["schema"] == WORKFLOW_SCHEMA


def test_ownership_boundaries_are_explicit_in_recipes():
    recipes = workflow_recipes()
    zaff_steps = [
        step
        for recipe in recipes
        for step in recipe.steps
        if any("zaff" in artifact for artifact in step.produced_artifacts)
    ]
    sentinel_steps = [step for recipe in recipes for step in recipe.steps if "sentinel" in step.backend.provider]

    assert {step.tool for step in zaff_steps} == {"architect"}
    assert sentinel_steps
    assert {step.tool for step in sentinel_steps} == {"sentinel"}


def test_hybrid_spectroscopy_is_an_end_to_end_restartable_recipe():
    recipe = workflow_recipe("hybrid_anharmonic_spectroscopy")
    ids = {step.id for step in recipe.steps}

    assert {
        "qm_stationary_hessian",
        "trinity_large_amplitude_path",
        "hybrid_mode_partition",
        "qm_transverse_qff",
        "dvr_variational",
        "hybrid_assemble",
    }.issubset(ids)
    assemble = next(step for step in recipe.steps if step.id == "hybrid_assemble")
    assert set(assemble.depends_on) == {"qm_transverse_qff", "dvr_variational"}
    assert assemble.produced_artifacts == ("matrix.trinity.hybrid_spectrum.v1",)
