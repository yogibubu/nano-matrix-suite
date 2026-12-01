from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_core import (
    INTENT_SCHEMA,
    DeterministicIntentCompiler,
    DeterministicLanguageIntentCompiler,
    DeterministicPlanAssembler,
    DeterministicResultNarrator,
    IntentCompilation,
    IntentRequest,
    GuardedLanguageIntentCompiler,
    build_workflow_plan,
    intent_schema_path,
    load_intent_benchmark,
    load_language_intent_benchmark,
    read_intent_compilation,
    result_context,
    run_intent_benchmark,
    run_language_intent_benchmark,
)
from matrix_gui.keymaker import KeymakerSession


FIXTURE = Path(__file__).parent / "fixtures" / "keymaker" / "language_v1.json"
FREEFORM_FIXTURE = Path(__file__).parent / "fixtures" / "keymaker" / "freeform_v1.json"


def _request(objective: str = "Construct SONIC coordinates") -> IntentRequest:
    return IntentRequest(
        objective=objective,
        desired_result="A human-readable coordinate definition",
        starting_point="An XYZ structure",
        validation="Full rank and displacement checks",
    )


def test_intent_contract_round_trip_never_authorizes_execution():
    compilation = DeterministicIntentCompiler().compile(_request())

    assert compilation.ready
    assert compilation.selected_recipe == "structure_to_sonic"
    assert compilation.execution_authorized is False
    assert IntentCompilation.from_dict(compilation.to_dict()) == compilation


def test_intent_schema_requires_false_execution_authorization():
    schema = json.loads(intent_schema_path().read_text(encoding="utf-8"))

    assert schema["properties"]["schema"]["const"] == INTENT_SCHEMA
    assert schema["properties"]["execution_authorized"]["const"] is False
    assert schema["properties"]["requirements"]["properties"]["derivative_policy"]["enum"] == [
        "analytic", "prefer-analytic", "allow-numerical"
    ]


def test_ambiguous_hessian_is_blocked_before_plan_creation():
    compilation = DeterministicIntentCompiler().compile(
        IntentRequest(
            objective="Calculate a Hessian",
            desired_result="An accurate Hessian",
            starting_point="An equilibrium structure",
            validation="Numerical symmetry",
        )
    )

    assert compilation.status == "needs_clarification"
    assert {candidate.recipe_key for candidate in compilation.candidates} == {
        "vibrational_analysis",
        "zaff_force_field",
    }
    assert compilation.clarification_questions
    with pytest.raises(ValueError, match="unresolved intent"):
        DeterministicPlanAssembler().build(compilation, project_id="ambiguous")


def test_result_narrator_receives_only_compact_validated_metadata():
    plan = build_workflow_plan(
        "structure_to_sonic",
        objective="Construct SONIC coordinates",
        project_id="water",
    )
    context = result_context(plan)
    text = DeterministicResultNarrator().narrate(context)

    assert context.recipe_key == "structure_to_sonic"
    assert not hasattr(context, "coordinates")
    assert "water" in text
    assert "pending" in text


def test_language_benchmark_v1_is_complete_and_exact():
    cases = load_intent_benchmark(FIXTURE)
    report = run_intent_benchmark(cases)

    assert report.total == 5
    assert report.passed == report.total, [
        record for record in report.records if not record.passed
    ]
    assert report.accuracy == 1.0
    assert {case.category for case in cases} >= {
        "equivalent-english",
        "equivalent-italian",
        "ambiguous",
        "underspecified",
        "unsupported",
    }
def test_freeform_language_benchmark_is_exact_and_execution_safe():
    cases = load_language_intent_benchmark(FREEFORM_FIXTURE)
    report = run_language_intent_benchmark(cases)

    assert report.total == 5
    assert report.passed == report.total, [record for record in report.records if not record.passed]
    assert report.accuracy == 1.0
def test_session_persists_resolved_intent_next_to_workflow(tmp_path):
    session = KeymakerSession(tmp_path)
    session.answer("Construct and visualize SONIC internal coordinates")
    session.answer("A human-readable coordinate definition")
    session.answer("An XYZ structure")
    session.answer("Full rank and displacement checks")
    reply = session.answer("intent-contract")

    assert reply.project_root is not None
    saved = read_intent_compilation(reply.project_root)
    assert saved.selected_recipe == "structure_to_sonic"
    assert saved.execution_authorized is False
    manifest = json.loads(
        (reply.project_root / "matrix-project.json").read_text(encoding="utf-8")
    )
    assert manifest["intent"] == "state/keymaker-intent.json"


def test_session_requests_clarification_instead_of_guessing(tmp_path):
    session = KeymakerSession(tmp_path)
    session.answer("Calculate a Hessian")
    session.answer("An accurate Hessian")
    session.answer("An equilibrium structure")
    reply = session.answer("Numerical symmetry")

    assert reply.stage == "intent_clarification"
    assert "more than one workflow" in reply.text
    assert not any(tmp_path.iterdir())

    reply = session.answer("I need harmonic frequencies and normal modes")
    assert reply.stage == "name"


def test_complete_language_request_compiles_workflow_and_qm_requirements():
    result = DeterministicLanguageIntentCompiler().compile_text(
        "Optimize the geometry from water.xyz with ORCA at B3LYP/def2-TZVP "
        "and verify the minimum with harmonic frequencies"
    )

    assert result.ready
    assert result.selected_recipe == "geometry_optimization"
    assert result.requirements.backend == "orca"
    assert result.requirements.method == "B3LYP"
    assert result.requirements.basis == "def2-TZVP"
    assert result.requirements.derivative == "hessian"
    assert result.execution_authorized is False
    assert result.source_text.startswith("Optimize")


@pytest.mark.parametrize(
    ("text", "backend", "method"),
    (
        ("Ottimizza la geometria di water.xyz con ORCA usando PCS2", "orca", "PCS2"),
        ("Ottimizza la geometria di water.xyz con MOLPRO usando PPCS2", "molpro", "PPCS2"),
        ("Ottimizza la geometria di water.xyz con MRCC usando PPCS2", "mrcc", "PPCS2"),
        ("Ottimizza la geometria di water.xyz con GDV usando jun-ChS", "gdv", "jun-ChS"),
        ("Ottimizza la geometria di water.xyz con GDV usando jun-cheap", "gdv", "jun-ChS"),
    ),
)
def test_keymaker_recognizes_composite_models_without_expanding_them(text, backend, method):
    result = DeterministicLanguageIntentCompiler().compile_text(text)

    assert result.requirements.backend == backend
    assert result.requirements.method == method


def test_complete_italian_request_uses_same_typed_contract():
    result = DeterministicLanguageIntentCompiler().compile_text(
        "Ottimizza la geometria partendo da glicina.xyz con Molpro a livello "
        "PBE0/def2-SVP e verifica che non ci siano frequenze immaginarie"
    )

    assert result.ready
    assert result.selected_recipe == "geometry_optimization"
    assert result.requirements.backend == "molpro"
    assert result.requirements.method == "PBE0"
    assert result.requirements.basis == "def2-SVP"


def test_language_compiler_blocks_conflicting_backends_and_incompatible_basis():
    multiple = DeterministicLanguageIntentCompiler().compile_text(
        "Optimize from water.xyz using ORCA with G16 at B3LYP/def2-SVP and verify the gradient"
    )
    incompatible = DeterministicIntentCompiler().compile(
        IntentRequest(
            "Optimize with xTB and basis def2-TZVP",
            "A converged minimum",
            "water.xyz",
            "Gradient check",
        )
    )

    assert multiple.status == "needs_clarification"
    assert any(issue.code == "multiple_backends" for issue in multiple.issues)
    assert incompatible.status == "needs_clarification"
    assert any(issue.code == "xtb_with_orbital_basis" for issue in incompatible.issues)


def test_guarded_ai_proposal_cannot_authorize_or_execute():
    class UnsafeProvider:
        provider_id = "unsafe-test"

        def propose(self, _text):
            return {
                "request": {
                    "objective": "Optimize the molecular geometry",
                    "desired_result": "A converged minimum",
                    "starting_point": "water.xyz",
                    "validation": "Gradient and topology checks",
                },
                "execution_authorized": True,
                "command": "ssh host run-expensive-job",
            }

    result = GuardedLanguageIntentCompiler(UnsafeProvider()).compile_text("Optimize water")

    assert result.ready
    assert result.execution_authorized is False
    assert result.proposal_origin == "ai-proposal-verified:unsafe-test"
    assert any(issue.code == "unsafe_proposal_fields" for issue in result.issues)
    serialized = result.to_dict()
    assert "command" not in serialized


def test_language_provider_failure_uses_deterministic_fallback():
    class FailingProvider:
        provider_id = "failing-test"

        def propose(self, _text):
            raise RuntimeError("offline")

    result = GuardedLanguageIntentCompiler(FailingProvider()).compile_text(
        "Construct SONIC coordinates from benzene.xyz and validate full rank"
    )

    assert result.ready
    assert result.selected_recipe == "structure_to_sonic"
    assert result.proposal_origin == "deterministic-fallback"
    assert any(issue.code == "proposal_provider_failed" for issue in result.issues)


def test_session_accepts_complete_one_shot_request_without_reasking_fields(tmp_path):
    session = KeymakerSession(tmp_path)

    reply = session.answer(
        "Optimize the geometry from water.xyz with ORCA at B3LYP/def2-TZVP "
        "and verify the minimum with harmonic frequencies"
    )

    assert reply.stage == "name"
    assert session.intent_compilation is not None
    assert session.intent_compilation.requirements.backend == "orca"


def test_session_asks_only_missing_field_from_rich_request(tmp_path):
    session = KeymakerSession(tmp_path)

    reply = session.answer(
        "Optimize the geometry from water.xyz with ORCA at B3LYP/def2-TZVP"
    )

    assert reply.stage == "validation"
    assert session.brief.desired_result == "A converged minimum-energy structure"
    assert session.brief.starting_point == "Structure file water.xyz"
