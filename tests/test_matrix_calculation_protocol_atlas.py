from __future__ import annotations

from copy import deepcopy

import pytest

from matrix_core import (
    CALCULATION_LIFECYCLE,
    calculation_protocol,
    load_calculation_protocol_atlas,
    validate_calculation_protocol_atlas,
)


def test_calculation_protocol_atlas_freezes_gateway_and_lifecycle() -> None:
    from matrix_core.calculation_protocols import EXPECTED_CALCULATION_PROTOCOL_ATLAS_SHA256

    atlas = load_calculation_protocol_atlas()
    assert atlas.sha256 == EXPECTED_CALCULATION_PROTOCOL_ATLAS_SHA256

    assert atlas.payload["entrypoint_policy"] == (
        "keymaker_is_the_only_user_facing_calculation_launcher"
    )
    assert atlas.payload["scientific_decision_policy"] == "scientific_owner_only"
    assert tuple(atlas.payload["lifecycle"]) == CALCULATION_LIFECYCLE
    assert len(atlas.protocols) == 32
    # The single-mode ESALC-I route is versioned separately from the complete route.
    assert len(atlas.keymaker_routes) == 105
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "architect.qualify_single_hole_reference"
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "architect.xh_inverse_distance"
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "architect.incremental_internal_zaff"
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir"
    ).protocol_id == "spectroscopy.variational.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_smith_metric"
    ).protocol_id == "spectroscopy.variational.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_smith_metric_eckart"
    ).protocol_id == "spectroscopy.variational.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_gdv_frame"
    ).protocol_id == "spectroscopy.variational.v1"
    assert atlas.resolve_keymaker_action("input", "switch.normalize_source").owner_operation == "switch"
    assert atlas.resolve_keymaker_action("exploitation", "apoc.analyze_electronic_state").owner_operation == "apoc"
    assert atlas.resolve_keymaker_action(
        "exploitation", "fast_xtb.evaluate", options={"backend": "matrix-gfn2"}
    ).protocol_id == "qm.gradient.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "sf_tda.evaluate", options={"backend": "matrix-gfn2"}
    ).protocol_id == "spectroscopy.electronic.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "gfn2_morse_cubic_refit"},
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "exploitation", "link.optimize_gfn2_zaff",
        options={"backend": "gfn2_zaff_composite_cubic_refit"},
    ).protocol_id == "optimization.minimum.v1"


def test_minimum_and_transition_state_protocols_are_distinct() -> None:
    minimum = calculation_protocol("minimum")
    transition_state = calculation_protocol("transition-state")

    assert minimum.stationary_point == "minimum"
    assert transition_state.stationary_point == "transition_state"
    assert minimum.topology_policy != transition_state.topology_policy
    assert minimum.coordinate_policy != transition_state.coordinate_policy


def test_unknown_calculation_protocol_fails_closed() -> None:
    with pytest.raises(KeyError, match="unknown or ambiguous"):
        calculation_protocol("invented-protocol")


def test_keymaker_routes_are_exact_and_keep_minimum_ts_distinct() -> None:
    atlas = load_calculation_protocol_atlas()

    minimum = atlas.resolve_keymaker_action(
        "exploitation",
        "keymaker.l0_l1_pl1_exploitation",
        options={"stationary_point": "minimum"},
    )
    transition_state = atlas.resolve_keymaker_action(
        "exploitation",
        "keymaker.l0_l1_pl1_exploitation",
        options={"stationary_point": "transition-state"},
    )

    assert minimum.protocol_id == "optimization.minimum.v1"
    assert transition_state.protocol_id == "optimization.transition_state.v1"
    with pytest.raises(KeyError, match="unknown or ambiguous Keymaker"):
        atlas.resolve_keymaker_action("exploitation", "invented", options={})


def test_architect_and_trinity_routes_are_exact() -> None:
    atlas = load_calculation_protocol_atlas()
    assert atlas.resolve_keymaker_action(
        "prediction_assignment",
        "architect.fit_validate_zaff",
        options={"model": "diagonal"},
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment",
        "architect.fit_validate_zaff",
        options={"model": "sparse"},
    ).protocol_id == "field.fit.v1"
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "trinity.build_harmonic_field"
    ).protocol_id == "qm.hessian.v1"


def test_protocol_alias_cannot_shadow_another_protocol_id() -> None:
    payload = deepcopy(load_calculation_protocol_atlas().to_dict())
    payload["protocols"][0]["aliases"].append(payload["protocols"][1]["id"])

    with pytest.raises(RuntimeError, match="identifiers must be unique"):
        validate_calculation_protocol_atlas(payload)


def test_initial_hessian_directive_is_owner_declared_and_writer_neutral() -> None:
    atlas = load_calculation_protocol_atlas()
    directive = atlas.execution_directive(
        "gaussian.initial_hessian.owner_selected.v1"
    )

    assert directive.keyword == "CalcHFFC"
    assert directive.forbidden_keywords == ("CalcFC",)
    assert set(directive.applies_to) == {
        "optimization.minimum.v1",
        "optimization.transition_state.v1",
    }
    assert directive.writer_policy == (
        "writer_validates_declared_directive_but_never_selects_it"
    )
