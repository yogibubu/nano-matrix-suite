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
    assert len(atlas.protocols) == 37
    # The single-mode ESALC-I route is versioned separately from the complete route.
    assert len(atlas.keymaker_routes) == 122
    for action in ('trinity.coupled_thermal_vibronic', 'trinity.coupled_thermal_fcht_dvr', 'trinity.relaxed_dvr_path'):
        assert atlas.resolve_keymaker_action('prediction_assignment',action).protocol_id=='spectroscopy.variational.v1'
    assert atlas.resolve_keymaker_action('prediction_assignment','qm.multireference_embedding').protocol_id=='spectroscopy.electronic.v1'
    assert atlas.resolve_keymaker_action(
        "prediction_assignment", "seraph.solution_spectroscopy"
    ).protocol_id == "spectroscopy.variational.v1"
