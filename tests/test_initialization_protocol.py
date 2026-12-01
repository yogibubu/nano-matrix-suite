from __future__ import annotations

from copy import deepcopy

import pytest

from matrix_link import load_initialization_protocol, validate_initialization_protocol


def test_frozen_initialization_routes_match_the_approved_protocol() -> None:
    protocol = load_initialization_protocol()

    assert protocol.route(
        geometry_status="GOOD_UNCHANGED",
        method_class="higher_level",
        xtb_available=True,
    ) == (
        {"provider": "GFN-xTB", "action": "hessian_at_unchanged_geometry"},
        {"provider": "FINAL", "action": "optimize_with_previous_hessian"},
    )
    assert protocol.route(
        geometry_status="PREOPTIMIZE",
        method_class="higher_level",
        xtb_available=True,
    ) == (
        {"provider": "GFN-xTB", "action": "optimize_and_hessian"},
        {"provider": "FINAL", "action": "optimize_with_previous_hessian"},
    )
    assert protocol.route(
        geometry_status="PREOPTIMIZE",
        method_class="higher_level",
        xtb_available=False,
    ) == (
        {"provider": "GFN-xTB", "action": "optimize_and_hessian"},
        {"provider": "FINAL", "action": "optimize_with_previous_hessian"},
    )


def test_initialization_manifest_rejects_patch_or_route_drift() -> None:
    payload = load_initialization_protocol().payload

    patched = deepcopy(payload)
    patched["algorithm_governance"]["molecule_specific_patches"] = True
    with pytest.raises(RuntimeError, match="governance"):
        validate_initialization_protocol(patched)

    rerouted = deepcopy(payload)
    rerouted["routes"]["xtb_available"]["PREOPTIMIZE"]["higher_level"].pop(0)
    with pytest.raises(RuntimeError, match="routes"):
        validate_initialization_protocol(rerouted)


def test_initialization_manifest_keeps_uff_in_architect() -> None:
    payload = load_initialization_protocol().payload
    assert payload["providers"]["UFF"]["owner"] == "ARCHITECT"
    assert payload["future_replacement"]["workflow_change_required"] is False
