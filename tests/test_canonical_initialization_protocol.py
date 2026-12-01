from __future__ import annotations

from copy import deepcopy
import json

import pytest

from matrix_link import (
    CANONICAL_INITIALIZATION_ID,
    CANONICAL_INITIALIZATION_SCHEMA,
    CANONICAL_INITIALIZATION_VERSION,
    canonical_initialization_schema_path,
    load_canonical_initialization_protocol,
    load_initialization_protocol,
    validate_canonical_initialization_protocol,
)


def test_canonical_initialization_v2_is_packaged_and_schema_valid() -> None:
    protocol = load_canonical_initialization_protocol()
    schema = json.loads(canonical_initialization_schema_path().read_text(encoding="utf-8"))

    assert protocol.payload["schema"] == CANONICAL_INITIALIZATION_SCHEMA
    assert protocol.payload["protocol_id"] == CANONICAL_INITIALIZATION_ID
    assert protocol.payload["manifest_version"] == CANONICAL_INITIALIZATION_VERSION
    assert protocol.payload["replaces_legacy_protocol"] is False
    assert len(protocol.sha256) == 64
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(protocol.to_dict(), schema)


def test_every_geometry_route_preoptimizes_before_oracle_when_needed() -> None:
    protocol = load_canonical_initialization_protocol()

    assert protocol.geometry_route("credible_xyz")[:2] == (
        "KEYMAKER_accept_declared_GOOD_geometry_without_LCB26_or_preoptimization",
        "ORACLE_detect_and_symmetrize",
    )
    noncredible = protocol.geometry_route("noncredible_or_generated")
    assert noncredible[:4] == (
        "SWITCH_connectivity_and_crude_seed_if_source_is_SMILES",
        "KEYMAKER_select_exact_LCB26_geometry_or_MATRIX_GFN2_fallback",
        "LINK_resident_GFN2_xTB_Cartesian_basin_preoptimization_when_needed",
        "ORACLE_detect_topology_quality_and_symmetrize_after_preoptimization",
    )
    assert protocol.geometry_route("invalid") == ("stop_before_electronic_structure_evaluation",)


def test_ground_state_routes_use_the_approved_adaptive_ladder() -> None:
    protocol = load_canonical_initialization_protocol()

    pre0 = protocol.seed_route(
        "PRE0",
        electronic_state="ground",
        spin="closed_shell",
        xtb_available=True,
    )
    assert pre0.primary == "Lindh_1995_ANC_plus_Swart_2006_special"
    assert pre0.progressive_candidates == ("Lindh_1995_ANC_plus_Swart_2006_special", "Almloef")

    l0_no_xtb = protocol.seed_route(
        "L0",
        electronic_state="ground",
        spin="open_shell",
        xtb_available=False,
    )
    assert l0_no_xtb.primary == "Lindh_1995_ANC_plus_Swart_2006_special"
    assert l0_no_xtb.progressive_candidates == ("Lindh_1995_ANC_plus_Swart_2006_special", "Almloef", "UFF")
    assert "L0" not in l0_no_xtb.progressive_candidates

    l4 = protocol.seed_route(
        "L4",
        electronic_state="ground",
        spin="closed_shell",
        xtb_available=True,
    )
    assert l4.primary == "L3"
    assert l4.progressive_candidates == ("PRE0", "L0", "L1", "L2", "L3")


def test_profiles_and_excited_states_use_declared_lower_modes_only() -> None:
    protocol = load_canonical_initialization_protocol()

    for profile in ("FL4", "PL4"):
        route = protocol.seed_route(
            profile,
            electronic_state="ground",
            spin="closed_shell",
            xtb_available=True,
        )
        assert route.primary == "L3"

    excited = protocol.seed_route(
        "L4",
        electronic_state="excited",
        spin="closed_shell",
        xtb_available=True,
    )
    assert excited.primary == "L3_excited"
    assert excited.progressive_candidates == ("L0_excited", "L1_excited", "L3_excited")
    assert excited.target_hessian_policy == "unavailable_use_frozen_L3_excited_modes"

    with pytest.raises(RuntimeError, match="unsupported"):
        protocol.seed_route(
            "L2",
            electronic_state="excited",
            spin="closed_shell",
            xtb_available=True,
        )


def test_seed_hessian_contract_keeps_physics_and_fails_closed() -> None:
    payload = load_canonical_initialization_protocol().payload
    hessian = payload["seed_hessian_contract"]

    assert hessian["default_final_optimizer_guess"] == {
        "all_ground_state_minima": "GFN2-xTB_at_accepted_geometry",
            "provider": "autonomous_in_process_MATRIX_GFN2",
        "geometry_preoptimization": (
            "GFN2-xTB_Cartesian_geometry_seed_only_when_quality_requires_it"
        ),
        "sonic_construction": "after_optional_preoptimization",
        "override_policy": "explicit_user_Hessian_or_explicit_disable_only",
    }

    assert hessian["transform"] == (
        "exact_cartesian_to_frozen_SONIC_with_same_level_gradient_B_prime"
    )
    assert hessian["final_physical_transform"] == "include_B_prime"
    assert hessian["canonical_internal_model"] == (
        "Lindh_1995_ANC_plus_Swart_2006_special"
    )
    assert hessian["internal_model_fallback"].startswith("Fischer_Almloef_only_after")
    assert hessian["force_field_hessian_source_coordinates"].startswith(
        "SMITH_pseudobonds_"
    )
    assert hessian["qm_hessian_source_coordinates"] == "active_frozen_SONIC"
    assert hessian["soft_stiff_policy"].endswith("never_delete_physical_cross_couplings")
    assert payload["audit_outcomes"]["ambiguous"] == "stop_without_guessing"
    assert payload["optimizer_contract"]["required_observation"] == (
        "GDIIS_first_eligible_at_optimizer_iteration_2"
    )


def test_canonical_initialization_rejects_protocol_drift() -> None:
    payload = load_canonical_initialization_protocol().to_dict()
    payload["governance"]["molecule_specific_patches"] = True
    with pytest.raises(RuntimeError, match="governance"):
        validate_canonical_initialization_protocol(payload)

    payload = load_canonical_initialization_protocol().to_dict()
    payload["seed_routes"]["ground"]["L4"]["primary"] = "L0"
    with pytest.raises(RuntimeError, match="route|L4"):
        validate_canonical_initialization_protocol(payload)

    payload = load_canonical_initialization_protocol().to_dict()
    payload["seed_hessian_contract"]["soft_stiff_policy"] = "delete_cross_terms"
    with pytest.raises(RuntimeError, match="couplings"):
        validate_canonical_initialization_protocol(payload)


def test_loading_v2_does_not_mutate_frozen_v1_2() -> None:
    legacy = load_initialization_protocol()
    snapshot = deepcopy(legacy.payload)

    load_canonical_initialization_protocol()

    assert legacy.payload == snapshot
    assert legacy.payload["manifest_version"] == "1.2.0"
    assert legacy.payload["status"] == "frozen"
