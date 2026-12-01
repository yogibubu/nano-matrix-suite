from __future__ import annotations

from copy import deepcopy
import json

import pytest

from matrix_link import load_initialization_protocol
from matrix_qm import (
    CANONICAL_QM_LADDER_ID,
    CANONICAL_QM_LADDER_SCHEMA,
    CANONICAL_QM_LADDER_VERSION,
    canonical_qm_ladder_schema_path,
    load_canonical_qm_ladder,
    validate_canonical_qm_ladder,
)


def test_canonical_ladder_loads_from_the_sole_packaged_authority() -> None:
    ladder = load_canonical_qm_ladder()

    assert ladder.protocol_id == CANONICAL_QM_LADDER_ID
    assert ladder.manifest_version == CANONICAL_QM_LADDER_VERSION
    assert ladder.payload["schema"] == CANONICAL_QM_LADDER_SCHEMA
    assert ladder.production_ready is False
    assert len(ladder.sha256) == 64
    assert ladder.source == "matrix_qm:data/canonical_qm_ladder.json"
    assert [item["id"] for item in ladder.payload["levels"]] == [
        "PRE0",
        "L0",
        "L1",
        "L2",
        "L3",
        "L4",
    ]
    assert [item["id"] for item in ladder.payload["profiles"]] == [
        "DL2",
        "FL4",
        "PL4",
    ]


def test_canonical_ladder_matches_its_json_schema() -> None:
    ladder = load_canonical_qm_ladder()
    schema = json.loads(canonical_qm_ladder_schema_path().read_text(encoding="utf-8"))

    assert schema["properties"]["schema"]["const"] == CANONICAL_QM_LADDER_SCHEMA
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(ladder.to_dict(), schema)


def test_canonical_ladder_defines_l2_open_shell_energy_only_validation() -> None:
    ladder = load_canonical_qm_ladder()

    assert ladder.variant("L2", electronic_state="ground", spin="open_shell") == {
        "electronic_state": "ground",
        "spin": "open_shell",
        "method": "MP2",
        "reference": "semicanonical_ROHF",
        "status": "defined",
        "domain": "high_spin_single_determinant",
    }
    assert (
        ladder.variant("L3", electronic_state="ground", spin="open_shell")["reference"]
        == "semicanonical_ROHF"
    )
    assert (
        ladder.variant("L4", electronic_state="ground", spin="open_shell")["reference"]
        == "stable_UHF_from_L3_ROHF"
    )
    assert (
        ladder.variant("L4", electronic_state="excited", spin="open_shell")["status"]
        == "unsupported"
    )
    assert ladder.payload["applicability"]["l2_open_shell_derivative_policy"] == {
        "status": "validation_only_energy_only",
        "domain": "high_spin_single_reference_ground_state",
        "reference": "semicanonical_ROHF",
        "gradient": "LINK_one_sided_numerical_energy",
        "formal_stability_analysis": "unavailable_in_ORCA",
        "unrestricted_substitution": False,
        "activation_policy": "exact_energy_and_reference_continuity_certification",
    }


def test_canonical_ladder_returns_copies_not_mutable_internal_records() -> None:
    ladder = load_canonical_qm_ladder()
    level = ladder.level("L1")
    level["basis"] = "invented"
    payload = ladder.to_dict()
    payload["levels"][2]["basis"] = "also-invented"

    assert ladder.level("L1")["basis"] == "def2-SVP"


def test_canonical_ladder_rejects_governance_and_scientific_drift() -> None:
    payload = load_canonical_qm_ladder().to_dict()
    payload["governance"]["molecule_specific_patches"] = True
    with pytest.raises(RuntimeError, match="governance"):
        validate_canonical_qm_ladder(payload)

    payload = load_canonical_qm_ladder().to_dict()
    payload["levels"][4]["variants"][1]["reference"] = "UHF"
    with pytest.raises(RuntimeError, match="L3"):
        validate_canonical_qm_ladder(payload)

    payload = load_canonical_qm_ladder().to_dict()
    payload["corrections"]["core_valence"]["partial_correction"] = True
    with pytest.raises(RuntimeError, match="partial"):
        validate_canonical_qm_ladder(payload)

    payload = load_canonical_qm_ladder().to_dict()
    payload["applicability"]["l2_open_shell_derivative_policy"][
        "unrestricted_substitution"
    ] = True
    with pytest.raises(RuntimeError, match="open-shell"):
        validate_canonical_qm_ladder(payload)


def test_canonical_ladder_does_not_mutate_frozen_initialization_v1() -> None:
    legacy = load_initialization_protocol()
    snapshot = deepcopy(legacy.payload)

    load_canonical_qm_ladder()

    assert legacy.payload == snapshot
    assert legacy.payload["manifest_version"] == "1.2.0"
    assert legacy.payload["status"] == "frozen"
