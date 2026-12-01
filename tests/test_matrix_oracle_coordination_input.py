from __future__ import annotations

from copy import deepcopy
from importlib.resources import files
import json

import pytest

from matrix_oracle import (
    ORACLE_COORDINATION_INPUT_SCHEMA,
    coordination_input_json_schema,
    materialize_haptic_interaction_requests,
    validate_coordination_input,
)


def _examples():
    payload = json.loads(
        files("matrix_oracle")
        .joinpath("data/coordination_input_examples.json")
        .read_text(encoding="utf-8")
    )
    return payload["examples"]


def test_packaged_coordination_examples_validate_without_coordinates():
    examples = _examples()
    assert {item["system_id"] for item in examples} == {
        "ferrocene-coordinate-free",
        "cisplatin-coordinate-free",
    }
    for example in examples:
        assert validate_coordination_input(example) == example


def test_coordination_json_schema_is_versioned_and_requires_assembly_fields():
    schema = coordination_input_json_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["properties"]["schema"]["const"] == (
        ORACLE_COORDINATION_INPUT_SCHEMA
    )
    assert "assembly" in schema["required"]


def test_eta_hapticity_and_unknown_references_are_rejected():
    ferrocene = deepcopy(_examples()[0])
    ferrocene["coordination_interactions"][0]["hapticity"] = 3
    with pytest.raises(ValueError, match="hapticity"):
        validate_coordination_input(ferrocene)

    cisplatin = deepcopy(_examples()[1])
    cisplatin["coordination_interactions"][0]["center_ids"] = ["Pt-missing"]
    with pytest.raises(ValueError, match="unknown center"):
        validate_coordination_input(cisplatin)


def test_unspecified_spin_and_oxidation_are_explicit_hypotheses():
    cisplatin = deepcopy(_examples()[1])
    cisplatin["multiplicity_hypotheses"] = [1, 3]
    cisplatin["metal_centers"][0]["oxidation_state_hypotheses"] = [0, 2]
    validated = validate_coordination_input(cisplatin)
    assert validated["multiplicity_hypotheses"] == [1, 3]
    assert validated["metal_centers"][0]["oxidation_state_hypotheses"] == [0, 2]


def test_eta3_and_eta5_map_to_general_haptic_center_requests():
    ferrocene = deepcopy(_examples()[0])
    ferrocene["coordination_interactions"] = ferrocene["coordination_interactions"][:1]
    eta5 = materialize_haptic_interaction_requests(
        ferrocene,
        center_atom_by_id={"Fe1": 1},
        component_atom_maps={"cp_a": {index: index + 1 for index in range(1, 6)}},
    )
    assert len(eta5) == 1
    assert eta5[0].metal_atom == 1
    assert eta5[0].donor_atoms == (2, 3, 4, 5, 6)

    eta3_payload = deepcopy(ferrocene)
    interaction = eta3_payload["coordination_interactions"][0]
    interaction["donor_atoms"] = [1, 2, 3]
    interaction["hapticity"] = 3
    interaction["bond_order_hint"] = 0.35
    eta3 = materialize_haptic_interaction_requests(
        eta3_payload,
        center_atom_by_id={"Fe1": 1},
        component_atom_maps={"cp_a": {1: 2, 2: 3, 3: 4}},
    )
    assert eta3[0].donor_atoms == (2, 3, 4)
    assert eta3[0].effective_order == pytest.approx(0.35)
