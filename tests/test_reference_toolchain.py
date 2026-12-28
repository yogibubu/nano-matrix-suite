"""Regression gates for the integrated suite and single protocol catalog."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import jsonschema
import pytest

from matrix_core import (
    KeymakerProtocolLibrary,
    KeymakerProtocolManifest,
    keymaker_protocol_catalog,
    load_keymaker_protocol_library,
    package_capability,
    validate_keymaker_protocol_library,
    validate_keymaker_protocol_manifest,
)
from matrix_core.operation_registry import operation_contract
from tools.audit.check_keymaker_boundary import violations


ROOT = Path(__file__).resolve().parents[1]


def test_single_catalog_covers_every_route_and_validates_every_manifest():
    catalog = keymaker_protocol_catalog(verify_implementations=True)
    assert catalog["contracts_valid"]
    assert catalog["coverage_complete"]
    assert catalog["registered_route_count"] == catalog["atlas_route_count"]
    assert catalog["protocol_count"] == len(catalog["implementations"]) == 157
    schema = json.loads((ROOT / "packages/matrix-core/src/matrix_core/schemas"
                         / "keymaker-protocol-manifest-v1.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    for manifest in catalog["protocols"]:
        jsonschema.validate(manifest, schema)
    for implementation in catalog["implementations"]:
        assert Path(implementation["module_path"]).is_relative_to(ROOT)


@pytest.mark.parametrize("alias,owner", [("lock", "rovib"), ("sati", "trinity")])
def test_named_tools_share_their_canonical_owner(alias, owner):
    assert operation_contract(alias) is operation_contract(owner)
    assert package_capability(alias) is package_capability(owner)


def test_protocol_artifact_cannot_treat_a_string_as_a_boolean():
    payload = load_keymaker_protocol_library().manifests[0].to_dict()
    payload["inputs"][0]["required"] = "false"
    with pytest.raises(RuntimeError, match="must be a boolean"):
        validate_keymaker_protocol_manifest(payload)


def test_overlapping_protocol_routes_are_rejected_before_dispatch():
    library = load_keymaker_protocol_library()
    original = next(item for item in library.manifests if item.routes)
    payload = original.to_dict()
    payload["protocol_id"] = "overlapping-test.v1"
    payload["aliases"] = []
    payload["routes"][0]["option_equals"]["additional_option"] = "yes"
    overlapping = KeymakerProtocolManifest.from_payload(payload, sha256="0" * 64)
    candidate = replace(library, manifests=(*library.manifests, overlapping))
    with pytest.raises(RuntimeError, match="overlapping"):
        validate_keymaker_protocol_library(candidate)


def test_protocol_cycles_are_rejected_before_dispatch():
    library = load_keymaker_protocol_library()
    left, right = library.manifests[:2]
    first, second = deepcopy(left.to_dict()), deepcopy(right.to_dict())
    first["dependencies"] = [right.protocol_id]
    second["dependencies"] = [left.protocol_id]
    candidate = KeymakerProtocolLibrary((
        KeymakerProtocolManifest.from_payload(first, sha256=left.sha256),
        KeymakerProtocolManifest.from_payload(second, sha256=right.sha256),
    ), library.sha256)
    with pytest.raises(RuntimeError, match="cyclic"):
        validate_keymaker_protocol_library(candidate)


def test_boundary_checks_nested_dynamic_and_comma_separated_imports(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "bad.py").write_text(
        "import os, matrix_trinity\n"
        "from importlib import import_module\n"
        "import_module('matrix_rovib')\n"
        "import matrix_linked_unrelated\n"
    )
    errors = violations(tmp_path)
    assert len(errors) == 3
    assert any("matrix_trinity" in error for error in errors)
    assert any("matrix_rovib" in error for error in errors)
    assert violations(tmp_path / "absent")


def test_protocol_dispatch_keeps_lock_and_sati_in_their_command_family():
    from matrix_cli.commands import command_dispatchers

    assert [item.__name__ for item in command_dispatchers("lock")] == ["dispatch_spectroscopy"]
    assert [item.__name__ for item in command_dispatchers("sati")] == ["dispatch_trinity"]
