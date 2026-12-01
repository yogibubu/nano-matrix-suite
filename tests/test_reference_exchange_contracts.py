"""Positive/negative structure tests for each reviewed exchange record."""
from copy import deepcopy
import json

import numpy as np
import pytest

from matrix_core import exchange_contracts as api


@pytest.mark.parametrize("identifier", sorted(api.exchange_contracts()))
def test_each_reviewed_contract_rejects_missing_fields_and_nonfinite_values(identifier):
    contract = api.exchange_contracts()[identifier]
    record = {field: None for field in contract["required_fields"]}
    record["schema"] = identifier
    for field in api._BOOLEAN_FIELDS & record.keys():
        record[field] = False
    for field in api._COUNT_FIELDS & record.keys():
        record[field] = 0
    for field in api._OBJECT_FIELDS.get(identifier, ()):
        record[field] = {}
    for field in contract["required_fields"]:
        if field.endswith("_sha256"):
            record[field] = "0"*64
    assert api.validate_exchange_tree(record, expected_schema=identifier) == record
    missing = next(field for field in contract["required_fields"] if field != "schema")
    broken = deepcopy(record)
    del broken[missing]
    with pytest.raises(ValueError, match="missing fields"):
        api.validate_exchange_tree(broken, expected_schema=identifier)
    with pytest.raises(ValueError, match="nonfinite"):
        api.validate_exchange_tree({**record, "invalid_numeric_payload": [np.nan]})


@pytest.mark.parametrize("workers", [True, False, 0, -1, 129, 1.5, "4"])
@pytest.mark.parametrize("module,function,schema", [
    ("matrix_architect.zaff4", "run_zaff4_native_protocol", "matrix.architect.zaff4_native_request.v1"),
    ("matrix_architect.native_nonlocal_fit", "run_native_nonlocal_protocol", "matrix.architect.zaff4_nonlocal_request.v1"),
    ("matrix_architect.native_coupling_pruning", "run_native_coupling_pruning", "matrix.architect.native_coupling_pruning_request.v1"),
])
def test_native_requests_reject_invalid_workers_before_resources_or_files(tmp_path, monkeypatch, workers, module, function, schema):
    import importlib
    import resource
    monkeypatch.setattr(resource, "setrlimit", lambda *args: pytest.fail("resource side effect before validation"))
    source = tmp_path / "request.json"
    source.write_text(json.dumps(dict(schema=schema, workers=workers, required_host="host", memory_gib=128)))
    with pytest.raises(ValueError, match="workers"):
        getattr(importlib.import_module(module), function)(source)


def test_atomic_writer_preserves_old_artifact_on_rejection(tmp_path):
    path = tmp_path / "result.json"
    api.write_exchange_json(path, {"schema": "matrix.lock.assignment_workflow.v1", "peaks": [], "exploration": {}})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        api.write_exchange_json(path, {"schema": "matrix.lock.assignment_workflow.v1"})
    assert path.read_bytes() == original


def test_native_pic_loader_rejects_incomplete_and_falsely_promoted_objects(tmp_path):
    from matrix_architect.native_pic_field import load_native_pic_field
    path = tmp_path / "field.json"
    path.write_text(json.dumps(dict(schema="matrix.architect.native_pic_field.v1")))
    with pytest.raises(ValueError, match="incomplete"):
        load_native_pic_field(path)
