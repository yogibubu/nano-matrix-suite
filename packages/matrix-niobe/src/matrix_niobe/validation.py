"""Contract validation helpers for MATRIX artifacts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .analysis import _validated_matrix
from .schema_registry import schema_status
import json
from pathlib import Path


def validate_matrix(values: Any):
    """Validate and return a numeric finite matrix."""
    return _validated_matrix(values)


def validate_artifact_payload(
    payload: Mapping[str, object], *, expected_schema: str | None = None,
    required_keys: Sequence[str] = (),
) -> dict[str, object]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        errors.append("payload must be a mapping")
        payload = {}
    schema = payload.get("schema")
    if not isinstance(schema, str) or not schema.startswith("matrix."):
        errors.append("schema must be a MATRIX schema string")
    if expected_schema is not None and schema != expected_schema:
        errors.append(f"schema does not match expected {expected_schema}")
    missing = [key for key in required_keys if key not in payload]
    errors.extend(f"missing required key: {key}" for key in missing)
    status = schema_status(schema)
    return {"schema": "matrix.niobe.artifact_validation.v1", "valid": not errors,
            "artifact_schema": schema, "known_schema": status["known"], "errors": errors}


def validate_report_file(
    path: str | Path, *, expected_schema: str | None = None,
    required_keys: Sequence[str] = (),
) -> dict[str, object]:
    """Load and validate a JSON artifact without raising on contract errors."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"schema": "matrix.niobe.artifact_validation.v1", "valid": False, "artifact_schema": None, "errors": [f"cannot read JSON artifact: {exc}"]}
    return validate_artifact_payload(payload, expected_schema=expected_schema, required_keys=required_keys)
