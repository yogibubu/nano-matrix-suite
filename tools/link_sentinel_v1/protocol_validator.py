#!/usr/bin/env python3
"""Dependency-free validator for the frozen LINK-SENTINEL v1 envelope.

This deliberately checks the collaborator-facing wire contract without
importing MATRIX. JSON Schema remains the exhaustive machine-readable source.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


REQUEST_SCHEMA = "matrix.link.sentinel.request.v1"
RESPONSE_SCHEMA = "matrix.link.sentinel.response.v1"
PROTOCOL_VERSION = "1.0"
POINT_FORMS = (
    "variable_values",
    "variable_displacements",
    "sonic_values",
    "sonic_displacements",
)


def validate_request(message: object) -> dict[str, Any]:
    payload = _mapping(message, "request")
    _equal(payload, "schema", REQUEST_SCHEMA)
    _equal(payload, "sender", "LINK")
    _equal(payload, "receiver", "SENTINEL")
    _equal(payload, "protocol_version", PROTOCOL_VERSION)
    _identifier(payload, "run_id")
    _identifier(payload, "transaction_id")
    if not isinstance(payload.get("cycle"), int) or payload["cycle"] < 0:
        raise ValueError("cycle must be a non-negative integer")
    contract = _mapping(payload.get("coordinate_contract"), "coordinate_contract")
    exploration = _mapping(contract.get("pes_exploration"), "pes_exploration")
    _equal(exploration, "mode", "PES_EXPLORATION")
    retained_group = _identifier(exploration, "retained_group")
    pointwise_oracle = exploration.get("pointwise_oracle_symmetry")
    pointwise_projection = exploration.get("pointwise_cartesian_symmetrization")
    if not isinstance(pointwise_oracle, bool) or not isinstance(pointwise_projection, bool):
        raise ValueError("pointwise PES policies must be Boolean")
    if pointwise_oracle is not pointwise_projection:
        raise ValueError("pointwise Cartesian projection requires ORACLE symmetry")
    if pointwise_oracle is False and retained_group != "C1":
        raise ValueError("pointwise symmetry may be disabled only for independent C1 candidates")
    if exploration.get("separate_exocyclic_torsions") is not True:
        raise ValueError("separate_exocyclic_torsions must be true for PES exploration")
    active = _mapping(contract.get("active_variables"), "active_variables")
    labels = _strings(active.get("variable_labels"), "variable_labels")
    references = _numbers(active.get("reference_values"), "reference_values")
    if len(labels) != len(references):
        raise ValueError("variable labels/reference dimensions differ")
    points = payload.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("points must be a non-empty array")
    normalized_points = [_mapping(point, "point") for point in points]
    identifiers = [_identifier(point, "point_id") for point in normalized_points]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("point_id values must be unique")
    for point in normalized_points:
        symmetry = _mapping(point.get("point_symmetry"), "point_symmetry")
        _identifier(symmetry, "point_group")
        if not isinstance(symmetry.get("operation_count"), int):
            raise ValueError("point symmetry operation_count must be an integer")
    _finite(payload)
    return payload


def validate_response(
    message: object, request: dict[str, Any] | None = None
) -> dict[str, Any]:
    payload = _mapping(message, "response")
    _equal(payload, "schema", RESPONSE_SCHEMA)
    if payload.get("protocol_version", PROTOCOL_VERSION) != PROTOCOL_VERSION:
        raise ValueError("unsupported protocol_version")
    if payload.get("status") not in {"continue", "complete", "error"}:
        raise ValueError("status must be continue, complete or error")
    if request is not None:
        for key in ("run_id", "transaction_id", "cycle"):
            if key in payload and payload[key] != request[key]:
                raise ValueError(f"response {key} does not match request")
    next_points = payload.get("next_points", [])
    if not isinstance(next_points, list):
        raise ValueError("next_points must be an array")
    identifiers = []
    for raw in next_points:
        point = _mapping(raw, "next point")
        identifiers.append(_identifier(point, "point_id"))
        direct = sum(key in point for key in POINT_FORMS)
        nested = sum(
            key in point.get(group, {})
            for group in ("active_variables", "sonic")
            for key in ("values", "displacements")
        )
        if direct + nested != 1:
            raise ValueError("each next point must contain exactly one coordinate vector")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("next point_id values must be unique")
    if payload["status"] == "continue" and not next_points:
        raise ValueError("continue requires at least one next point")
    if payload["status"] == "complete" and next_points:
        raise ValueError("complete cannot contain next points")
    if payload["status"] == "error" and not payload.get("errors"):
        raise ValueError("error requires an errors array")
    _finite(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("request", "response"))
    parser.add_argument("message", type=Path)
    parser.add_argument("--request", type=Path, help="Matching request for response validation")
    args = parser.parse_args()
    message = json.loads(args.message.read_text(encoding="utf-8"))
    if args.kind == "request":
        validate_request(message)
    else:
        request = (
            validate_request(json.loads(args.request.read_text(encoding="utf-8")))
            if args.request
            else None
        )
        validate_response(message, request)
    print(f"valid {args.kind}: {args.message}")
    return 0


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _equal(payload: dict[str, Any], key: str, expected: object) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} must be {expected!r}")


def _identifier(payload: dict[str, Any], key: str) -> str:
    value = str(payload.get(key, "")).strip()
    if not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not value or any(not str(item) for item in value):
        raise ValueError(f"{name} must be a non-empty string array")
    return [str(item) for item in value]


def _numbers(value: object, name: str) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} contains a non-finite value")
    return result


def _finite(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("NaN and infinity are forbidden")
    if isinstance(value, dict):
        for child in value.values():
            _finite(child)
    elif isinstance(value, list):
        for child in value:
            _finite(child)


if __name__ == "__main__":
    raise SystemExit(main())
