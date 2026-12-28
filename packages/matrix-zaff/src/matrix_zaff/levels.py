"""Permanent, read-only definition of the certified ZAFF0--ZAFF4 hierarchy."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import json
from typing import Any

from .compatibility import migrate_zaff_level_manifest


ZAFF_LEVEL_MANIFEST_SCHEMA = "matrix.zaff.level_manifest.v2"


@lru_cache(maxsize=1)
def zaff_level_manifest() -> dict[str, Any]:
    path = files("matrix_zaff").joinpath("data/zaff_levels.json")
    payload = migrate_zaff_level_manifest(json.loads(path.read_text(encoding="utf-8")))
    if payload.get("schema") != ZAFF_LEVEL_MANIFEST_SCHEMA:
        raise ValueError("unsupported ZAFF level manifest")
    levels = payload.get("levels")
    identifiers = [f"ZAFF{index}" for index in range(5)]
    if not isinstance(levels, list) or [item.get("id") for item in levels] != identifiers:
        raise ValueError("ZAFF hierarchy must define ZAFF0 through ZAFF4 in order")
    if [item.get("extends") for item in levels] != [None, *identifiers[:-1]]:
        raise ValueError("ZAFF level inheritance is inconsistent")
    shared = payload.get("zaff0_zaff1_functional_contract", {})
    basis = str(shared.get("basis_id", ""))
    if (
        not basis
        or shared.get("identical_functional_forms") is not True
        or any(item.get("functional_basis") != basis for item in levels[:2])
    ):
        raise ValueError("ZAFF0 and ZAFF1 must share one functional-form basis")
    typing = payload.get("synthon_typing", {})
    fields = tuple(typing.get("descriptor_fields", ()))
    thresholds = tuple(float(value) for value in typing.get("component_thresholds", ()))
    if len(fields) != 11 or len(thresholds) != len(fields) or any(value <= 0.0 for value in thresholds):
        raise ValueError("ZAFF synthon thresholds are incomplete")
    return payload


def zaff_level(identifier: str) -> dict[str, Any]:
    requested = str(identifier).strip().casefold()
    matches = [
        item
        for item in zaff_level_manifest()["levels"]
        if requested
        in {
            str(item["id"]).casefold(),
            *(str(alias).casefold() for alias in item.get("aliases", ())),
        }
    ]
    if len(matches) != 1:
        raise KeyError(f"unknown or ambiguous ZAFF level: {identifier!r}")
    return dict(matches[0])


def zaff_synthon_type_thresholds() -> tuple[float, ...]:
    return tuple(
        float(value)
        for value in zaff_level_manifest()["synthon_typing"]["component_thresholds"]
    )


__all__ = [
    "ZAFF_LEVEL_MANIFEST_SCHEMA",
    "zaff_level",
    "zaff_level_manifest",
    "zaff_synthon_type_thresholds",
]
