"""Single read-only compatibility boundary for pre-ZAFF schema identifiers.

The adapter never writes files and never exposes a second runtime API.  It only
normalizes historical schema identifiers while data enters the canonical ZAFF
implementation.
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Mapping


LEGACY_ZAFF_SCHEMA_PREFIX = "matrix.zion."
ZAFF_SCHEMA_PREFIX = "matrix.zaff."
ZAFF_LEVEL_MANIFEST_V1 = "matrix.zaff.level_manifest.v1"
ZAFF_LEVEL_MANIFEST_V2 = "matrix.zaff.level_manifest.v2"


def normalize_legacy_zaff_payload(value: Any) -> Any:
    """Return a detached payload with historical schema identifiers upgraded."""

    if isinstance(value, Mapping):
        return {
            key: normalize_legacy_zaff_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalize_legacy_zaff_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_legacy_zaff_payload(item) for item in value)
    if isinstance(value, str) and value.startswith(LEGACY_ZAFF_SCHEMA_PREFIX):
        return ZAFF_SCHEMA_PREFIX + value.removeprefix(LEGACY_ZAFF_SCHEMA_PREFIX)
    return value


def load_zaff_json(path: Path | str) -> Any:
    """Read JSON and normalize only historical ZAFF schema identifiers."""

    source = Path(path).expanduser().resolve()
    return normalize_legacy_zaff_payload(
        json.loads(source.read_text(encoding="utf-8"))
    )


def migrate_zaff_level_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Upgrade the former FAST/ZAFF0--2 ladder to canonical ZAFF0--4."""

    normalized = normalize_legacy_zaff_payload(payload)
    if normalized.get("schema") == ZAFF_LEVEL_MANIFEST_V2:
        return dict(normalized)
    if normalized.get("schema") != ZAFF_LEVEL_MANIFEST_V1:
        raise ValueError("unsupported ZAFF level manifest schema")
    old_levels = list(normalized.get("levels", ()))
    expected = ("ZAFF-fast", "ZAFF0", "ZAFF1", "ZAFF2")
    if tuple(item.get("id") for item in old_levels) != expected:
        raise ValueError("legacy ZAFF ladder has an unknown level ordering")
    migrated: list[dict[str, Any]] = []
    aliases = (
        ("FAST", "ZAFF-fast", "ZFAST"),
        ("LEGACY-ZAFF0", "Z0-diagonal"),
        ("LEGACY-ZAFF1", "ZAFF-flex"),
        ("LEGACY-ZAFF2", "ZAFF-full"),
    )
    for index, item in enumerate(old_levels):
        level = dict(item)
        level["id"] = f"ZAFF{index}"
        level["extends"] = None if index == 0 else f"ZAFF{index - 1}"
        level["aliases"] = sorted(
            set(str(value) for value in (*level.get("aliases", ()), *aliases[index]))
        )
        level["migration_source_id"] = item["id"]
        migrated.append(level)
    migrated.append(
        {
            "id": "ZAFF4",
            "aliases": ["Z4"],
            "extends": "ZAFF3",
            "geometry": "rank-complete observed cubic and quartic response",
            "active_terms": ["all migrated ZAFF3 terms", "explicitly observed rank-completing terms"],
            "parameter_owner": "ARCHITECT",
            "required_qm_derivatives": ["independent rank-completing observations"],
            "migration_source_id": None,
            "availability": "REQUIRES_NEW_CERTIFICATION"
        }
    )
    result = dict(normalized)
    result["schema"] = ZAFF_LEVEL_MANIFEST_V2
    result["version"] = "2.0.0-migrated"
    result["levels"] = migrated
    result["migration"] = {
        "source_schema": ZAFF_LEVEL_MANIFEST_V1,
        "zaff4_requires_new_certification": True,
    }
    return result


__all__ = [
    "LEGACY_ZAFF_SCHEMA_PREFIX",
    "ZAFF_SCHEMA_PREFIX",
    "ZAFF_LEVEL_MANIFEST_V1",
    "ZAFF_LEVEL_MANIFEST_V2",
    "load_zaff_json",
    "normalize_legacy_zaff_payload",
    "migrate_zaff_level_manifest",
]
