#!/usr/bin/env python3
"""Validate the tracked LCB26 candidate-library manifest and geometries."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/lcb26/manifest.json"


def _formula(symbols: list[str]) -> str:
    counts = Counter(symbols)
    order = (["C"] if "C" in counts else []) + (["H"] if "H" in counts else [])
    order += sorted(symbol for symbol in counts if symbol not in {"C", "H"})
    return "".join(symbol + (str(counts[symbol]) if counts[symbol] != 1 else "") for symbol in order)


def validate_manifest(path: Path = MANIFEST) -> list[dict[str, object]]:
    payload = json.loads(path.read_text())
    if payload.get("schema") not in {"matrix.lcb26.manifest.v1", "matrix.lcb26.unified_library_manifest.v2"}:
        raise ValueError("unsupported LCB26 manifest schema")
    allowed = set(payload.get("allowed_levels", ())) or {"PL2", "PCS2", "L2"}
    identifiers: set[str] = set(); results = []
    for entry in payload.get("entries", ()):
        identifier = str(entry["id"])
        if identifier in identifiers:
            raise ValueError(f"duplicate LCB26 identifier: {identifier}")
        identifiers.add(identifier)
        if entry.get("level", entry.get("electronic_level", "")) not in allowed:
            raise ValueError(f"unsupported level for {identifier}: {entry['level']}")
        geometry = path.parent / entry["geometry"]
        lines = geometry.read_text().splitlines(); declared = int(lines[0])
        coordinate_rows = [line.split() for line in lines[2 : 2 + declared]]
        if len(coordinate_rows) != declared or any(len(row) < 4 for row in coordinate_rows):
            raise ValueError(f"invalid XYZ geometry for {identifier}")
        observed_formula = _formula([row[0] for row in coordinate_rows])
        if declared != int(entry["atom_count"]) or observed_formula != entry["formula"]:
            raise ValueError(f"composition mismatch for {identifier}: {declared} atoms, {observed_formula}")
        digest = hashlib.sha256(geometry.read_bytes()).hexdigest()
        if digest != entry["geometry_sha256"]:
            raise ValueError(f"SHA256 mismatch for {identifier}: {digest}")
        results.append({"id": identifier, "level": entry["level"], "atoms": declared,
                        "formula": observed_formula, "geometry_sha256": digest})
    if payload.get("schema") == "matrix.lcb26.unified_library_manifest.v2":
        index_path = path.parent / "enriched" / "index.json"
        index = json.loads(index_path.read_text())
        if int(index.get("record_count", -1)) != int(payload.get("record_count", -2)):
            raise ValueError("unified LCB26 index/manifest record-count mismatch")
        for row in index.get("records", ()):
            if row.get("ring_count") is None:
                raise ValueError(f"missing ORACLE ring count: {row.get('identifier')}")
            record_path = path.parent / row.get("record_path", "")
            geometry_path = path.parent / row.get("geometry_path", "")
            if not record_path.is_file() and not geometry_path.is_file():
                raise ValueError(f"missing indexed geometry/electronic record: {row.get('identifier')}")
    if not results:
        raise ValueError("LCB26 manifest contains no entries")
    return results


def main() -> int:
    print(json.dumps({"schema": "matrix.lcb26.validation.v1", "entries": validate_manifest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
