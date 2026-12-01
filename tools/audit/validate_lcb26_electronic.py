#!/usr/bin/env python3
"""Validate and aggregate unified LCB26 electronic-reference records."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "matrix.lcb26.unified_electronic_reference.v1"
REQUIRED = (
    "cm5_raw_e", "cm5_charges_e", "mayer_bond_orders", "mayer_bond_components",
    "synthon_descriptors", "geometry_sha256", "cm5_provenance", "mayer_provenance",
)


def validate(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED if key not in data]
    charges = data.get("cm5_raw_e", data.get("cm5_charges_e", []))
    errors = list(missing)
    if not charges or not all(isinstance(value, (float, int)) for value in charges):
        errors.append("cm5_raw_e_not_numeric")
    elif not all(math.isfinite(float(value)) for value in charges):
        errors.append("cm5_not_finite")
    elif abs(float(sum(charges)) - float(data.get("charge", 0.0))) > 1.0e-6:
        errors.append("cm5_charge_not_conserved")
    matrix = data.get("mayer_bond_orders", [])
    if not matrix or any(len(row) != len(matrix) for row in matrix) or any(
        not math.isfinite(float(value)) for row in matrix for value in row
    ):
        errors.append("mayer_matrix_invalid")
    if not data.get("converged", False):
        errors.append("not_converged")
    return {"path": str(path), "identifier": data.get("identifier", path.stem), "source_library": data.get("source_library", "UNKNOWN"), "status": "VALID" if not errors else "INVALID", "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    records = [validate(path) for path in sorted(args.root.rglob("*.cm5_mayer.json"))]
    digest = hashlib.sha256()
    for record in records:
        path = Path(str(record["path"])); digest.update(path.name.encode()); digest.update(path.read_bytes())
    payload = {"schema": SCHEMA, "records": records, "record_count": len(records), "valid_count": sum(r["status"] == "VALID" for r in records), "artifact_sha256": digest.hexdigest(), "libraries": sorted({str(r["source_library"]) for r in records})}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.manifest_output:
        args.manifest_output.write_text(text, encoding="utf-8")
    return 0 if payload["valid_count"] == payload["record_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
