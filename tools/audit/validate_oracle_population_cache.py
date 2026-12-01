#!/usr/bin/env python3
"""Read-only validation of ORACLE electronic population cache records."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

def validate(path: Path) -> dict[str, object]:
    errors = []
    try: data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc: return {"path": str(path), "status": "INVALID", "errors": [str(exc)]}
    for key in ("schema", "cache_key", "observables", "request"):
        if key not in data: errors.append(f"missing:{key}")
    observables = data.get("observables", {})
    for key in ("cm5_charges_e", "mayer_bond_orders"):
        values = observables.get(key)
        if values is None:
            errors.append(f"invalid:{key}")
        else:
            flattened = [value for row in values for value in (row if isinstance(row, list) else [row])]
            if not all(math.isfinite(float(value)) for value in flattened): errors.append(f"invalid:{key}")
    return {"path": str(path), "status": "VALID" if not errors else "INVALID", "errors": errors}

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path); args = p.parse_args()
    rows = [validate(path) for path in sorted(args.root.rglob("*.json"))]; payload = {"schema": "matrix.oracle.population_cache_validation.v1", "records": rows, "valid": all(row["status"] == "VALID" for row in rows)}; text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 0 if payload["valid"] else 1
if __name__ == "__main__": raise SystemExit(main())
