#!/usr/bin/env python3
"""Audit bond-context coverage for attachment parameterization."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def audit(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8")); n = len(data.get("atoms", [])); degree = [0] * n
    for bond in data.get("mayer_bond_components", []):
        atoms = bond.get("atoms", [])
        if len(atoms) == 2:
            for atom in atoms:
                if 1 <= int(atom) <= n: degree[int(atom) - 1] += 1
    under = [i + 1 for i, value in enumerate(degree) if value < 1]
    return {"identifier": data.get("identifier", path.stem), "status": "UNDERDETERMINED" if under else "COVERED", "under_determined_atoms": under, "bond_context_count": sum(degree)}

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path); args = p.parse_args()
    rows = [audit(path) for path in sorted(args.root.rglob("*.cm5_mayer.json"))]
    payload = {"schema": "matrix.lcb26.attachment_context_audit.v1", "records": rows, "covered": sum(row["status"] == "COVERED" for row in rows), "under_determined": sum(row["status"] != "COVERED" for row in rows)}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 0
if __name__ == "__main__": raise SystemExit(main())
