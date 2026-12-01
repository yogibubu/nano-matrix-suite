#!/usr/bin/env python3
"""Report duplicate XYZ geometries before ORACLE QM submission."""
from __future__ import annotations
import argparse, hashlib
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("root", type=Path); p.add_argument("--output", type=Path); args = p.parse_args(); groups = {}
    for path in sorted(args.root.rglob("*.xyz")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(); key = hashlib.sha256("\n".join(line.strip() for line in lines[2:]).encode()).hexdigest(); groups.setdefault(key, []).append(str(path))
    duplicates = [paths for paths in groups.values() if len(paths) > 1]; payload = {"schema": "matrix.oracle.geometry_deduplication.v1", "geometry_count": sum(map(len, groups.values())), "unique_count": len(groups), "duplicate_groups": duplicates}; import json
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 0
if __name__ == "__main__": raise SystemExit(main())
