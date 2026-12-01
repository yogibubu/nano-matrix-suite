#!/usr/bin/env python3
"""Validate the four-state ZAFF promotion ladder in a manifest."""
from __future__ import annotations
import argparse, json
from pathlib import Path

ORDER = ("ZAFF-fast", "ZAFF0", "ZAFF1", "ZAFF2")

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("manifest", type=Path); p.add_argument("--output", type=Path); args = p.parse_args(); data = json.loads(args.manifest.read_text(encoding="utf-8")); levels = data.get("levels", data.get("zaff_levels", [])); ids = [str(item.get("id", item.get("name", ""))) if isinstance(item, dict) else str(item) for item in levels]; errors = []
    if ids[:4] != list(ORDER): errors.append(f"expected_order:{ORDER}")
    for index, level in enumerate(ids):
        if level in {"ZAFF1", "ZAFF2"} and not data.get("qm_hessian", data.get("targeted_qm", True)): errors.append(f"missing_qm_hessian:{level}")
        if index and level == ids[index - 1]: errors.append(f"duplicate_level:{level}")
    payload = {"schema": "matrix.architect.zaff_level_consistency.v1", "valid": not errors, "levels": ids, "errors": errors}; text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 0 if not errors else 1
if __name__ == "__main__": raise SystemExit(main())
