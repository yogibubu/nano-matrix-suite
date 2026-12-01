#!/usr/bin/env python3
"""Build a derived LCB25/LCB26 synthon parameter table from JSON records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_architect import build_synthon_parameter_table


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="directory containing enrichment JSON files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapping", type=Path)
    args = parser.parse_args()
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.input.rglob("*.cm5_mayer.json"))
    ]
    mapping = {} if args.mapping is None else json.loads(args.mapping.read_text(encoding="utf-8"))
    payload = build_synthon_parameter_table(records, library_mapping=mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"rows={len(payload['rows'])} pending={len(payload['pending_rows'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
