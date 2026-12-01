#!/usr/bin/env python3
"""Merge shard manifests into one resumable LCB26 manifest."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path, required=True); args = p.parse_args()
    rows = {}
    for path in sorted(args.root.glob("manifest.shard-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("records", []): rows[str(row["identifier"])] = row
    records = [rows[key] for key in sorted(rows)]
    payload = {"schema": "oracle.lcb26.unified_library_manifest.v1", "library": "LCB26", "records": records, "record_count": len(records), "completed": sum(row.get("status") in {"DONE", "SKIP"} for row in records), "failed": sum(row.get("status") == "FAILED" for row in records), "resumable": True}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); print(f"MERGED {len(records)} records"); return 0 if payload["failed"] == 0 else 1
if __name__ == "__main__": raise SystemExit(main())
