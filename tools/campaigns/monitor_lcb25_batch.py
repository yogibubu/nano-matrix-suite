#!/usr/bin/env python3
"""Read-only Keymaker-facing monitor for the four LCB25 shards."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--log-root", type=Path, required=True); p.add_argument("--shards", type=int, default=4); p.add_argument("--output", type=Path); args = p.parse_args()
    rows = []
    for index in range(args.shards):
        path = args.log_root / f"lcb25_l0_population.{index}.log"; text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        rows.append({"shard": index, "log": str(path), "completed": len(re.findall(r"^(?:DONE|SKIP) ", text, re.MULTILINE)), "failed": len(re.findall(r"^FAILED ", text, re.MULTILINE)), "last": text.splitlines()[-1] if text.splitlines() else ""})
    payload = {"schema": "matrix.keymaker.lcb25_batch_monitor.v1", "shards": rows, "completed": sum(row["completed"] for row in rows), "failed": sum(row["failed"] for row in rows), "status": "FAILED" if any(row["failed"] for row in rows) else "RUNNING"}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 1 if payload["failed"] else 0
if __name__ == "__main__": raise SystemExit(main())
