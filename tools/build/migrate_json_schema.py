#!/usr/bin/env python3
"""Controlled schema-label migration for compatible JSON artifacts."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("root", type=Path); p.add_argument("--from-schema", required=True); p.add_argument("--to-schema", required=True); p.add_argument("--apply", action="store_true"); args = p.parse_args(); changed=0
    for path in sorted(args.root.rglob("*.json")):
        data=json.loads(path.read_text(encoding="utf-8"));
        if data.get("schema") != args.from_schema: continue
        changed += 1
        if args.apply: data["schema"] = args.to_schema; path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"matched={changed} apply={args.apply}"); return 0
if __name__=="__main__": raise SystemExit(main())
