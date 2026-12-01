#!/usr/bin/env python3
"""Report ZAFF parameter coverage over electronic reference records."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("root", type=Path); p.add_argument("--output", type=Path); args = p.parse_args(); rows=[]
    for path in sorted(args.root.rglob("*.cm5_mayer.json")):
        d=json.loads(path.read_text(encoding="utf-8")); has_syn=bool(d.get("synthon_descriptors")); has_bond=bool(d.get("mayer_bond_components")); status="COMPLETE" if has_syn and has_bond else "PARTIAL" if has_syn or has_bond else "MISSING"; rows.append({"identifier":d.get("identifier",path.stem),"status":status})
    payload={"schema":"matrix.architect.zaff_parameter_coverage.v1","records":rows,"complete":sum(r["status"]=="COMPLETE" for r in rows),"partial":sum(r["status"]=="PARTIAL" for r in rows),"missing":sum(r["status"]=="MISSING" for r in rows)}; text=json.dumps(payload,indent=2,sort_keys=True)+"\n"; print(text,end="")
    if args.output: args.output.write_text(text,encoding="utf-8")
    return 0
if __name__=="__main__": raise SystemExit(main())
