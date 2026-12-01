#!/usr/bin/env python3
"""Assess ZAFF residual ledgers without changing fitted parameters."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("ledger", type=Path); p.add_argument("--warn", type=float, default=0.05); p.add_argument("--fail", type=float, default=0.15); p.add_argument("--output", type=Path); args = p.parse_args(); data = json.loads(args.ledger.read_text(encoding="utf-8")); value = float(data.get("relative_residual", data.get("residual_norm", math.inf))); status = "FAIL" if value > args.fail else "WARN" if value > args.warn else "PASS"; payload = {"schema": "matrix.architect.zaff_residual_diagnostic.v1", "value": value, "warn_threshold": args.warn, "fail_threshold": args.fail, "status": status, "source": str(args.ledger)}; text = json.dumps(payload, indent=2, sort_keys=True) + "\n"; print(text, end="")
    if args.output: args.output.write_text(text, encoding="utf-8")
    return 1 if status == "FAIL" else 0
if __name__ == "__main__": raise SystemExit(main())
