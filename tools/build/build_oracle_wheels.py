#!/usr/bin/env python3
"""Build a local wheelhouse for offline ORACLE installation."""
from __future__ import annotations
import argparse, subprocess, sys
import hashlib, json
from pathlib import Path

def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("output", type=Path); args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    packages=("packages/matrix-core", "packages/matrix-chem", "packages/matrix-qm", "packages/matrix-switch", "packages/matrix-oracle")
    subprocess.run((sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(args.output), *packages), check=True)
    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob("*.whl")}
    (args.output/"SHA256SUMS.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return 0
if __name__ == "__main__": raise SystemExit(main())
