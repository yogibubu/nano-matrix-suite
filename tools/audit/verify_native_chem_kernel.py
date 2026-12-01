#!/usr/bin/env python3
"""Fail-closed check for the compiled MATRIX-CHEM primitive kernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_chem.primitive_coordinates import compiled_chem_kernel_identity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    identity = compiled_chem_kernel_identity()
    if identity.get("implementation") == "unavailable":
        raise SystemExit("matrix_chem._chem_native is unavailable")
    payload = {"schema": "matrix.native_chem_kernel.v1", "kernel": identity}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
