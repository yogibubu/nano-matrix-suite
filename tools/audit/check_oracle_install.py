#!/usr/bin/env python3
"""Verify an installed ORACLE package and its required imports."""
from __future__ import annotations
import json
import importlib.util
import sys

def main() -> int:
    required = ("numpy", "matrix_core", "matrix_chem", "matrix_oracle")
    modules = {name: importlib.util.find_spec(name) is not None for name in required}
    payload = {"schema": "matrix.oracle.install_check.v1", "python": sys.version.split()[0], "modules": modules,
               "status": "PASS" if all(modules.values()) else "FAIL"}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "PASS" else 2

if __name__ == "__main__": raise SystemExit(main())
