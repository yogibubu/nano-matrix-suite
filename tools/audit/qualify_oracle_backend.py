#!/usr/bin/env python3
"""Read-only ORACLE host qualification report."""
from __future__ import annotations
import json
import platform
import sys
from matrix_oracle.dependencies import dependency_status
import importlib.util

def main() -> int:
    payload = {"schema": "matrix.oracle.hardware_qualification.v1",
               "platform": platform.platform(), "machine": platform.machine(),
               "python": sys.version.split()[0], "dependencies": dependency_status(),
               "reference_backend": "matrix-chem-reference",
               "compiled_backend": {name: importlib.util.find_spec(name) is not None
                                    for name in ("matrix_numerics", "matrix_mifune")}}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
