#!/usr/bin/env python3
"""Report availability of the reference and compiled SMITH backends."""

from __future__ import annotations

import importlib.util
import json
import platform


def main() -> int:
    compiled = importlib.util.find_spec("matrix_smith.runtime.gicforge_service") is not None
    print(
        json.dumps(
            {
                "schema": "matrix.smith.backend_qualification.v1",
                "machine": platform.machine(),
                "python_reference": True,
                "fortran_extension": compiled,
                "status": "COMPILED_AVAILABLE" if compiled else "REFERENCE_ONLY",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
