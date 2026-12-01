"""Measure cold import time for the public ORACLE package."""

from __future__ import annotations

import json
import subprocess
import sys
import time


def main() -> int:
    start = time.perf_counter()
    subprocess.run((sys.executable, "-c", "import matrix_oracle"), check=True)
    print(
        json.dumps(
            {
                "schema": "matrix.oracle.startup_benchmark.v1",
                "seconds": time.perf_counter() - start,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
