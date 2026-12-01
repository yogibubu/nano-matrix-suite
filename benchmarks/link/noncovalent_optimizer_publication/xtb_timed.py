#!/usr/bin/env python3
"""Transparent timing wrapper for the native xTB executable."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter


def main() -> int:
    executable = os.environ.get("MATRIX_REAL_XTB") or shutil.which("xtb")
    if not executable:
        raise SystemExit("xTB executable not found")
    started = perf_counter()
    completed = subprocess.run([executable, *sys.argv[1:]], check=False)
    elapsed = perf_counter() - started
    timing_path = os.environ.get("MATRIX_XTB_TIMING_LOG")
    if timing_path:
        with Path(timing_path).open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "argv": sys.argv[1:],
                        "returncode": completed.returncode,
                        "wall_seconds": elapsed,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
