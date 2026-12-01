#!/usr/bin/env python3
"""Fail closed unless this interpreter can build every MATRIX native backend."""

from __future__ import annotations

import argparse
import json

try:
    from tools.build.native_build_contract import inspect_native_build_prerequisites
except ModuleNotFoundError:  # direct execution from tools/build
    from native_build_contract import inspect_native_build_prerequisites


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = inspect_native_build_prerequisites()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["qualified"] else "FAIL"
        print(f"MATRIX native build prerequisites: {status}")
        print(f"  Python.h: {report['python_header']}")
        print(f"  NumPy C API: {report['numpy_header']}")
        print(f"  C++ compiler: {report['compiler_path'] or report['compiler_command']}")
        for issue in report["issues"]:
            print(f"  ERROR: {issue}")
    return 0 if report["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
