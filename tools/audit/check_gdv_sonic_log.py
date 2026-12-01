#!/usr/bin/env python3
"""Report the state and numerical contract of a GDV/Gaussian SONIC job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from matrix_gaussian import diagnose_gdv_sonic_log


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check a running or completed GDV/Gaussian ReadAllGIC SONIC log."
    )
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-rank", type=int)
    parser.add_argument("--point-group")
    parser.add_argument("--require-frequency", action="store_true")
    parser.add_argument("--require-no-imaginary", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = diagnose_gdv_sonic_log(
        args.log,
        expected_rank=args.expected_rank,
        expected_point_group=args.point_group,
        require_frequency=args.require_frequency,
        require_no_imaginary=args.require_no_imaginary,
    )
    if args.json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"GDV SONIC status: {report['status']}")
        print(f"Log: {report['path']}")
        if report.get("last_rank") is not None:
            n_tred, n_rank = report["last_rank"]
            print(f"Last internal-coordinate rank: {n_rank}/{n_tred}")
        print(f"Normal terminations: {report.get('normal_termination_count', 0)}")
        print(f"Frequencies: {report.get('frequency_count', 0)}")
        if report.get("n_imag") is not None:
            print(f"NImag: {report['n_imag']}")
        for marker in report.get("fatal_markers", ()):
            print(f"Fatal marker: {marker}")
        for error in report.get("errors", ()):
            if report["status"] != "RUNNING" or "normal termination" not in error.lower():
                print(f"Check: {error}")
    return {"PASS": 0, "FAILED": 1, "RUNNING": 2, "MISSING": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
