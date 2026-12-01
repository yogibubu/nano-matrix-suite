#!/usr/bin/env python3
"""Run the frozen public CH3O blind fit through the LOCK CALPGM adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from matrix_rovib import run_calpgm_blind_fit, write_calpgm_fit_result


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "lock"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spfit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation-above-mhz", type=float, default=371000.0)
    args = parser.parse_args()
    result = run_calpgm_blind_fit(
        FIXTURES / "ch3o_2025_spfit.par",
        FIXTURES / "ch3o_2025_spfit.lin",
        executable=args.spfit,
        validation_above_MHz=args.validation_above_mhz,
    )
    write_calpgm_fit_result(args.out, result)
    print(
        f"training RMS={result['training']['rms_residual_MHz']:.6f} MHz; "
        f"validation RMS={result['validation']['rms_residual_MHz']:.6f} MHz"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

