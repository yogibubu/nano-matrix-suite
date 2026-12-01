#!/usr/bin/env python3
"""Run the immutable whole-molecule LINK-XTB Hessian fit through protocol v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from matrix_gui.owner_engines.zaff_fit import execute_xtb_hessian_corpus


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign", type=Path,
        default=ROOT / "benchmarks/xtb_hessian_transferability/campaign.v1.json",
    )
    parser.add_argument(
        "--artifacts", type=Path,
        default=ROOT / "benchmarks/xtb_hessian_transferability/artifacts",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "benchmarks/xtb_hessian_transferability/fit/transferable_fit.v2.json",
    )
    args = parser.parse_args()
    result = execute_xtb_hessian_corpus(
        campaign=args.campaign, artifacts=args.artifacts, output=args.output,
    )
    print(
        f"LINK-XTB corpus fit: {result['status']}; "
        f"{result['selection']['factor_count']} factors; "
        f"plateau={result['selection']['plateau_detected']}"
    )
    for split, metrics in result["metrics"].items():
        print(
            f"{split}: RMS={metrics['frequency_rms_error_cm-1']:.3f} cm-1, "
            f"overlap={metrics['mean_assigned_mode_overlap']:.4f}"
        )


if __name__ == "__main__":
    main()
