#!/usr/bin/env python3
"""Regenerate the versioned ORACLE perception-robustness manuscript data."""

from __future__ import annotations

import argparse
from pathlib import Path

from matrix_oracle.robustness_dataset import write_robustness_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=(
            Path(__file__).resolve().parents[2]
            / "packages"
            / "matrix-oracle"
            / "src"
            / "matrix_oracle"
            / "data"
            / "robustness"
        ),
    )
    parser.add_argument("--perturbations", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    output = arguments.output_directory
    json_path, csv_path = write_robustness_dataset(
        output / "perception_robustness_v1.json",
        output / "perception_robustness_v1.csv",
        perturbation_count=arguments.perturbations,
        parallel_workers=arguments.workers,
    )
    print(json_path)
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
