#!/usr/bin/env python3
"""Reproducible scaling audit for the persistent MIFUNE/ZAFF electrostatics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_architect import PersistentGaussianElectrostaticOperator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms", type=int, nargs="+", default=(256, 512, 1024, 2048))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--number-density-bohr3", type=float, default=0.004)
    parser.add_argument("--precision", type=float, default=1.0e-8)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        any(count < 2 for count in args.atoms)
        or args.repeats < 1
        or args.number_density_bohr3 <= 0.0
    ):
        parser.error("atom counts, repeats and number density must be positive")

    rng = np.random.default_rng(args.seed)
    rows = []
    for atom_count in args.atoms:
        box = (atom_count / args.number_density_bohr3) ** (1.0 / 3.0)
        coordinates = rng.uniform(0.0, box, size=(atom_count, 3))
        charges = rng.normal(size=atom_count)
        charges -= np.mean(charges)
        operator = PersistentGaussianElectrostaticOperator(
            charges,
            np.full(atom_count, 8, dtype=int),
            backend="fmm",
            fmm_precision=args.precision,
            fmm_minimum_atoms=2,
        )
        operator.evaluate(coordinates)
        start = time.perf_counter()
        for _ in range(args.repeats):
            displaced = coordinates + 1.0e-4 * rng.normal(size=coordinates.shape)
            operator.evaluate(displaced)
        seconds = (time.perf_counter() - start) / args.repeats
        rows.append(
            {
                "atoms": atom_count,
                "seconds_per_energy_gradient": seconds,
                "atom_steps_per_second": atom_count / seconds,
                "pair_list_rebuilds": operator.penetration_pairs.rebuild_count,
                "pair_list_reuses": operator.penetration_pairs.reuse_count,
            }
        )
    exponents = []
    for left, right in zip(rows, rows[1:], strict=False):
        exponents.append(
            float(
                np.log(
                    right["seconds_per_energy_gradient"]
                    / left["seconds_per_energy_gradient"]
                )
                / np.log(right["atoms"] / left["atoms"])
            )
        )
    payload = {
        "schema": "matrix.mifune.fmm_scaling.v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "precision": args.precision,
        "number_density_bohr3": args.number_density_bohr3,
        "repeats": args.repeats,
        "rows": rows,
        "successive_scaling_exponents": exponents,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
