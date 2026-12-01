#!/usr/bin/env python3
"""Reproduce the experimental dense fragment-guess comparison on 64 waters.

The coupled case is an unchanged MD prefix. The weak-coupling control keeps
each water geometry and translates whole molecules 12 Angstrom apart on x.
Both use the same GFN2 model and TBLite-style SCC stopping targets.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np

from matrix_gfn2 import GFN2Calculator


def load_water_prefix(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text().splitlines()
    count = int(lines[0])
    if count < 192:
        raise ValueError("at least 64 waters are required")
    records = [line.split() for line in lines[2:194]]
    atoms = tuple(record[0] for record in records)
    if atoms != ("O", "H", "H") * 64:
        raise ValueError("expected 64 intact O-H-H waters in source order")
    return atoms, np.asarray([[float(x) for x in row[1:4]] for row in records])


def evaluate(atoms: tuple[str, ...], coordinates: np.ndarray, mode: str) -> dict:
    os.environ.pop("MATRIX_EXPERIMENTAL_NEUTRAL_FRAGMENT_SCF", None)
    os.environ.pop("MATRIX_EXPERIMENTAL_ORACLE_LOCAL_GUESS", None)
    if mode == "fragment":
        os.environ["MATRIX_EXPERIMENTAL_NEUTRAL_FRAGMENT_SCF"] = "1"
    elif mode == "oracle":
        os.environ["MATRIX_EXPERIMENTAL_ORACLE_LOCAL_GUESS"] = "1"
    calculator = GFN2Calculator(
        atoms, scf_convergence_mode="tblite",
        scf_energy_tolerance_hartree=1.0e-6,
        scf_mixer_tolerance=2.0e-5,
        maximum_scf_iterations=250,
    )
    started = perf_counter()
    result = calculator.evaluate(
        coordinates, compute_bond_orders=False, collect_telemetry=False
    )
    return {
        "seconds": perf_counter() - started,
        "iterations": int(result.iterations),
        "energy_hartree": float(result.energy_hartree),
        "gradient": np.asarray(result.gradient_hartree_per_bohr).tolist(),
        "fragment": calculator._last_fragment_scf_guess,
        "oracle": calculator._last_oracle_region_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campaigns", type=int, default=5)
    args = parser.parse_args()
    if args.campaigns < 1:
        raise ValueError("campaigns must be positive")
    atoms, md_coordinates = load_water_prefix(args.xyz)
    controls = md_coordinates.copy()
    for water in range(64):
        controls[3 * water:3 * water + 3, 0] += 12.0 * water
    data = {
        "schema": "fast_xtb.dense_fragment_guess.v1",
        "source_xyz": str(args.xyz.resolve()),
        "source_sha256": sha256(args.xyz.read_bytes()).hexdigest(),
        "protocol": {
            "waters": 64, "property": "energy and analytic gradient",
            "scf_mode": "tblite", "energy_tolerance_hartree": 1.0e-6,
            "mixer_rms_tolerance": 2.0e-5, "maximum_iterations": 250,
            "campaigns": args.campaigns,
            "weak_control_translation_angstrom": 12.0,
            "threads": {key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "MATRIX_GFN2_NATIVE_THREADS"
            )},
        },
        "cases": {},
    }
    for case, coordinates in (("md64", md_coordinates), ("separated64", controls)):
        records = []
        for campaign in range(args.campaigns + 1):
            order = ("canonical", "fragment", "oracle")
            if campaign % 2:
                order = order[::-1]
            for mode in order:
                result = evaluate(atoms, coordinates, mode)
                if campaign:
                    records.append({"campaign": campaign, "mode": mode, **result})
        summary = {}
        canonical = next(record for record in records if record["mode"] == "canonical")
        reference_gradient = np.asarray(canonical["gradient"])
        for mode in ("canonical", "fragment", "oracle"):
            group = [record for record in records if record["mode"] == mode]
            summary[mode] = {
                "median_seconds": statistics.median(r["seconds"] for r in group),
                "iterations": [r["iterations"] for r in group],
                "maximum_energy_difference_hartree": max(
                    abs(r["energy_hartree"] - canonical["energy_hartree"])
                    for r in group
                ),
                "maximum_gradient_difference_hartree_per_bohr": max(
                    float(np.max(np.abs(np.asarray(r["gradient"]) - reference_gradient)))
                    for r in group
                ),
                "selected": [r["fragment"].get("selected", False) for r in group],
            }
        data["cases"][case] = {"summary": summary, "records": records}
        print(case, summary, flush=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
