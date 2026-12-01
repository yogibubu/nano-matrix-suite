#!/usr/bin/env python3
"""Extensive closed-shell sTDA scaling at fixed local chemical environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda_sparse import linear_scaling_stda


def read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    return (
        tuple(record[0] for record in records),
        np.asarray([[float(value) for value in record[1:4]] for record in records]),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copies", default="1,2,4,8")
    parser.add_argument("--separation-angstrom", type=float, default=60.0)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    base_atoms, base_coordinates = read_xyz(
        root / "benchmarks/matrix_gfn2_xtb_scaling/geometries/c12.xyz"
    )
    records: list[dict[str, float | int]] = []
    for copies in (int(value) for value in options.copies.split(",")):
        atoms = base_atoms * copies
        coordinates = np.vstack(
            [
                base_coordinates + np.asarray((options.separation_angstrom * copy, 0.0, 0.0))
                for copy in range(copies)
            ]
        )
        started = time.perf_counter()
        ground = GFN2Calculator(
            atoms, density_solver="sparse-sp2", sparse_sp2_min_orbitals=1
        ).evaluate(
            coordinates,
            compute_bond_orders=False,
            retain_local_projectors=True,
        )
        scf_seconds = time.perf_counter() - started
        if ground.sparse_projector_state is None:
            raise RuntimeError("sparse SCF did not retain its projector state")
        started = time.perf_counter()
        excited = linear_scaling_stda(
            ground.sparse_projector_state,
            roots=5,
            excitation_cutoff_bohr=6.0,
            coupling_cutoff_bohr=6.0,
        )
        tda_seconds = time.perf_counter() - started
        record = {
            "copies": copies,
            "atoms": len(atoms),
            "scf_seconds": scf_seconds,
            "tda_seconds": tda_seconds,
            "configurations": excited.excitation_space_size,
            "operator_nonzeros": excited.operator_nonzero_count,
        }
        records.append(record)
        print(record, flush=True)
    atoms = np.asarray([record["atoms"] for record in records], dtype=float)
    tda = np.asarray([record["tda_seconds"] for record in records])
    scf = np.asarray([record["scf_seconds"] for record in records])
    payload = {
        "schema": "matrix.stda.linear_scaling.v1",
        "protocol": "separated n-dodecane replicas; fixed 6 bohr local domains",
        "tda_exponent": float(np.polyfit(np.log(atoms), np.log(tda), 1)[0]),
        "scf_exponent": float(np.polyfit(np.log(atoms), np.log(scf), 1)[0]),
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
