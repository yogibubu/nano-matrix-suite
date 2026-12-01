"""Audit the opt-in Lewis/LMO E+G route, including certification failures.

The sparse route is forced with an explicit AO domain. Dense FAST_XTB uses
the same nominal AO cutoff through its existing experimental environment
option. Timings use the ordinary TBLite-style SCC targets; a separate tighter
dense call is an accuracy reference and is excluded from timing comparisons.
No scaling or speedup is inferred from a successful single case.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.locality import LocalityPolicy


SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}


def _geometry(residues: int, glycine_script: Path | None):
    if residues == 8 and glycine_script is None:
        source = Path(__file__).with_name(
            "occupied_subspace_glycine8_geometry_20261001.json"
        )
        record = json.loads(source.read_text())
        symbols = tuple(record["symbols"])
        xyz = np.asarray(record["coordinates_angstrom"], dtype=float)
        numbers = np.asarray([{ "H": 1, "C": 6, "N": 7, "O": 8 }[x]
                              for x in symbols], dtype=np.int32)
    else:
        if glycine_script is None:
            raise ValueError("--glycine-script is required beyond eight residues")
        source = glycine_script.resolve()
        sys.path.insert(0, str(source.parent))
        try:
            namespace = runpy.run_path(str(source))
            numbers, xyz, _ = namespace["extended_glycine"](residues)
        finally:
            sys.path.pop(0)
        symbols = tuple(SYMBOLS[int(number)] for number in numbers)
    return source, symbols, np.asarray(numbers, dtype=np.int32), xyz


def _result(calculator, xyz, route, cutoff):
    start = perf_counter()
    try:
        if route == "sparse-lmo":
            result = calculator._single_point_sparse(
                xyz * ANGSTROM_TO_BOHR,
                locality_policy=LocalityPolicy(interaction_cutoff_bohr=cutoff),
                compute_bond_orders=False,
            )
        else:
            result = calculator.evaluate(
                xyz, compute_bond_orders=False, collect_telemetry=False,
            )
    except (RuntimeError, ValueError) as exc:
        return {"status": "failed", "seconds": perf_counter() - start,
                "reason": str(exc)}
    return {
        "status": "converged", "seconds": perf_counter() - start,
        "iterations": result.iterations,
        "energy_hartree": result.energy_hartree,
        "gradient_hartree_per_bohr": result.gradient_hartree_per_bohr.tolist(),
        "solver": result.density_solver,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residues", type=int, default=8)
    parser.add_argument("--glycine-script", type=Path)
    parser.add_argument("--cutoff-bohr", type=float, default=30.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.cutoff_bohr <= 0:
        parser.error("threads and cutoff must be positive")
    os.environ["MATRIX_GFN2_EXPERIMENTAL_SPARSE_LMO"] = "1"
    os.environ["MATRIX_EXPERIMENTAL_AO_PAIR_CUTOFF_BOHR"] = str(args.cutoff_bohr)
    source, symbols, numbers, xyz = _geometry(
        args.residues, args.glycine_script,
    )
    from tblite.interface import Calculator as TBLiteCalculator
    with threadpool_limits(limits=args.threads):
        pools = threadpool_info()
        if any(pool["num_threads"] != args.threads for pool in pools):
            raise RuntimeError("numerical thread pool escaped requested limit")
        sparse_calc = GFN2Calculator(
            symbols, density_solver="sparse-sp2", scf_convergence_mode="tblite",
        )
        dense_calc = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        sparse_result = _result(
            sparse_calc, xyz, "sparse-lmo", args.cutoff_bohr,
        )
        dense_result = _result(dense_calc, xyz, "dense", args.cutoff_bohr)
        tblite_calc = TBLiteCalculator(
            "GFN2-xTB", numbers, xyz * ANGSTROM_TO_BOHR,
        )
        tblite_calc.set("verbosity", 0)
        tblite_calc.set("accuracy", 1.0)
        start = perf_counter()
        tblite = tblite_calc.singlepoint()
        tblite_result = {
            "status": "converged", "seconds": perf_counter() - start,
            "energy_hartree": float(tblite.get("energy")),
            "gradient_hartree_per_bohr": np.asarray(
                tblite.get("gradient"), dtype=float,
            ).tolist(),
        }
        strict_calc = GFN2Calculator(
            symbols, scf_convergence_mode="tblite",
            scf_energy_tolerance_hartree=1.0e-11,
            scf_mixer_tolerance=1.0e-9,
        )
        strict_result = _result(strict_calc, xyz, "dense", args.cutoff_bohr)
    summary = {
        "source_geometry": str(source), "residues": args.residues,
        "atoms": len(numbers), "ao": sparse_calc._basis_template.norbitals,
        "cutoff_bohr": args.cutoff_bohr, "threads": args.threads,
        "scc_energy_tolerance_hartree": 1.0e-6,
        "scc_mixer_rms_tolerance": 2.0e-5,
        "scc_maximum_iterations": 250,
        "threadpools": pools,
        "sparse_lmo": sparse_result, "dense": dense_result,
        "tblite": tblite_result, "dense_strict_accuracy_reference": strict_result,
    }
    if sparse_result["status"] == strict_result["status"] == "converged":
        summary["sparse_vs_strict"] = {
            "delta_energy_hartree": (
                sparse_result["energy_hartree"] - strict_result["energy_hartree"]
            ),
            "maximum_gradient_difference_hartree_per_bohr": float(np.max(np.abs(
                np.asarray(sparse_result["gradient_hartree_per_bohr"])
                - np.asarray(strict_result["gradient_hartree_per_bohr"])
            ))),
        }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "residues": args.residues,
        "sparse": {key: sparse_result[key] for key in ("status", "seconds")},
        "dense_seconds": dense_result.get("seconds"),
        "tblite_seconds": tblite_result["seconds"],
        "accuracy": summary.get("sparse_vs_strict"),
        "failure": sparse_result.get("reason"),
    }, indent=2))


if __name__ == "__main__":
    main()
