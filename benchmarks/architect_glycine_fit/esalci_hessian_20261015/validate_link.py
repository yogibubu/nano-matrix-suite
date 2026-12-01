"""Run the frozen ZAFF3 dynamics artifact through LINK's production optimizer."""

from __future__ import annotations

import json
import pickle

import numpy as np

from fit import BOHR, OUT, Baseline
from matrix_architect.asymptotic_pic import asymptotic_pic_correction_design
from matrix_link.native_sycart import optimize_native_sycart


def main() -> None:
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    fitted = pickle.load(open(OUT / "local_fit_dynamics_final.pkl", "rb"))
    baseline = Baseline(primitives, base)
    factors = tuple(item.factors for item in fitted.corrections)
    coefficients = np.asarray([item.coefficient for item in fitted.corrections])
    reference = np.load(OUT / "point_residuals.npz")["coordinates"][0]

    def evaluate(xyz):
        xyz = np.asarray(xyz, dtype=float)
        value = baseline(xyz)
        energy, gradient = asymptotic_pic_correction_design(
            field, primitives, xyz, factors,
        )
        return (
            value.energy_hartree + float(energy @ coefficients),
            value.gradient_hartree_per_bohr.reshape(xyz.shape)
            + (gradient @ coefficients).reshape(xyz.shape) * BOHR,
        )

    # A deterministic nonstationary start makes this a real optimization gate,
    # while remaining inside the certified local basin.
    start = reference.copy()
    start[4, 0] += 0.003
    start[5, 1] -= 0.002
    result = optimize_native_sycart(
        evaluate,
        start,
        np.eye(start.size),
        max_steps=80,
        trust_radius=0.08,
        max_force=3.0e-5,
        rms_force=2.0e-5,
    )
    optimized = np.asarray(result["coordinates"], dtype=float)
    _energy, gradient = evaluate(optimized)
    report = {
        "schema": "matrix.architect.zaff3.link-optimization.v1",
        "field": "local_fit_dynamics_final.pkl",
        "optimizer": "LINK compiled SYCART",
        "converged": bool(result["converged"]),
        "iterations": int(result["iterations"]),
        "attempted_iterations": int(result["attempted_iterations"]),
        "gradient_max_Eh_bohr": float(np.max(np.abs(gradient))),
        "reference_rmsd_angstrom": float(np.sqrt(np.mean((optimized - reference) ** 2))),
        "initial_rmsd_angstrom": float(np.sqrt(np.mean((start - reference) ** 2))),
        "reference_rmsd_tolerance_angstrom": 1.0e-3,
        "optimizer_model": str(result["model"]),
    }
    report["accepted"] = bool(
        report["converged"] and report["gradient_max_Eh_bohr"] <= 3.0e-5
        and report["reference_rmsd_angstrom"] <= 1.0e-3
    )
    (OUT / "link_optimization_validation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
