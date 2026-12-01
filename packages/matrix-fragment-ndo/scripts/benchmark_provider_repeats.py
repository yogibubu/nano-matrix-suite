#!/usr/bin/env python3
"""Three-repeat timing and accuracy check for exact and FMM water-cluster providers."""

from __future__ import annotations

import json
import statistics
import time

import numpy as np

from benchmark_cutoff_and_clusters import evaluate_provider, water_cluster
from matrix_fragment_ndo import evaluate_isolated_fragment_reference


REPEATS = 3


def main() -> None:
    symbols, coordinates, fragments = water_cluster(27)
    start = time.perf_counter()
    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    reference_seconds = time.perf_counter() - start
    trials = {"all_pairs": [], "fmm_local20": []}
    for method, cutoff, use_fmm in (("all_pairs", 1000.0, False), ("fmm_local20", 20.0, True)):
        for repetition in range(REPEATS):
            result = evaluate_provider(
                symbols, coordinates, fragments, reference, cutoff, use_fmm=use_fmm
            )
            trials[method].append({
                "repetition": repetition + 1,
                "provider_seconds": result["provider_seconds"],
                "end_to_end_seconds": result["provider_seconds"] + reference_seconds,
                "stage_seconds": result["provider_stage_seconds"],
                "energy_hartree": result["energy_hartree"],
                "gradient_hartree_per_bohr": result["gradient_hartree_per_bohr"].tolist(),
                "ndo_energy_hartree": result["ndo_energy_hartree"],
                "dispersion_energy_hartree": result["dispersion_energy_hartree"],
                "ct_energy_hartree": result["ct_energy_hartree"],
                "ct_transition_count": result["ct_transition_count"],
            })
    exact = trials["all_pairs"][0]
    exact_gradient = np.asarray(exact["gradient_hartree_per_bohr"])
    summaries = {}
    for method, rows in trials.items():
        times = [row["end_to_end_seconds"] for row in rows]
        for row in rows:
            gradient = np.asarray(row.pop("gradient_hartree_per_bohr"))
            delta = gradient - exact_gradient
            row["energy_delta_vs_all_pairs_hartree"] = row["energy_hartree"] - exact["energy_hartree"]
            row["gradient_max_abs_delta_hartree_per_bohr"] = float(np.max(np.abs(delta), initial=0.0))
            row["gradient_rms_delta_hartree_per_bohr"] = float(np.sqrt(np.mean(delta**2)))
        summaries[method] = {
            "median_end_to_end_seconds": statistics.median(times),
            "min_end_to_end_seconds": min(times),
            "max_end_to_end_seconds": max(times),
        }
    print(json.dumps({
        "protocol": {
            "system": "27 tiled water fragments, 81 atoms",
            "cluster_spacing_angstrom": 5.5,
            "reference_fragment_scf_seconds": reference_seconds,
            "repeats_per_path": REPEATS,
            "all_pairs_cutoff_bohr": 1000.0,
            "FMM_plus_local_D4_CT_cutoff_bohr": 20.0,
            "default_CT_neighbor_cutoff_bohr": 12.0,
            "FMM_precision": 1.0e-11,
            "timing_includes": ["analytic fragment response", "NDO", "repulsion and D4", "CT overlap integrals and perturbation"],
        },
        "summary": summaries,
        "trials": trials,
    }, indent=2))


if __name__ == "__main__":
    main()
