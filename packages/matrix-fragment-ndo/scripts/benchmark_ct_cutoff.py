#!/usr/bin/env python3
"""Measure the CT-only spatial cutoff against the full overlap-pair range."""

from __future__ import annotations

import json
import time

import numpy as np

from benchmark_simplified_ct_integrals import tiled_waters
def _measure(name, symbols, coordinates, fragments):
    # The comparison helper already uses exact full-AO CT with analytic gradients.
    from matrix_fragment_ndo import (
        analytic_fragment_responses,
        build_short_range_single_ct_excitations,
        evaluate_isolated_fragment_reference,
        evaluate_perturbative_correction,
    )
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    derivatives = tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses)
    results = {}
    for cutoff in (6.0, 8.0, 10.0, 12.0, 20.0):
        start = time.perf_counter()
        excitations = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            coordinates * ANGSTROM_TO_BOHR,
            range_bohr=4.0,
            cutoff_bohr=20.0,
            ct_cutoff_bohr=cutoff,
            orbital_energy_gradients=derivatives,
        )
        value = evaluate_perturbative_correction(
            excitations, fragment_count=len(fragments), coordinate_count=coordinates.size
        )
        results[str(cutoff)] = {
            "seconds": time.perf_counter() - start,
            "active_transitions": value.included_single_excitations,
            "energy_hartree": value.energy_hartree,
            "gradient_hartree_per_bohr": value.gradient_hartree_per_bohr.tolist(),
        }
    full = np.asarray(results["20.0"]["gradient_hartree_per_bohr"])
    for row in results.values():
        gradient = np.asarray(row.pop("gradient_hartree_per_bohr"))
        delta = gradient - full
        row["delta_energy_vs_20bohr_hartree"] = row["energy_hartree"] - results["20.0"]["energy_hartree"]
        row["gradient_max_abs_delta_vs_20bohr_hartree_per_bohr"] = float(
            np.max(np.abs(delta), initial=0.0)
        )
        row["gradient_rms_delta_vs_20bohr_hartree_per_bohr"] = float(
            np.sqrt(np.mean(delta**2))
        )
    return {"system": name, "atoms": len(symbols), "fragments": len(fragments), "results": results}


def main() -> None:
    from matrix_fragment_ndo import FragmentSpec

    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    dimer_coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    systems = [_measure(
        "close-water-dimer",
        ("O", "H", "H", "O", "H", "H"),
        dimer_coordinates,
        (FragmentSpec("water-A", (0, 1, 2)), FragmentSpec("water-B", (3, 4, 5))),
    )]
    symbols, coordinates, fragments = tiled_waters(27)
    systems.append(_measure("tiled-water-27", symbols, coordinates, fragments))
    print(json.dumps({
        "protocol": {
            "ct_range_bohr": 4.0,
            "comparison_cutoff_bohr": 20.0,
            "ct_neighbor_cutoffs_bohr": [6.0, 8.0, 10.0, 12.0, 20.0],
            "approximation": "retain directed occupied-to-virtual channels only when the centroid of the occupied MO centers and the centroid of the virtual MO centers are within the cutoff; retained fragment-pair directions use the complete cross-fragment AO block",
            "reference": "full AO CT with 20-bohr pair cutoff",
        },
        "systems": systems,
    }, indent=2))


if __name__ == "__main__":
    main()
