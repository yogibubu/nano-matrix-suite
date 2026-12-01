#!/usr/bin/env python3
"""Check rank-pruned CT on a close-contact water dimer against full AO CT."""

from __future__ import annotations

import json
import statistics
import time

import numpy as np

from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_fragment_ndo import (
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
)
from matrix_fragment_ndo.model import FragmentSpec


def main() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    fragments = (FragmentSpec("water-A", (0, 1, 2)), FragmentSpec("water-B", (3, 4, 5)))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(atoms))
    energy_gradients = tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses)
    results = {}
    for rank in (1, None):
        elapsed = []
        final = None
        for _ in range(5):
            start = time.perf_counter()
            excitations = build_short_range_single_ct_excitations(
                fragments,
                reference.fragment_orbital_states,
                coordinates * ANGSTROM_TO_BOHR,
                range_bohr=4.0,
                cutoff_bohr=20.0,
                ct_cutoff_bohr=20.0,
                orbital_energy_gradients=energy_gradients,
                max_aos_per_orbital=rank,
            )
            correction = evaluate_perturbative_correction(
                excitations, fragment_count=len(fragments), coordinate_count=coordinates.size
            )
            elapsed.append(time.perf_counter() - start)
            final = (excitations, correction)
        assert final is not None
        excitations, correction = final
        label = "full_ao" if rank is None else f"rank_{rank}"
        results[label] = {
            "median_seconds": statistics.median(elapsed),
            "energy_hartree": correction.energy_hartree,
            "gradient_hartree_per_bohr": correction.gradient_hartree_per_bohr.tolist(),
            "single_excitations": correction.included_single_excitations,
            "coupling_count": len(excitations),
        }
    full = results["full_ao"]
    full_gradient = np.asarray(full["gradient_hartree_per_bohr"])
    for label, row in results.items():
        gradient_delta = np.asarray(row.pop("gradient_hartree_per_bohr")) - full_gradient
        row["delta_energy_vs_full_ao_hartree"] = row["energy_hartree"] - full["energy_hartree"]
        row["gradient_max_abs_delta_vs_full_ao_hartree_per_bohr"] = float(
            np.max(np.abs(gradient_delta), initial=0.0)
        )
        row["gradient_rms_delta_vs_full_ao_hartree_per_bohr"] = float(
            np.sqrt(np.mean(gradient_delta**2))
        )
    print(json.dumps({
        "protocol": {
            "system": "neutral singlet water dimer, 6 atoms, one water per fragment",
            "geometry_angstrom": "monomer coordinates ((0,0,0), (0.9572,0,0), (-0.239,0.927,0)); second monomer shifted by (2.9,0.5,0)",
            "ct_range_bohr": 4.0,
            "pair_cutoff_bohr": 20.0,
            "rank_definition": "retain the largest-magnitude K Cartesian AO coefficients per orbital; None is the full AO contraction",
            "timing_repeats": 5,
            "reference": "full AO contraction on the same fixed-charge fragment orbitals",
        },
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
