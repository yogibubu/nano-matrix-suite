#!/usr/bin/env python3
"""Measure rank-pruned CT overlap integrals against the full AO contraction."""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_fragment_ndo import (
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
    fragment_specs_from_oracle,
)


def tiled_waters(count: int):
    side = math.ceil(count ** (1.0 / 3.0))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    blocks, records, symbols = [], [], []
    for index in range(count):
        shift = 5.5 * np.asarray((index % side, (index // side) % side, index // (side * side)))
        angle = 0.63 * index
        twist = -0.29 * index
        rz = np.asarray(((np.cos(angle), -np.sin(angle), 0.0),
                         (np.sin(angle), np.cos(angle), 0.0), (0.0, 0.0, 1.0)))
        rx = np.asarray(((1.0, 0.0, 0.0),
                         (0.0, np.cos(twist), -np.sin(twist)),
                         (0.0, np.sin(twist), np.cos(twist))))
        offset = 3 * index
        blocks.append(monomer @ (rz @ rx).T + shift)
        records.append(SimpleNamespace(identifier=f"water-{index:04d}", atoms=(offset + 1, offset + 2, offset + 3)))
        symbols.extend(("O", "H", "H"))
    return tuple(symbols), np.vstack(blocks), fragment_specs_from_oracle(records)


def run_system(name, symbols, coordinates, fragments):
    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    energy_gradients = tuple(
        response.orbital_energy_gradient_hartree_per_bohr for response in responses
    )
    records = {}
    for max_aos in (1, 2, 4, None):
        start = time.perf_counter()
        excitations, work = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            coordinates * ANGSTROM_TO_BOHR,
            range_bohr=4.0,
            cutoff_bohr=20.0,
            ct_cutoff_bohr=20.0,
            orbital_energy_gradients=energy_gradients,
            max_aos_per_orbital=max_aos,
            return_work_report=True,
        )
        result = evaluate_perturbative_correction(
            excitations, fragment_count=len(fragments), coordinate_count=coordinates.size
        )
        records[str(max_aos) if max_aos is not None else "full"] = {
            "energy_hartree": result.energy_hartree,
            "gradient_hartree_per_bohr": result.gradient_hartree_per_bohr,
            "evaluated_contracted_overlaps": work.evaluated_contracted_overlaps,
            "possible_local_ao_pairs": work.possible_local_ao_pairs,
            "integral_fraction": work.integral_fraction,
            "included_excitations": result.included_single_excitations,
            "seconds": time.perf_counter() - start,
        }
    exact = records["full"]
    output = []
    for mode, item in records.items():
        gradient_delta = item["gradient_hartree_per_bohr"] - exact["gradient_hartree_per_bohr"]
        output.append({
            key: value for key, value in item.items() if key != "gradient_hartree_per_bohr"
        } | {
            "max_aos_per_orbital": None if mode == "full" else int(mode),
            "delta_energy_vs_full_hartree": item["energy_hartree"] - exact["energy_hartree"],
            "gradient_max_abs_delta_hartree_per_bohr": float(np.max(np.abs(gradient_delta), initial=0.0)),
            "gradient_rms_delta_hartree_per_bohr": float(np.sqrt(np.mean(gradient_delta**2))),
        })
    return {"system": name, "atoms": len(symbols), "fragments": len(fragments), "results": output}


def main() -> None:
    systems = []
    for count in (2, 8, 27):
        symbols, coordinates, fragments = tiled_waters(count)
        systems.append(run_system(f"tiled-water-{count}", symbols, coordinates, fragments))
    print(json.dumps({
        "protocol": {
            "fragment_partition": "one neutral singlet water per fragment, converted through fragment_specs_from_oracle",
            "geometry": "cubic tiled water, 5.5 Angstrom lattice spacing",
            "ct_range_bohr": 4.0,
            "pair_cutoff_bohr": 20.0,
            "rank_pruning": "retain the largest-magnitude K Cartesian AO coefficients per orbital; K=None is the exact full AO block",
            "exact_recovery": "increase K until every Cartesian AO on each fragment is retained",
        },
        "systems": systems,
    }, indent=2))


if __name__ == "__main__":
    main()
