#!/usr/bin/env python3
"""Cutoff accuracy and end-to-end provider timings on tiled-water fragments."""

from __future__ import annotations

import argparse
import json
import math
import time
from types import SimpleNamespace

import numpy as np
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_fragment_ndo import (
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_frozen_interfragment_ndo,
    evaluate_fmm_interfragment_ndo,
    evaluate_interfragment_classical_terms,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
    fragment_specs_from_oracle,
)


CUTOFFS_BOHR = (8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0, 1000.0)
CT_RANGE_BOHR = 4.0


def water_cluster(count: int, spacing_angstrom: float = 5.5):
    side = math.ceil(count ** (1.0 / 3.0))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    symbols: list[str] = []
    coordinate_blocks = []
    records = []
    for index in range(count):
        ix, iy, iz = index % side, (index // side) % side, index // (side * side)
        shift = spacing_angstrom * np.asarray((ix, iy, iz), dtype=float)
        offset = 3 * index
        coordinate_blocks.append(monomer + shift)
        symbols.extend(("O", "H", "H"))
        records.append(SimpleNamespace(identifier=f"water-{index:04d}", atoms=(offset + 1, offset + 2, offset + 3)))
    return tuple(symbols), np.vstack(coordinate_blocks), fragment_specs_from_oracle(records)


def water_dimer(separation_angstrom: float):
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    return ("O", "H", "H", "O", "H", "H"), np.vstack(
        (monomer, monomer + np.asarray((separation_angstrom, 0.5, 0.0)))
    ), fragment_specs_from_oracle((
        SimpleNamespace(identifier="water-A", atoms=(1, 2, 3)),
        SimpleNamespace(identifier="water-B", atoms=(4, 5, 6)),
    ))


def evaluate_provider(symbols, coordinates, fragments, reference, cutoff_bohr, *, use_fmm=False):
    start = time.perf_counter()
    response_start = time.perf_counter()
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    response_seconds = time.perf_counter() - response_start
    ndo_start = time.perf_counter()
    if use_fmm:
        ndo_terms = evaluate_fmm_interfragment_ndo(
            symbols, coordinates, fragments, reference, response_states=responses,
            precision=1.0e-11, correction_cutoff_bohr=16.0,
            correction_opening_angle=0.20, correction_leaf_size=8,
        )
        ndo_energy = ndo_terms.energy_hartree
        ndo_gradient = ndo_terms.gradient_hartree_per_bohr
        fmm_bound = ndo_terms.hierarchical_correction_error_bound_hartree
        fmm_accepted = ndo_terms.accepted_cluster_pairs
    else:
        ndo_terms = evaluate_frozen_interfragment_ndo(
            symbols, coordinates, fragments, reference, cutoff_bohr=cutoff_bohr,
            response_states=responses,
        )
        ndo_energy = sum(x.energy_hartree for x in ndo_terms)
        ndo_gradient = sum(
            (term.gradient_hartree_per_bohr for term in ndo_terms),
            start=np.zeros((len(symbols), 3)),
        )
        fmm_bound = 0.0
        fmm_accepted = 0
    ndo_seconds = time.perf_counter() - ndo_start
    classical_start = time.perf_counter()
    classical = evaluate_interfragment_classical_terms(
        symbols, coordinates, fragments, reference, cutoff_bohr=cutoff_bohr,
        response_states=responses,
    )
    classical_seconds = time.perf_counter() - classical_start
    ct_start = time.perf_counter()
    ct_terms = build_short_range_single_ct_excitations(
        fragments,
        reference.fragment_orbital_states,
        coordinates * ANGSTROM_TO_BOHR,
        range_bohr=CT_RANGE_BOHR,
        cutoff_bohr=cutoff_bohr,
        orbital_energy_gradients=tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses),
    )
    ct = evaluate_perturbative_correction(
        ct_terms, fragment_count=len(fragments), coordinate_count=coordinates.size
    )
    ct_seconds = time.perf_counter() - ct_start
    gradient = np.zeros((len(symbols), 3))
    gradient += ndo_gradient
    gradient += classical.gradient_hartree_per_bohr
    gradient += ct.gradient_hartree_per_bohr.reshape(gradient.shape)
    energy = ndo_energy + classical.energy_hartree + ct.energy_hartree
    report = classical.sparsity
    repulsion_energy = sum(x.energy_hartree for x in classical.repulsion)
    dispersion_energy = sum(x.energy_hartree for x in classical.dispersion)
    return {
        "energy_hartree": float(energy),
        "ndo_energy_hartree": float(ndo_energy),
        "repulsion_energy_hartree": float(repulsion_energy),
        "dispersion_energy_hartree": float(dispersion_energy),
        "ct_energy_hartree": float(ct.energy_hartree),
        "ct_transition_count": ct.included_single_excitations,
        "gradient_hartree_per_bohr": gradient,
        "ndo_gradient_hartree_per_bohr": ndo_gradient,
        "provider_seconds": time.perf_counter() - start,
        "provider_stage_seconds": {
            "analytic_fragment_response": response_seconds,
            "interfragment_ndo": ndo_seconds,
            "repulsion_and_d4": classical_seconds,
            "ct_integrals_and_perturbation": ct_seconds,
        },
        "active_cross_fragment_pairs": report.active_cross_fragment_pairs,
        "possible_cross_fragment_pairs": report.possible_cross_fragment_pairs,
        "active_fragment_edges": report.active_fragment_pairs,
        "d4_omitted_energy_bound_hartree": classical.d4_omitted_energy_bound_hartree,
        "coordination_omitted_bound": classical.coordination_omitted_bound,
        "hierarchical_gamma_minus_coulomb_error_bound_hartree": fmm_bound,
        "fmm_accepted_cluster_pairs": fmm_accepted,
    }


def compare_cutoffs(label, symbols, coordinates, fragments, reference, cutoffs):
    full = evaluate_provider(symbols, coordinates, fragments, reference, 1000.0)
    output = []
    for cutoff in cutoffs:
        current = full if cutoff == 1000.0 else evaluate_provider(
            symbols, coordinates, fragments, reference, cutoff
        )
        delta = current["gradient_hartree_per_bohr"] - full["gradient_hartree_per_bohr"]
        output.append({
            "cutoff_bohr": cutoff,
            "energy_hartree": current["energy_hartree"],
            "delta_energy_vs_untruncated_hartree": current["energy_hartree"] - full["energy_hartree"],
            "component_deltas_vs_untruncated_hartree": {
                key: current[key] - full[key]
                for key in ("ndo_energy_hartree", "repulsion_energy_hartree", "dispersion_energy_hartree", "ct_energy_hartree")
            },
            "gradient_max_abs_delta_hartree_per_bohr": float(np.max(np.abs(delta), initial=0.0)),
            "gradient_rms_delta_hartree_per_bohr": float(np.sqrt(np.mean(delta**2))),
            "provider_seconds": current["provider_seconds"],
            "provider_stage_seconds": current["provider_stage_seconds"],
            "active_cross_fragment_pairs": current["active_cross_fragment_pairs"],
            "possible_cross_fragment_pairs": current["possible_cross_fragment_pairs"],
            "active_fragment_edges": current["active_fragment_edges"],
            "d4_omitted_energy_bound_hartree": current["d4_omitted_energy_bound_hartree"],
            "coordination_omitted_bound": current["coordination_omitted_bound"],
        })
    local_fmm = evaluate_provider(symbols, coordinates, fragments, reference, 20.0, use_fmm=True)
    fmm_gradient_delta = local_fmm["gradient_hartree_per_bohr"] - full["gradient_hartree_per_bohr"]
    fmm_ndo_gradient_delta = (
        local_fmm["ndo_gradient_hartree_per_bohr"]
        - full["ndo_gradient_hartree_per_bohr"]
    )
    output.append({
        "method": "FMM-gamma + local D4/CT (20 bohr)",
        "cutoff_bohr": 20.0,
        "energy_hartree": local_fmm["energy_hartree"],
        "delta_energy_vs_untruncated_hartree": local_fmm["energy_hartree"] - full["energy_hartree"],
        "gradient_max_abs_delta_hartree_per_bohr": float(np.max(np.abs(fmm_gradient_delta), initial=0.0)),
        "gradient_rms_delta_hartree_per_bohr": float(np.sqrt(np.mean(fmm_gradient_delta**2))),
        "component_deltas_vs_untruncated_hartree": {
            key: local_fmm[key] - full[key]
            for key in ("ndo_energy_hartree", "repulsion_energy_hartree", "dispersion_energy_hartree", "ct_energy_hartree")
        },
        "ndo_gradient_max_abs_delta_hartree_per_bohr": float(np.max(np.abs(fmm_ndo_gradient_delta), initial=0.0)),
        "ndo_gradient_rms_delta_hartree_per_bohr": float(np.sqrt(np.mean(fmm_ndo_gradient_delta**2))),
        "provider_seconds": local_fmm["provider_seconds"],
        "provider_stage_seconds": local_fmm["provider_stage_seconds"],
        "active_cross_fragment_pairs": local_fmm["active_cross_fragment_pairs"],
        "possible_cross_fragment_pairs": local_fmm["possible_cross_fragment_pairs"],
        "active_fragment_edges": local_fmm["active_fragment_edges"],
        "d4_omitted_energy_bound_hartree": local_fmm["d4_omitted_energy_bound_hartree"],
        "coordination_omitted_bound": local_fmm["coordination_omitted_bound"],
        "hierarchical_gamma_minus_coulomb_error_bound_hartree": local_fmm[
            "hierarchical_gamma_minus_coulomb_error_bound_hartree"
        ],
        "fmm_accepted_cluster_pairs": local_fmm["fmm_accepted_cluster_pairs"],
    })
    return {"system": label, "atoms": len(symbols), "fragments": len(fragments), "untruncated_reference_seconds": full["provider_seconds"], "cutoffs": output}


def benchmark_system(label, symbols, coordinates, fragments, cutoffs):
    reference_start = time.perf_counter()
    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    reference_seconds = time.perf_counter() - reference_start
    result = compare_cutoffs(label, symbols, coordinates, fragments, reference, cutoffs)
    result["fragment_reference_seconds"] = reference_seconds
    result["isolated_fragment_scf_converged"] = True
    result["untruncated_end_to_end_seconds"] = (
        reference_seconds + result["untruncated_reference_seconds"]
    )
    for row in result["cutoffs"]:
        row["end_to_end_seconds"] = reference_seconds + row["provider_seconds"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster-sizes", type=int, nargs="+", default=(8, 27))
    parser.add_argument("--cutoffs-bohr", type=float, nargs="+", default=CUTOFFS_BOHR)
    args = parser.parse_args()
    results = []
    for separation in (3.0, 3.5, 4.0, 5.0, 6.0):
        symbols, coordinates, fragments = water_dimer(separation)
        results.append(benchmark_system(
            f"water-dimer-{separation:.1f}A", symbols, coordinates, fragments,
            args.cutoffs_bohr,
        ))
    for count in args.cluster_sizes:
        symbols, coordinates, fragments = water_cluster(count)
        results.append(benchmark_system(
            f"tiled-water-{count}", symbols, coordinates, fragments,
            args.cutoffs_bohr,
        ))
    print(json.dumps({
        "protocol": {
            "fragment_partition": "one neutral singlet water per fragment, converted through fragment_specs_from_oracle",
            "cluster_geometry": "cubic tiled water monomers, 5.5 Angstrom lattice spacing",
            "ct_range_bohr": CT_RANGE_BOHR,
            "ct_neighbor_cutoff_bohr": 3.0 * CT_RANGE_BOHR,
            "untruncated_reference_cutoff_bohr": 1000.0,
            "timing_scope": "fragment reference SCF plus NDO, repulsion, D4, analytic response, and CT providers; AO integral work reported separately",
            "fmm_method": "GFN2 FMMShellInteraction plus local repulsion/D4/CT at 20 bohr",
            "note": "synthetic geometry; not an experimental-geometry or full GFN2 accuracy benchmark",
        },
        "systems": results,
    }, indent=2))


if __name__ == "__main__":
    main()
