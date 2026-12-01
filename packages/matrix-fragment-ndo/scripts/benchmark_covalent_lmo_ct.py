#!/usr/bin/env python3
"""End-to-end LMO-channel CT screening test on a covalent hydrogen chain.

The reference is the same untruncated perturbative CT model at a very large
channel cutoff. This tests only the effect of centroid screening; it does not
claim agreement with full-molecule GFN2-xTB.
"""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from matrix_fragment_ndo import (
    FragmentSpec,
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_frozen_interfragment_ndo,
    evaluate_interfragment_classical_terms,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
)


BOHR_PER_ANGSTROM = 1.8897261246257702
DEFAULT_CUTOFFS_BOHR = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 1.0e3)


def chain_geometry(units: int, bond_angstrom: float):
    symbols = ("H",) * (2 * units)
    coordinates = np.zeros((2 * units, 3), dtype=float)
    coordinates[:, 0] = bond_angstrom * np.arange(2 * units)
    # Each intact H2 is a neutral singlet fragment. The interfragment H-H
    # distances equal the intrafragment bond length, so CT crosses real bonds.
    fragments = tuple(
        FragmentSpec(f"H2-{index:03d}", (2 * index, 2 * index + 1))
        for index in range(units)
    )
    return symbols, coordinates, fragments


def evaluate_cutoff(symbols, coordinates, fragments, reference, responses, cutoff):
    excitations = build_short_range_single_ct_excitations(
        fragments,
        reference.fragment_orbital_states,
        coordinates * BOHR_PER_ANGSTROM,
        range_bohr=3.0,
        cutoff_bohr=1.0e3,
        ct_cutoff_bohr=cutoff,
        fragment_reference=reference,
        orbital_energy_gradients=tuple(
            item.orbital_energy_gradient_hartree_per_bohr for item in responses
        ),
        orbital_coefficient_gradients=tuple(
            item.orbital_coefficient_gradient_per_bohr for item in responses
        ),
    )
    correction = evaluate_perturbative_correction(
        excitations,
        fragment_count=len(fragments),
        coordinate_count=coordinates.size,
    )
    return excitations, correction


def background_energy_gradient(symbols, coordinates, fragments, reference, responses):
    frozen = evaluate_frozen_interfragment_ndo(
        symbols, coordinates, fragments, reference,
        cutoff_bohr=1.0e3, response_states=responses,
    )
    classical = evaluate_interfragment_classical_terms(
        symbols, coordinates, fragments, reference,
        cutoff_bohr=1.0e3, response_states=responses,
    )
    energy = reference.energy_hartree + sum(term.energy_hartree for term in frozen)
    gradient = reference.gradient_hartree_per_bohr.copy()
    for term in frozen:
        gradient += term.gradient_hartree_per_bohr
    energy += classical.energy_hartree
    gradient += classical.gradient_hartree_per_bohr
    return float(energy), gradient


def timed_full_route(symbols, coordinates, fragments, cutoff):
    start = perf_counter()
    reference = evaluate_isolated_fragment_reference(
        symbols, coordinates, fragments,
        localize_orbitals=cutoff < 1.0e3,
    )
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    background_energy, background_gradient = background_energy_gradient(
        symbols, coordinates, fragments, reference, responses
    )
    excitations, correction = evaluate_cutoff(
        symbols, coordinates, fragments, reference, responses, cutoff
    )
    elapsed = perf_counter() - start
    total_energy = background_energy + correction.energy_hartree
    total_gradient = background_gradient + correction.gradient_hartree_per_bohr.reshape(
        background_gradient.shape
    )
    return elapsed, excitations, total_energy, total_gradient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", type=int, default=8)
    parser.add_argument("--bond-angstrom", type=float, default=0.74)
    parser.add_argument("--cutoffs-bohr", type=float, nargs="+", default=DEFAULT_CUTOFFS_BOHR)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--fd-step-angstrom", type=float, default=1.0e-5)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.units < 2 or args.bond_angstrom <= 0.0 or args.repeats < 3:
        parser.error("units >= 2, positive bond length, and at least 3 repeats are required")

    symbols, coordinates, fragments = chain_geometry(args.units, args.bond_angstrom)
    preparation_start = perf_counter()
    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    background_energy, background_gradient = background_energy_gradient(
        symbols, coordinates, fragments, reference, responses
    )
    preparation_seconds = perf_counter() - preparation_start
    if reference.localized_orbital_centers_bohr is None or reference.localized_orbital_transforms is None:
        raise RuntimeError("fragment reference did not retain Pipek-Mezey center data")

    samples = {}
    timing_values = {}
    end_to_end_timing_values = {}
    for cutoff in sorted(set(args.cutoffs_bohr)):
        # Warm-up, then time the same CT construction and perturbation sum.
        excitations, correction = evaluate_cutoff(
            symbols, coordinates, fragments, reference, responses, cutoff
        )
        elapsed = []
        for _ in range(args.repeats):
            start = perf_counter()
            excitations, correction = evaluate_cutoff(
                symbols, coordinates, fragments, reference, responses, cutoff
            )
            elapsed.append(perf_counter() - start)
        timing_values[cutoff] = median(elapsed)
        samples[cutoff] = (excitations, correction)
        full_elapsed = [timed_full_route(symbols, coordinates, fragments, cutoff)[0]
                        for _ in range(args.repeats)]
        end_to_end_timing_values[cutoff] = median(full_elapsed)

    reference_cutoff = max(samples)
    full_excitations, full = samples[reference_cutoff]
    full_count = len(full_excitations)
    rows = []
    for cutoff in sorted(samples):
        excitations, value = samples[cutoff]
        delta = value.gradient_hartree_per_bohr - full.gradient_hartree_per_bohr
        rows.append({
            "cutoff_bohr": cutoff,
            "retained_ct_transitions": len(excitations),
            "all_ct_transitions": full_count,
            "transition_sparsity": 1.0 - len(excitations) / full_count,
            "ct_energy_hartree": value.energy_hartree,
            "total_model_energy_hartree": background_energy + value.energy_hartree,
            "delta_energy_vs_untruncated_hartree": value.energy_hartree - full.energy_hartree,
            "maximum_gradient_difference_hartree_per_bohr": float(np.max(np.abs(delta))),
            "rms_gradient_difference_hartree_per_bohr": float(np.sqrt(np.mean(delta**2))),
            "median_ct_seconds": timing_values[cutoff],
            "median_end_to_end_seconds": end_to_end_timing_values[cutoff],
            "speedup_vs_untruncated_ct": (
                None if not excitations
                else timing_values[reference_cutoff] / timing_values[cutoff]
            ),
            "end_to_end_speedup_vs_untruncated": (
                None if not excitations
                else end_to_end_timing_values[reference_cutoff]
                / end_to_end_timing_values[cutoff]
            ),
        })

    # Certify every Cartesian component for an active cutoff and the no-screen
    # baseline. This also checks that each discrete channel set is locally fixed.
    local_cutoff = min(
        (cutoff for cutoff in samples if cutoff < reference_cutoff),
        key=lambda cutoff: abs(cutoff - 4.0),
    )
    dof_count = coordinates.size
    step = args.fd_step_angstrom
    fd_errors = {cutoff: [] for cutoff in (local_cutoff, reference_cutoff)}
    background_fd_errors = []
    all_channel_counts_stable = {cutoff: True for cutoff in fd_errors}
    for dof in range(dof_count):
        atom, component = divmod(dof, 3)
        plus = coordinates.copy()
        minus = coordinates.copy()
        plus[atom, component] += step
        minus[atom, component] -= step
        plus_reference = evaluate_isolated_fragment_reference(symbols, plus, fragments)
        plus_responses = analytic_fragment_responses(plus_reference, fragments, len(symbols))
        plus_background, plus_background_gradient = background_energy_gradient(
            symbols, plus, fragments, plus_reference, plus_responses
        )
        minus_reference = evaluate_isolated_fragment_reference(symbols, minus, fragments)
        minus_responses = analytic_fragment_responses(minus_reference, fragments, len(symbols))
        minus_background, minus_background_gradient = background_energy_gradient(
            symbols, minus, fragments, minus_reference, minus_responses
        )
        background_fd = (
            (plus_background - minus_background) / (2.0 * step)
            / BOHR_PER_ANGSTROM
        )
        background_analytic = 0.5 * (
            plus_background_gradient.reshape(-1)[dof]
            + minus_background_gradient.reshape(-1)[dof]
        )
        background_fd_errors.append(abs(background_fd - background_analytic))
        for cutoff in fd_errors:
            plus_excitations, plus_value = evaluate_cutoff(
                symbols, plus, fragments, plus_reference, plus_responses, cutoff
            )
            minus_excitations, minus_value = evaluate_cutoff(
                symbols, minus, fragments, minus_reference, minus_responses, cutoff
            )
            center_count = len(samples[cutoff][0])
            stable = len(plus_excitations) == center_count and len(minus_excitations) == center_count
            all_channel_counts_stable[cutoff] &= stable
            finite_difference = (
                plus_background + plus_value.energy_hartree
                - minus_background - minus_value.energy_hartree
            ) / (2.0 * step) / BOHR_PER_ANGSTROM
            analytic = (
                background_gradient.reshape(-1)[dof]
                + samples[cutoff][1].gradient_hartree_per_bohr[dof]
            )
            fd_errors[cutoff].append(abs(analytic - finite_difference))

    fd_records = {}
    for cutoff, errors in fd_errors.items():
        values = np.asarray(errors)
        fd_records[str(cutoff)] = {
            "cartesian_components_checked": dof_count,
            "step_angstrom": step,
            "maximum_absolute_error_hartree_per_bohr": float(np.max(values)),
            "rms_absolute_error_hartree_per_bohr": float(np.sqrt(np.mean(values**2))),
            "background_maximum_fd_error_hartree_per_bohr": float(
                np.max(background_fd_errors)
            ),
            "channel_count_stable_for_every_displacement": all_channel_counts_stable[cutoff],
        }
        if not all_channel_counts_stable[cutoff]:
            raise RuntimeError(f"CT channel membership changed within an FD step at cutoff {cutoff}")

    result = {
        "method": "Pipek-Mezey localized centroid screening of fragment CT",
        "comparison_reference": "same assembled fragment-NDO model with no CT channel screening",
        "not_compared_to": "full-molecule GFN2-xTB; this isolates CT truncation error only",
        "geometry": {
            "system": "linear covalent hydrogen chain partitioned into intact H2 units",
            "units": args.units,
            "atoms": len(symbols),
            "fragments": len(fragments),
            "bond_length_angstrom": args.bond_angstrom,
            "interfragment_bond_is_covalent": True,
        },
        "setup_seconds": preparation_seconds,
        "repeats": args.repeats,
        "localized_center_arrays_present": reference.localized_orbital_centers_bohr is not None,
        "localized_transform_orthogonality_max_error": max(
            float(np.max(np.abs(t.T @ t - np.eye(t.shape[0]))))
            for t in reference.localized_orbital_transforms
        ),
        "finite_difference": fd_records,
        "cutoff_sweep": rows,
    }
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
