#!/usr/bin/env python3
"""Compare a refinable HOMO/LUMO CT truncation with the full mono-excitation sum."""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace

import numpy as np

from benchmark_simplified_ct_integrals import tiled_waters
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_fragment_ndo import (
    FragmentSpec,
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
)


_TRANSITION = re.compile(r":m(\d+)->.*:m(\d+)$")


def _active_indices(state, occupied_window: int, virtual_window: int) -> tuple[set[int], set[int]]:
    occupation = np.asarray(state.alpha_occupations) + np.asarray(state.beta_occupations)
    energy = np.asarray(state.orbital_energies_hartree)
    occupied = np.flatnonzero(occupation > 1.0e-8)
    virtual = np.flatnonzero(occupation < 2.0 - 1.0e-8)
    occupied = occupied[np.argsort(energy[occupied])[-occupied_window:]]
    virtual = virtual[np.argsort(energy[virtual])[:virtual_window]]
    return set(map(int, occupied)), set(map(int, virtual))


def _evaluate(label, symbols, coordinates, fragments):
    reference = evaluate_isolated_fragment_reference(symbols, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(symbols))
    start = time.perf_counter()
    excitations = build_short_range_single_ct_excitations(
        fragments,
        reference.fragment_orbital_states,
        coordinates * ANGSTROM_TO_BOHR,
        range_bohr=4.0,
        cutoff_bohr=20.0,
        ct_cutoff_bohr=20.0,
        orbital_energy_gradients=tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses),
    )
    build_seconds = time.perf_counter() - start
    exact = evaluate_perturbative_correction(
        excitations, fragment_count=len(fragments), coordinate_count=coordinates.size
    )
    transition_indices = []
    for excitation in excitations:
        match = _TRANSITION.search(excitation.identifier)
        if match is None:
            raise RuntimeError(f"cannot read orbital indices from {excitation.identifier}")
        transition_indices.append(tuple(map(int, match.groups())))
    results = []
    # One donor-HOMO/acceptor-LUMO denominator per directed fragment pair.
    # Couplings and their analytic gradients remain full and unchanged.
    homo_lumo = tuple(_active_indices(state, 1, 1) for state in reference.fragment_orbital_states)
    common_gap_excitations = []
    for excitation, _ in zip(
        excitations, transition_indices, strict=True
    ):
        donor, acceptor = excitation.donor_fragments[0], excitation.acceptor_fragments[0]
        homo_donor = max(homo_lumo[donor][0])
        lumo_acceptor = min(homo_lumo[acceptor][1])
        energies_donor = reference.fragment_orbital_states[donor].orbital_energies_hartree
        energies_acceptor = reference.fragment_orbital_states[acceptor].orbital_energies_hartree
        derivatives_donor = responses[donor].orbital_energy_gradient_hartree_per_bohr
        derivatives_acceptor = responses[acceptor].orbital_energy_gradient_hartree_per_bohr
        common_gap = float(energies_acceptor[lumo_acceptor] - energies_donor[homo_donor])
        common_gap_gradient = (
            derivatives_acceptor[lumo_acceptor] - derivatives_donor[homo_donor]
        )
        common_gap_excitations.append(replace(
            excitation,
            gap_hartree=common_gap,
            gap_gradient=common_gap_gradient,
        ))
    common_gap_result = evaluate_perturbative_correction(
        common_gap_excitations,
        fragment_count=len(fragments),
        coordinate_count=coordinates.size,
    )
    common_gap_delta = common_gap_result.gradient_hartree_per_bohr - exact.gradient_hartree_per_bohr
    for occupied_window in (1, 2, 3, 4):
        for virtual_window in (1, 2):
            active = tuple(
                _active_indices(state, occupied_window, virtual_window)
                for state in reference.fragment_orbital_states
            )
            selected = []
            for excitation, (donor_orbital, acceptor_orbital) in zip(
                excitations, transition_indices, strict=True
            ):
                donor, acceptor = excitation.donor_fragments[0], excitation.acceptor_fragments[0]
                if donor_orbital in active[donor][0] and acceptor_orbital in active[acceptor][1]:
                    selected.append(excitation)
            approx = evaluate_perturbative_correction(
                selected, fragment_count=len(fragments), coordinate_count=coordinates.size
            )
            delta = approx.gradient_hartree_per_bohr - exact.gradient_hartree_per_bohr
            results.append({
                "occupied_window": occupied_window,
                "virtual_window": virtual_window,
                "transition_count": len(selected),
                "ct_energy_hartree": approx.energy_hartree,
                "energy_delta_hartree": approx.energy_hartree - exact.energy_hartree,
                "gradient_max_abs_delta_hartree_per_bohr": float(np.max(np.abs(delta), initial=0.0)),
                "gradient_rms_delta_hartree_per_bohr": float(np.sqrt(np.mean(delta**2))),
            })
    return {
        "system": label,
        "atoms": len(symbols),
        "fragments": len(fragments),
        "full_transition_count": len(excitations),
        "full_ct_energy_hartree": exact.energy_hartree,
        "common_frontier_gap_ct_energy_hartree": common_gap_result.energy_hartree,
        "common_frontier_gap_energy_delta_hartree": common_gap_result.energy_hartree - exact.energy_hartree,
        "common_frontier_gap_gradient_max_abs_delta_hartree_per_bohr": float(
            np.max(np.abs(common_gap_delta), initial=0.0)
        ),
        "common_frontier_gap_gradient_rms_delta_hartree_per_bohr": float(
            np.sqrt(np.mean(common_gap_delta**2))
        ),
        "active_space_results": results,
        "full_build_seconds": build_seconds,
    }


def main() -> None:
    dimer_atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    dimer_coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    dimer_fragments = (FragmentSpec("water-A", (0, 1, 2)), FragmentSpec("water-B", (3, 4, 5)))
    systems = [_evaluate("close-water-dimer", dimer_atoms, dimer_coordinates, dimer_fragments)]
    symbols, coordinates, fragments = tiled_waters(27)
    systems.append(_evaluate("tiled-water-27", symbols, coordinates, fragments))
    print(json.dumps({
        "protocol": {
            "ct_range_bohr": 4.0,
            "pair_cutoff_bohr": 20.0,
            "active_space_model": "retain the highest occupied and lowest virtual fragment orbitals, increasing the window to recover the full occupied-virtual sum",
            "reference": "full occupied-to-virtual mono-excitation sum with identical AO integrals, damping, and derivatives",
            "frontier_selection": "highest occupied and lowest virtual eigenvalues of each fixed-charge fragment",
        },
        "systems": systems,
    }, indent=2))


if __name__ == "__main__":
    main()
