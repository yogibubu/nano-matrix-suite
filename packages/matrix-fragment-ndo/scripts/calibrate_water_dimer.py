"""Reproduce a first GFN2-standard calibration diagnostic for the water dimer."""

from __future__ import annotations

import json

import numpy as np
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2 import GFN2Calculator
from matrix_fragment_ndo import (
    FragmentSpec,
    InteractionCalibrationPoint,
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_perturbative_correction,
    evaluate_frozen_interfragment_ndo,
    evaluate_interfragment_classical_terms,
    evaluate_isolated_fragment_reference,
    fit_interaction_scale,
)


def main() -> None:
    ct_range_bohr = 4.0  # provisional diagnostic value; not a fitted parameter
    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("water-A", (0, 1, 2)), FragmentSpec("water-B", (3, 4, 5)))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    points = []
    for separation in (3.0, 3.5, 4.0, 5.0):
        coordinates = np.vstack((monomer, monomer + np.asarray((separation, 0.5, 0.0))))
        full = GFN2Calculator(atoms).evaluate(coordinates, retain_orbitals=False)
        if not full.converged:
            raise RuntimeError(f"full GFN2 did not converge at separation {separation}")
        reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
        (ndo,) = evaluate_frozen_interfragment_ndo(
            atoms, coordinates, fragments, reference, cutoff_bohr=20.0
        )
        classical = evaluate_interfragment_classical_terms(
            atoms, coordinates, fragments, reference, cutoff_bohr=20.0
        )
        states = reference.fragment_orbital_states
        fragment_responses = analytic_fragment_responses(reference, fragments, len(atoms))
        frozen_energy_gradients = tuple(
            response.orbital_energy_gradient_hartree_per_bohr
            for response in fragment_responses
        )
        excitations = build_short_range_single_ct_excitations(
            fragments, states, coordinates * ANGSTROM_TO_BOHR,
            range_bohr=ct_range_bohr,
            cutoff_bohr=20.0,
            ct_cutoff_bohr=20.0,
            orbital_energy_gradients=frozen_energy_gradients,
        )
        ct = evaluate_perturbative_correction(
            excitations, fragment_count=len(fragments), coordinate_count=coordinates.size
        )
        target = full.energy_hartree - reference.energy_hartree
        points.append(
            InteractionCalibrationPoint(
                identifier=f"water-dimer-R{separation:.1f}A",
                reference_interaction_hartree=target,
                provider_interaction_hartree=(
                    ndo.energy_hartree + classical.energy_hartree + ct.energy_hartree
                ),
                split="validation" if separation in (3.5, 5.0) else "train",
            )
        )
    fit = fit_interaction_scale(points)
    print(json.dumps({
        "reference": "GFN2 full molecule minus two isolated GFN2 monomers",
        "provider": "unscaled frozen-shell GFN2-gamma NDO + GFN2 repulsion + D4 + overlap-driven CT",
        "provisional_ct_range_bohr": ct_range_bohr,
        "fit_scale": fit.scale,
        "training_rmse_hartree": fit.training_rmse_hartree,
        "validation_rmse_hartree": fit.validation_rmse_hartree,
        "points": [
            {"id": identifier, "fitted_hartree": fitted, "residual_hartree": residual}
            for identifier, fitted, residual in fit.predictions_hartree
        ],
        "limitations": [
            "the CT range is provisional and not calibrated",
            "energy fit only; no independent full-gradient benchmark in this diagnostic",
            "four-point diagnostic, not a validated parameter set",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
