#!/usr/bin/env python3
"""Train/holdout diagnostic for the fragment-NDO single-CT range and scale."""

from __future__ import annotations

import json

import numpy as np
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_fragment_ndo import (
    FragmentSpec,
    analytic_fragment_responses,
    build_short_range_single_ct_excitations,
    evaluate_frozen_interfragment_ndo,
    evaluate_interfragment_classical_terms,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
)


SEPARATIONS_ANGSTROM = (2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
TRAIN_SEPARATIONS = frozenset((3.0, 3.5, 4.0, 4.5))
RANGE_GRID_BOHR = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
UNTRUNCATED_CUTOFF_BOHR = 1000.0


def dimer_geometry(separation):
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((separation, 0.5, 0.0))))
    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    return atoms, coordinates, fragments


def main() -> None:
    records = []
    for separation in SEPARATIONS_ANGSTROM:
        atoms, coordinates, fragments = dimer_geometry(separation)
        full = GFN2Calculator(atoms).evaluate(coordinates, retain_orbitals=False)
        if not full.converged:
            raise RuntimeError(f"full GFN2 did not converge at {separation:.1f} A")
        reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
        responses = analytic_fragment_responses(reference, fragments, len(atoms))
        ndo, = evaluate_frozen_interfragment_ndo(
            atoms, coordinates, fragments, reference,
            cutoff_bohr=UNTRUNCATED_CUTOFF_BOHR,
            response_states=responses,
        )
        classical = evaluate_interfragment_classical_terms(
            atoms, coordinates, fragments, reference,
            cutoff_bohr=UNTRUNCATED_CUTOFF_BOHR,
            response_states=responses,
        )
        energy_target = full.energy_hartree - reference.energy_hartree
        baseline_energy = ndo.energy_hartree + classical.energy_hartree
        target_gradient = full.gradient_hartree_per_bohr - reference.gradient_hartree_per_bohr
        baseline_gradient = ndo.gradient_hartree_per_bohr + classical.gradient_hartree_per_bohr
        ct_samples = {}
        for ct_range in RANGE_GRID_BOHR:
            excitations = build_short_range_single_ct_excitations(
                fragments, reference.fragment_orbital_states,
                coordinates * ANGSTROM_TO_BOHR,
                range_bohr=ct_range,
                cutoff_bohr=UNTRUNCATED_CUTOFF_BOHR,
                ct_cutoff_bohr=UNTRUNCATED_CUTOFF_BOHR,
                orbital_energy_gradients=tuple(
                    response.orbital_energy_gradient_hartree_per_bohr
                    for response in responses
                ),
            )
            correction = evaluate_perturbative_correction(
                excitations, fragment_count=len(fragments),
                coordinate_count=coordinates.size,
            )
            ct_samples[ct_range] = {
                "energy": correction.energy_hartree,
                "gradient": correction.gradient_hartree_per_bohr.reshape(target_gradient.shape),
                "excitations": len(excitations),
            }
        records.append({
            "separation_angstrom": separation,
            "split": "train" if separation in TRAIN_SEPARATIONS else "validation",
            "target_energy": energy_target,
            "baseline_energy": baseline_energy,
            "target_gradient": target_gradient,
            "baseline_gradient": baseline_gradient,
            "ct": ct_samples,
        })

    range_fits = []
    for ct_range in RANGE_GRID_BOHR:
        train = [row for row in records if row["split"] == "train"]
        validation = [row for row in records if row["split"] == "validation"]
        x = np.asarray([row["ct"][ct_range]["energy"] for row in train])
        y = np.asarray([row["target_energy"] - row["baseline_energy"] for row in train])
        scale = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 1.0e-30 else 0.0
        train_rmse = float(np.sqrt(np.mean((scale * x - y) ** 2)))
        validation_residuals = [
            scale * row["ct"][ct_range]["energy"]
            - (row["target_energy"] - row["baseline_energy"])
            for row in validation
        ]
        range_fits.append({
            "range_bohr": ct_range,
            "ct_scale_fit_on_training_only": scale,
            "training_residual_rmse_hartree": train_rmse,
            "validation_residual_rmse_hartree": float(np.sqrt(np.mean(np.asarray(validation_residuals) ** 2))),
        })
    selected = min(range_fits, key=lambda row: row["training_residual_rmse_hartree"])
    selected_range = selected["range_bohr"]
    selected_scale = selected["ct_scale_fit_on_training_only"]
    detail_rows = []
    validation_gradient_vectors = []
    for row in records:
        sample = row["ct"][selected_range]
        residual_energy = (
            row["baseline_energy"] + selected_scale * sample["energy"] - row["target_energy"]
        )
        residual_gradient = (
            row["baseline_gradient"] + selected_scale * sample["gradient"] - row["target_gradient"]
        )
        if row["split"] == "validation":
            validation_gradient_vectors.append(residual_gradient.ravel())
        detail_rows.append({
            "separation_angstrom": row["separation_angstrom"],
            "split": row["split"],
            "target_interaction_hartree": float(row["target_energy"]),
            "unscaled_baseline_hartree": float(row["baseline_energy"]),
            "ct_energy_at_selected_range_hartree": float(sample["energy"]),
            "residual_energy_hartree": float(residual_energy),
            "gradient_rms_residual_hartree_per_bohr": float(np.sqrt(np.mean(residual_gradient**2))),
            "gradient_max_abs_residual_hartree_per_bohr": float(np.max(np.abs(residual_gradient), initial=0.0)),
            "included_ct_excitations": sample["excitations"],
        })
    validation_gradients = np.concatenate(validation_gradient_vectors)
    print(json.dumps({
        "reference": "standard GFN2 full dimer interaction minus two isolated GFN2 monomers",
        "cutoff_bohr": UNTRUNCATED_CUTOFF_BOHR,
        "training_separations_angstrom": sorted(TRAIN_SEPARATIONS),
        "validation_separations_angstrom": [x for x in SEPARATIONS_ANGSTROM if x not in TRAIN_SEPARATIONS],
        "range_grid_bohr": RANGE_GRID_BOHR,
        "selected_by_training_energy_rmse_only": selected,
        "validation_gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(validation_gradients**2))),
        "validation_gradient_max_abs_hartree_per_bohr": float(np.max(np.abs(validation_gradients), initial=0.0)),
        "range_scan": range_fits,
        "points": detail_rows,
        "status": "diagnostic only; fitted scale/range are not adopted parameters",
    }, indent=2))


if __name__ == "__main__":
    main()
