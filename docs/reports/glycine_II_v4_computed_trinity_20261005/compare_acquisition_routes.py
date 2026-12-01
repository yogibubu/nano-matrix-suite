"""Compare full parent F3/Hessian and isotope-specific semidiagonal E/G."""

from __future__ import annotations

import json
from math import ceil
from pathlib import Path

import numpy as np

from matrix_rovib import isotopic_masses_amu
from matrix_trinity.computed_cubic_job import read_computed_cubic_job
from matrix_trinity.curvilinear_rovib import (
    CurvilinearIsotopologueDefinition,
    curvilinear_isotopologue_state_from_internal_field,
)
from matrix_trinity.isotopic_internal_qff import normal_cubic_from_internal_field


OUT = Path(__file__).resolve().parent


def main() -> None:
    gradient_summary = json.loads((OUT / "summary.json").read_text())
    hessian_summary = json.loads((OUT / "full-cubic-summary.json").read_text())
    gradient_derivatives = json.loads((OUT / "isotope-mode-derivatives-v4.json").read_text())
    gradient_rows = json.loads((OUT / "isotope-corrections-v4.json").read_text())[
        "isotopologue_corrections"
    ]
    hessian_rows = json.loads((OUT / "full-cubic-isotope-corrections-v4.json").read_text())[
        "isotopologue_corrections"
    ]
    job, _ = read_computed_cubic_job(OUT / "computed-f2-f3-v4.json")
    gradient_by_label = {row["label"]: row for row in gradient_rows}
    hessian_by_label = {row["label"]: row for row in hessian_rows}
    comparisons = []
    for row in gradient_derivatives["isotopologues"]:
        label = row["label"]
        substitutions = {int(key): int(value) for key, value in row["substitutions"].items()}
        state = curvilinear_isotopologue_state_from_internal_field(
            job.field,
            job.b_matrix,
            isotopic_masses_amu(job.symbols, substitutions),
            CurvilinearIsotopologueDefinition(label, substitutions),
        )
        cartesian_per_q = state.modes_mw.reshape((len(state.frequencies_cm1), -1)).T
        cartesian_per_q /= np.sqrt(np.repeat(state.masses_amu, 3))[:, None]
        _, full = normal_cubic_from_internal_field(
            job.field, job.b_matrix, job.b_prime, cartesian_per_q
        )
        transformed = np.einsum("jkk->jk", full)
        sampled = np.asarray(row["cubic_fjkk_hartree_per_sqrt_amu_bohr_cubed"])
        delta = (
            np.asarray(gradient_by_label[label]["delta_MHz"])
            - np.asarray(hessian_by_label[label]["delta_MHz"])
        )
        component_differences = {}
        for component in ("metric", "coriolis", "potential"):
            component_differences[component] = (
                0.5 * (
                    np.asarray(gradient_by_label[label]["alpha_components_MHz"][component])
                    - np.asarray(hessian_by_label[label]["alpha_components_MHz"][component])
                ).sum(axis=0)
            ).tolist()
        mode_potential = 0.5 * (
            np.asarray(gradient_by_label[label]["alpha_components_MHz"]["potential"])
            - np.asarray(hessian_by_label[label]["alpha_components_MHz"]["potential"])
        )
        largest_A = np.argsort(np.abs(mode_potential[:, 0]))[::-1][:5]
        comparisons.append({
            "label": label,
            "relative_fjkk_difference": float(
                np.linalg.norm(sampled - transformed) / np.linalg.norm(transformed)
            ),
            "max_abs_fjkk_difference": float(np.max(np.abs(sampled - transformed))),
            "gradient_minus_hessian_delta_MHz": delta.tolist(),
            "max_abs_delta_difference_MHz": float(np.max(np.abs(delta))),
            "component_delta_difference_MHz": component_differences,
            "largest_mode_contributions_to_A_MHz": [
                {
                    "mode_one_based": int(index + 1),
                    "frequency_cm1": float(state.frequencies_cm1[index]),
                    "contribution_MHz": float(mode_potential[index, 0]),
                }
                for index in largest_A
            ],
        })
    n_isotopologues = len(comparisons)
    gradient_seconds = float(gradient_summary["acquisition"]["isotope_sampling_wall_seconds"])
    hessian_seconds = float(hessian_summary["acquisition"]["parent_sampling_wall_seconds"])
    crossover = ceil(hessian_seconds / (gradient_seconds / n_isotopologues))
    result = {
        "schema": "matrix.glycine_II.v4_cubic_acquisition_comparison.v1",
        "molecule": "glycine II",
        "isotopologue_count": n_isotopologues,
        "same_reference_hessian_and_v4_field": True,
        "gradient_route": {
            "coverage": "isotope-specific F_jkk and F_iiii diagonal",
            "evaluations_per_isotopologue": 96,
            "total_displaced_energy_gradient_evaluations": 96 * n_isotopologues,
            "sampling_wall_seconds": gradient_seconds,
            "seconds_per_isotopologue": gradient_seconds / n_isotopologues,
            "morpheus_rotational_rms_MHz": gradient_summary["morpheus"]["rotational_rms_MHz"],
        },
        "hessian_route": {
            "coverage": "complete parent F3; isotope transformation without new electronic evaluations",
            "parent_hessian_evaluations": hessian_summary["acquisition"]["hessian_evaluations"],
            "sampling_wall_seconds": hessian_seconds,
            "morpheus_rotational_rms_MHz": hessian_summary["morpheus"]["rotational_rms_MHz"],
        },
        "measured_cost_ratio_hessian_over_gradient": hessian_seconds / gradient_seconds,
        "estimated_break_even_isotopologue_count": crossover,
        "break_even_scope": "same molecule, two-step stencils, serial resident calculator, acquisition only",
        "maximum_relative_fjkk_difference": max(row["relative_fjkk_difference"] for row in comparisons),
        "maximum_delta_difference_MHz": max(row["max_abs_delta_difference_MHz"] for row in comparisons),
        "isotopologues": comparisons,
    }
    (OUT / "acquisition-route-comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "isotopologues"}, indent=2))


if __name__ == "__main__":
    main()
