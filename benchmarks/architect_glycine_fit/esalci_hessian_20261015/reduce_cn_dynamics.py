"""Compress the final ZAFF3 dynamics continuation without using holdouts."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import pickle

import numpy as np
from scipy.linalg import lstsq

from fit import CM, OUT
from improve_dynamics import key
from matrix_architect.asymptotic_pic import AsymptoticPicCorrection
from matrix_architect.native_refinement import native_refinement_catalog


ENERGY_TOLERANCE = 0.5 / CM
GRADIENT_TOLERANCE = 5.0e-4


def main() -> None:
    primitives, _base, _field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    current = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    fitted = pickle.load(open(OUT / "local_fit_dynamics_cn.pkl", "rb"))
    data = np.load(OUT / "cn_dynamics_refinement_design.npz")
    energy = data["energy_design"]
    gradient = data["gradient_design"]
    target_energy = data["target_energy"]
    target_gradient = data["target_gradient"]
    training = data["training"]
    validation = data["validation"]
    coefficients = data["coefficients"]

    catalog = native_refinement_catalog(
        primitives,
        periodic_indices=(26, 30),
        maximum_active_primitives=2,
        maximum_fourier_order=6,
        periodic_coupling_shells=2,
        maximum_periodic_pair_fourier_order=4,
        periodic_window_start=0.045,
        periodic_window_end=0.250,
    )
    occupied = {key(item.factors) for item in current.corrections}
    factors = tuple(
        term for term in catalog
        if any(item.form in {"jet_sin", "jet_cos"} for item in term)
        and key(term) not in occupied
    )
    if len(factors) != len(coefficients):
        raise RuntimeError("the frozen periodic candidate catalog changed")
    selected = np.flatnonzero(coefficients)
    matrix = np.vstack((
        energy[training] / ENERGY_TOLERANCE,
        gradient[training].reshape(-1, energy.shape[1])
        / (GRADIENT_TOLERANCE * np.sqrt(gradient.shape[1])),
    ))
    target = np.r_[
        target_energy[training] / ENERGY_TOLERANCE,
        target_gradient[training].ravel()
        / (GRADIENT_TOLERANCE * np.sqrt(gradient.shape[1])),
    ]
    impact = np.abs(coefficients[selected]) * np.linalg.norm(matrix[:, selected], axis=0)
    ordered = selected[np.argsort(impact)[::-1]]

    def assess(columns, values):
        report = {}
        for name, rows in (("training", training), ("validation", validation)):
            report[f"{name}_energy_cm-1"] = float(np.max(np.abs(
                energy[rows][:, columns] @ values - target_energy[rows]
            )) * CM)
            report[f"{name}_gradient_Eh_angstrom"] = float(np.max(np.abs(
                np.einsum("pdt,t->pd", gradient[rows][:, :, columns], values)
                - target_gradient[rows]
            )))
        report["normalized_maximum"] = max(
            report["training_energy_cm-1"] / 0.5,
            report["validation_energy_cm-1"] / 0.5,
            report["training_gradient_Eh_angstrom"] / GRADIENT_TOLERANCE,
            report["validation_gradient_Eh_angstrom"] / GRADIENT_TOLERANCE,
        )
        return report

    def solve(size):
        columns = ordered[:size]
        values, *_ = lstsq(
            matrix[:, columns], target, lapack_driver="gelsy", check_finite=False,
        )
        return columns, values, assess(columns, values)

    best = None
    first_failure = 0
    for size in range(len(ordered), 0, -25):
        columns, values, errors = solve(size)
        if errors["normalized_maximum"] <= 1.0:
            best = columns.copy(), values.copy(), errors
            continue
        first_failure = size
        break
    if best is None:
        raise RuntimeError("no compressed final ZAFF3 support passes the frozen gates")
    for size in range(len(best[0]) - 1, first_failure, -1):
        columns, values, errors = solve(size)
        if errors["normalized_maximum"] <= 1.0:
            best = columns.copy(), values.copy(), errors
    columns, values, errors = best
    added = tuple(
        AsymptoticPicCorrection(float(value), factors[int(column)])
        for column, value in zip(columns, values, strict=True)
    )
    reduced = replace(
        fitted,
        corrections=current.corrections + added,
        coefficients=np.r_[current.coefficients, values],
        resolved_rank=current.resolved_rank + len(added),
    )
    output = OUT / "local_fit_dynamics_final.pkl"
    pickle.dump(reduced, open(output, "wb"))
    report = {
        "schema": "matrix.architect.zaff3.final-dynamics-reduction.v1",
        "selection": "dimensionless E/G contribution with refit; holdouts excluded",
        "original_terms": len(selected),
        "retained_terms": len(added),
        "reduction_fraction": 1.0 - len(added) / len(selected),
        "errors": errors,
        "fit_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "corrections": [
            {"coefficient": item.coefficient,
             "factors": [asdict(factor) for factor in item.factors]}
            for item in added
        ],
    }
    (OUT / "final_dynamics_reduction.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    serialized = json.loads((OUT / "zaff3_field.json").read_text())
    serialized["status"] = "DYNAMICS_CERTIFICATION_PENDING"
    serialized["corrections"].extend(report["corrections"])
    serialized["dynamics_refinement"] = {
        "protocol": "zaff3-dynamics.v1",
        "maximum_fourier_order": 6,
        "spectroscopic_protection_window_rad": [0.05, 0.10],
        "same_axis_redundant_dihedrals": "retained as response coordinates",
        "original_terms": report["original_terms"],
        "retained_terms": report["retained_terms"],
        "reduction_fraction": report["reduction_fraction"],
        "errors": errors,
        "fit_sha256": report["fit_sha256"],
    }
    (OUT / "zaff3_dynamics_final_field.json").write_text(
        json.dumps(serialized, indent=2) + "\n"
    )
    print(json.dumps({key: value for key, value in report.items()
                      if key != "corrections"}, indent=2))


if __name__ == "__main__":
    main()
