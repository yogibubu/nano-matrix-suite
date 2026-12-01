"""Compress the ZAFF3 dynamics continuation while preserving its E/G gates."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import pickle

import numpy as np
from scipy.linalg import lstsq

from fit import CM, OUT
from matrix_architect.asymptotic_pic import AsymptoticPicCorrection


ENERGY_TOLERANCE = 0.5 / CM
GRADIENT_TOLERANCE = 5.0e-4


def main() -> None:
    design = np.load(OUT / "dynamics_refinement_design.npz")
    raw = np.load(OUT / "dynamics_refinement.npz")
    targets = np.load(OUT / "scan_validation.npz")
    current = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    fitted = pickle.load(open(OUT / "local_fit_dynamics.pkl", "rb"))
    energy = design["energy_design"]
    gradient = design["gradient_design"]
    coefficients = raw["coefficients"]
    selected = np.flatnonzero(coefficients)
    training = np.r_[np.arange(36), np.arange(152, 216)]
    validation = np.arange(36, 152)
    target_energy = -targets["energy_error_cm"] / CM
    target_gradient = -targets["gradient_error_Eh_angstrom"]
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

    def assess(columns: np.ndarray, values: np.ndarray) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, rows in (("training", training), ("validation", validation)):
            result[f"{name}_energy_cm-1"] = float(np.max(np.abs(
                energy[rows][:, columns] @ values - target_energy[rows]
            )) * CM)
            result[f"{name}_gradient_Eh_angstrom"] = float(np.max(np.abs(
                np.einsum("pdt,t->pd", gradient[rows][:, :, columns], values)
                - target_gradient[rows]
            )))
        result["normalized_maximum"] = max(
            result["training_energy_cm-1"] / 0.5,
            result["validation_energy_cm-1"] / 0.5,
            result["training_gradient_Eh_angstrom"] / GRADIENT_TOLERANCE,
            result["validation_gradient_Eh_angstrom"] / GRADIENT_TOLERANCE,
        )
        return result

    # Rank once by the dimensionless contribution of each fitted column, then
    # find the smallest prefix that still satisfies every hard E/G gate.
    def solve(size: int):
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
        raise RuntimeError("no compressed ZAFF3 dynamics support passes the frozen gates")
    # Refine only the final 24-column interval.  The ranking is fixed before
    # this search, so the resulting support is deterministic.
    for size in range(len(best[0]) - 1, first_failure, -1):
        columns, values, errors = solve(size)
        if errors["normalized_maximum"] <= 1.0:
            best = columns.copy(), values.copy(), errors
    columns, values, errors = best
    added_original = fitted.corrections[len(current.corrections):]
    factor_by_column = {
        column: added_original[position].factors
        for position, column in enumerate(selected)
    }
    added = tuple(
        AsymptoticPicCorrection(float(value), factor_by_column[int(column)])
        for column, value in zip(columns, values, strict=True)
    )
    reduced = replace(
        fitted,
        corrections=current.corrections + added,
        coefficients=np.r_[current.coefficients, values],
        resolved_rank=current.resolved_rank + len(added),
    )
    output = OUT / "local_fit_dynamics_reduced.pkl"
    pickle.dump(reduced, open(output, "wb"))
    report = {
        "schema": "matrix.architect.zaff3_dynamics_reduction.v1",
        "selection": "dimensionless E/G contribution with refit",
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
    (OUT / "dynamics_reduction.json").write_text(json.dumps(report, indent=2) + "\n")
    serialized = json.loads((OUT / "zaff3_field.json").read_text())
    serialized["status"] = "DYNAMICS_REFINEMENT_PENDING_INDEPENDENT_OFF_GRID_CERTIFICATION"
    serialized["corrections"].extend(report["corrections"])
    serialized["dynamics_refinement"] = {
        "protocol": "zaff3-dynamics.v1",
        "spectroscopic_protection_window_rad": [0.05, 0.10],
        "original_terms": report["original_terms"],
        "retained_terms": report["retained_terms"],
        "reduction_fraction": report["reduction_fraction"],
        "errors": errors,
        "fit_sha256": report["fit_sha256"],
    }
    (OUT / "zaff3_dynamics_reduced_field.json").write_text(
        json.dumps(serialized, indent=2) + "\n"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "corrections"}, indent=2))


if __name__ == "__main__":
    main()
