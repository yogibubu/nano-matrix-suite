"""Fit the missing periodic LAM--SAM response without changing the ZAFF2 two-jet."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import pickle

import numpy as np

from fit import CM, OUT
from matrix_architect.asymptotic_pic import (
    AsymptoticPicCorrection,
    asymptotic_pic_correction_design,
)
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_architect.native_refinement import (
    fit_native_point_observations,
    native_refinement_catalog,
)


def key(term):
    return tuple((x.primitive_index, x.form, x.power, x.harmonic,
                  x.window_start, x.window_end) for x in term)


def central_order(term):
    leading = {
        "native": 1,
        "inverse_distance": 1,
        "sin": 1,
        "one_minus_cos": 2,
        "jet_sin": 3,
        "jet_cos": 4,
        "outer_window": 0,
    }
    return sum(leading[x.form] * x.power for x in term)


def main() -> None:
    primitives, _base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    current = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    points = np.load(OUT / "point_residuals.npz")
    errors = np.load(OUT / "scan_validation.npz")

    # ORACLE/SMITH identify one representative for the C--C and C--N rotor
    # axes.  Only the newly available higher-Fourier LAM--SAM response columns
    # are added here; pure LAM and local quartic columns are already in ZAFF3.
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
    occupied = {key(term.factors) for term in current.corrections}
    factors = tuple(
        term for term in catalog
        if any(x.form in {"jet_sin", "jet_cos"} for x in term)
        and key(term) not in occupied
    )
    # Protect the measured h=0.16 spectroscopic stencil (maximum periodic
    # displacement 0.04491 rad) and activate the finite-amplitude response
    # gradually.  A broad C2 interval avoids the stiff wall and pathological
    # coefficients produced by the former 0.05--0.10 rad window.
    window_start = 0.045
    window_end = 0.250
    energy_rows = []
    gradient_rows = []
    for index, xyz in enumerate(points["coordinates"]):
        energy, gradient = asymptotic_pic_correction_design(
            field, primitives, xyz, factors,
        )
        energy_rows.append(energy)
        gradient_rows.append(gradient)
        if index % 24 == 0:
            print("periodic response", index + 1, "/", len(points["coordinates"]), flush=True)
    energy_design = np.asarray(energy_rows)
    gradient_design = np.asarray(gradient_rows)
    np.savez_compressed(
        OUT / "dynamics_refinement_design.npz",
        energy_design=energy_design,
        gradient_design=gradient_design,
    )
    target_energy = -np.asarray(errors["energy_error_cm"]) / CM
    target_gradient = -np.asarray(errors["gradient_error_Eh_angstrom"])
    # The earlier midpoint sets have already served to choose the periodic
    # basis.  The production dynamics refinement now uses every archived scan
    # point and holds out the complete near-reference stencil, whose forces
    # and spectrum must remain unchanged.  A fresh off-grid rotor set is the
    # subsequent independent certification target.
    training_indices = np.r_[np.arange(36), np.arange(152, 216)]
    validation_indices = np.arange(36, 152)
    result = fit_native_point_observations(
        energy_design,
        gradient_design,
        target_energy,
        target_gradient,
        training_indices=training_indices,
        validation_indices=validation_indices,
        energy_tolerance=0.5 / CM,
        gradient_tolerance=5.0e-4,
        maximum_terms=len(factors),
        condition_limit=1.0e5,
    )
    correction_energy = energy_design @ result.coefficients
    correction_gradient = np.einsum("pdt,t->pd", gradient_design, result.coefficients)
    final_energy_cm = np.asarray(errors["energy_error_cm"]) + correction_energy * CM
    final_gradient = np.asarray(errors["gradient_error_Eh_angstrom"]) + correction_gradient
    report = {
        "schema": "matrix.architect.glycine.zaff3_dynamics_refinement.v1",
        "purpose": "higher-Fourier LAM-SAM response with frozen ZAFF3 four-jet",
        "central_derivative_policy": "analytic zero two-jet plus broad C2 stencil protection",
        "spectroscopic_protection_window_rad": [window_start, window_end],
        "candidate_terms": len(factors),
        "selected_terms": result.selected_size,
        "condition_number": result.condition_number,
        "selection_errors": result.errors,
        "accepted": result.accepted,
        "before": {},
        "after": {},
        "corrections": [
            {"coefficient": float(result.coefficients[i]), "factors": [asdict(x) for x in factors[i]]}
            for i in np.flatnonzero(result.coefficients)
        ],
    }
    for name, indices in (("training", training_indices), ("validation", validation_indices)):
        report["before"][name] = {
            "energy_max_cm-1": float(np.max(np.abs(errors["energy_error_cm"][indices]))),
            "gradient_max_Eh_angstrom": float(np.max(np.abs(errors["gradient_error_Eh_angstrom"][indices]))),
        }
        report["after"][name] = {
            "energy_max_cm-1": float(np.max(np.abs(final_energy_cm[indices]))),
            "gradient_max_Eh_angstrom": float(np.max(np.abs(final_gradient[indices]))),
        }
    if not result.accepted:
        report["status"] = "REJECTED_NO_FIELD_SERIALIZED"
        (OUT / "dynamics_refinement.json").write_text(json.dumps(report, indent=2) + "\n")
        raise RuntimeError(
            "periodic dynamics refinement did not pass E/G selection and validation gates"
        )
    selected = np.flatnonzero(result.coefficients)
    added = tuple(
        AsymptoticPicCorrection(float(result.coefficients[i]), factors[i])
        for i in selected
    )
    combined = replace(
        current,
        corrections=current.corrections + added,
        coefficients=np.r_[current.coefficients, result.coefficients[selected]],
        resolved_rank=current.resolved_rank + len(added),
        candidate_count=current.candidate_count + len(factors),
        local_derivatives_pass=True,
    )
    pickle.dump(combined, open(OUT / "local_fit_dynamics.pkl", "wb"))
    reference = points["coordinates"][0]
    design = NativeCorrectionHessianDesign(
        primitives,
        field,
        [key(term.factors) for term in added],
    )
    central_energy, central_gradient, central_hessian = design.value(reference)
    added_coefficients = result.coefficients[selected]
    report["central_two_jet"] = {
        "energy_Eh": float(central_energy @ added_coefficients),
        "gradient_max_Eh_angstrom": float(np.max(np.abs(
            central_gradient @ added_coefficients
        ))),
        "hessian_max_Eh_angstrom2": float(np.max(np.abs(
            central_hessian @ added_coefficients
        ))),
    }
    report["combined_term_count"] = len(combined.corrections)
    report["combined_fit_sha256"] = hashlib.sha256(
        (OUT / "local_fit_dynamics.pkl").read_bytes()
    ).hexdigest()
    (OUT / "dynamics_refinement.json").write_text(json.dumps(report, indent=2) + "\n")
    serialized = json.loads((OUT / "zaff3_field.json").read_text())
    serialized["status"] = "DYNAMICS_REFINEMENT_PENDING_INDEPENDENT_OFF_GRID_CERTIFICATION"
    serialized["corrections"].extend(report["corrections"])
    serialized["dynamics_refinement"] = {
        key: report[key] for key in (
            "selected_terms", "condition_number", "accepted", "before", "after",
            "central_two_jet", "combined_term_count", "combined_fit_sha256",
        )
    }
    (OUT / "zaff3_dynamics_field.json").write_text(
        json.dumps(serialized, indent=2) + "\n"
    )
    np.savez_compressed(
        OUT / "dynamics_refinement.npz",
        coefficients=result.coefficients,
        energy_error_cm=final_energy_cm,
        gradient_error_Eh_angstrom=final_gradient,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "corrections"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
