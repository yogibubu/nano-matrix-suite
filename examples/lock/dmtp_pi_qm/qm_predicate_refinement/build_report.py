"""Rebuild the numerical report and QM/fit parameter table from saved artifacts."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source))
from matrix_rovib.qm_seeded import deterministic_blind_split


def read(path):
    return json.loads((HERE / path).read_text())


def write(path, value):
    (HERE / path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table_csv(path, rows):
    with (HERE / path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    train = read("training/fit.json")
    fit = read("all_lines/fit.json")
    model = read("all_lines/model.json")
    seed = read("all_lines/qm_seed.json")
    settings = {row["path"]: row for row in seed["parameters"]}
    surface_path = HERE.parent / "fourier_invariant/lock_surface_grid51.npz"
    with np.load(surface_path) as surface:
        f = surface["F_MHz"]
        rho = np.einsum("ba,...bm->...am", np.array(model["principal_rotation"]), surface["rho"])
    coefficients = model["potential"]["coefficients_MHz"]
    quartic = json.loads((ROOT / "tests/fixtures/lock/dmtp_qm_quartic_s6.json").read_text())
    rows = []

    def add(path, label, initial, unit, definition):
        scale = fit["parameters"][path]
        rows.append(
            {
                "parameter": path,
                "quantity": label,
                "unit": unit,
                "QM_initial": float(initial),
                "fitted": float(initial * scale),
                "change_percent": float(100 * (scale - 1)),
                "formal_standard_error": float(abs(initial) * fit["standard_errors"][path]),
                "predicate_pull": float(fit["predicate_pulls"][path]),
                "definition": definition,
                "QM_predicate_relative_model_width": settings[path]["sigma"],
            }
        )

    for a, label in enumerate("ABC"):
        add(
            f"R.{a}.scale",
            label,
            model["reference_ABC_MHz"][a],
            "MHz",
            "Principal rotational metric at the QM potential minimum; the fitted correction is constant over the grid, not a new Cartesian geometry.",
        )
    add(
        "F.scale",
        "mean diagonal F",
        np.diagonal(f, axis1=-2, axis2=-1).mean(),
        "MHz",
        "Mean over both diagonal entries and the torsional grid; full angular dependence retained.",
    )
    add(
        "F.off_diagonal.scale",
        "mean F12",
        f[..., 0, 1].mean(),
        "MHz",
        "Mean off-diagonal kinetic field over the torsional grid; negative sign retained.",
    )
    for a, label in enumerate("abc"):
        add(
            f"rho.{a}.scale",
            f"RMS rho_{label}",
            np.sqrt(np.mean(rho[..., a, :] ** 2)),
            "1",
            "RMS amplitude over both LAM components and the torsional grid in the common principal frame; component signs and angular dependence retained.",
        )
    modes = model["potential"]["modes"]
    for k, value in enumerate(coefficients):
        column = model["potential"]["selected_dictionary_columns"][k]
        kind = "cos" if column < len(modes) else "sin"
        mode = modes[column % len(modes)]
        add(
            f"potential.{k}.scale",
            f"c_phi{k + 1}",
            value / 29979.2458,
            "cm^-1",
            f"Coefficient of zero-mean, unit-RMS PI projection of {kind}({mode}.q); same fixed field in initial and fitted columns, not a barrier height.",
        )
    for k, (name, value) in enumerate(quartic["published_constants_kHz"].items()):
        add(
            f"quartic.{k}.scale",
            name,
            value,
            "kHz",
            "Conventional Watson A/Ir quartic constant; initial MP2 calculated column of primary Table S6(a).",
        )
    add(
        "potential.2.scale",
        "V3 one-top component (derived)",
        -2 * coefficients[2] / 29979.2458,
        "cm^-1",
        "Derived, not an additional parameter: phi3 = cos(3 q1)+cos(3 q2), so V3 = -2 c_phi3. Cross-torsional terms also contribute to barriers along constrained paths.",
    )
    table_csv("QM_vs_fitted_parameters.csv", rows)
    write("QM_vs_fitted_parameters.json", rows)

    with (ROOT / "tests/fixtures/lock/dmtp_g36_table_s5.csv").open() as handle:
        observations = [
            r for r in csv.DictReader(handle) if r["included_in_published_fit"] == "true"
        ]
    quantum_keys = ("upper_J", "upper_Ka", "upper_Kc", "lower_J", "lower_Ka", "lower_Kc")
    split = deterministic_blind_split(
        [{"label": ",".join(row[k] for k in quantum_keys)} for row in observations],
        validation_fraction=0.2,
    )
    line_rows = []
    for i, (row, role) in enumerate(zip(observations, split, strict=True)):
        line_rows.append(
            {
                **row,
                "validation_role": role["role"],
                "training_fit_predicted_MHz": train["predictions_MHz"][i],
                "training_fit_residual_kHz": 1000 * train["residuals_MHz"][i],
                "all_line_fit_predicted_MHz": fit["predictions_MHz"][i],
                "all_line_fit_residual_kHz": 1000 * fit["residuals_MHz"][i],
            }
        )
    table_csv("assigned_fit_residuals.csv", line_rows)

    evaluations = {
        name: read(f"validation/{name}/evaluation.json")
        for name in ("grid51_states49", "grid51_states81", "grid45_states81", "recontracted81")
    }
    predictions = {key: np.array(value["predictions_MHz"]) for key, value in evaluations.items()}

    def difference(a, b):
        delta = np.asarray(a) - np.asarray(b)
        return {
            "maximum_Hz": float(np.max(abs(delta)) * 1e6),
            "RMS_Hz": float(np.sqrt(np.mean(delta**2)) * 1e6),
        }

    checks = {
        "independent_endpoint": difference(fit["predictions_MHz"], predictions["grid51_states49"]),
        "contraction_49_to_81": difference(
            predictions["grid51_states49"], predictions["grid51_states81"]
        ),
        "grid_45_to_51_at_81": difference(
            predictions["grid45_states81"], predictions["grid51_states81"]
        ),
        "recontraction_at_fitted_parameters_81": difference(
            predictions["grid51_states81"], predictions["recontracted81"]
        ),
        "Jacobian_directional_relative_errors": {
            k: v["jacobian_directional_relative_error"] for k, v in evaluations.items()
        },
        "cache": read("validation/cache_audit.json"),
    }
    current = read("validation/current_driver/evaluation.json")
    checks["current_driver_frequency_change"] = difference(
        fit["predictions_MHz"], current["predictions_MHz"]
    )
    checks["current_driver_Jacobian_maximum_change"] = float(
        np.max(abs(np.array(current["jacobian"]) - evaluations["grid51_states49"]["jacobian"]))
    )
    names = fit["parameter_names"]
    scales = np.array([settings[n]["scale"] for n in names])
    widths = np.array([settings[n]["sigma"] for n in names])
    x = np.array([fit["parameters"][n] for n in names])
    j = np.array(evaluations["grid51_states49"]["jacobian"])
    residual = np.r_[np.array(fit["residuals_MHz"]) / model["line_scale_MHz"], (x - 1) / widths]
    design = np.vstack((j * scales / model["line_scale_MHz"], np.diag(scales / widths)))
    step = np.linalg.lstsq(design, -residual, rcond=1e-12)[0]
    stationarity = {
        "maximum_linearized_frequency_step_Hz": float(max(abs(j @ (scales * step))) * 1e6),
        "predicted_objective_reduction": float(
            residual @ residual - (residual + design @ step) @ (residual + design @ step)
        ),
        "objective": float(residual @ residual),
        "maximum_parameter_step_in_formal_sigma": float(
            max(abs(scales * step) / np.array([fit["standard_errors"][n] for n in names]))
        ),
    }
    write("validation/stationarity.json", stationarity)
    checks["stationarity"] = stationarity
    species = {}
    for label in sorted({r["torsional_species"] for r in observations}):
        residual = np.array(
            [r["all_line_fit_residual_kHz"] for r in line_rows if r["torsional_species"] == label]
        )
        species[label] = {
            "count": len(residual),
            "RMS_kHz": float(np.sqrt(np.mean(residual**2))),
            "maximum_kHz": float(max(abs(residual))),
        }
    report = {
        "schema": "matrix.lock.pi_qm_predicate_qualification.v1",
        "molecule": "2,5-dimethylthiophene",
        "experimental_source_doi": "10.1039/C5CP03513A",
        "training_count": 130,
        "held_out_count": 27,
        "included_line_count": len(observations),
        "parameter_count": len(fit["parameters"]),
        "training_RMS_kHz": 1000 * train["training_rms_MHz"],
        "held_out_RMS_kHz": 1000 * train["validation_rms_MHz"],
        "all_line_RMS_kHz": 1000 * fit["training_rms_MHz"],
        "XIAM_tabulated_residual_RMS_kHz": float(
            np.sqrt(np.mean([float(r["XIAM_residual_kHz"]) ** 2 for r in observations]))
        ),
        "XIAM_comparison_scope": "Unweighted RMS of the same 157 included Table S5 residuals, rounded in the source to 0.1 kHz; this is not a degrees-of-freedom-adjusted fit standard deviation.",
        "all_line_maximum_kHz": 1000 * max(abs(np.array(fit["residuals_MHz"]))),
        "by_species": species,
        "training_optimizer": train["optimizer"],
        "all_line_optimizer": fit["optimizer"],
        "numerical_checks": checks,
        "QM_vs_fitted_parameters": rows,
        "bound_contacts": fit["bound_contacts"],
        "predicate_widths_calibrated": False,
        "line_weighting_scale_MHz": model["line_scale_MHz"],
        "line_weighting_status": model["line_scale_status"],
        "scientific_scope": "Native two-LAM fit with fixed invariant QM Fourier fields and physical tensor/quartic parameters; no line-specific corrections. Full-line calibration is separate from the held-out prediction check.",
        "limits": [
            "Formal errors are conditional on assumed QM predicate widths and equal experimental weights, without model-discrepancy correction.",
            "The original QM scan does not independently identify sixth versus third torsional harmonics.",
            "The fit refines an effective Hamiltonian, not a unique Cartesian geometry or independently measured torsional surface.",
        ],
    }
    report["input_sha256"] = {
        str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.rglob("*.json"))
        if p.name not in {"report.json", "QM_vs_fitted_parameters.json"}
    }
    write("report.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "training_RMS_kHz",
                    "held_out_RMS_kHz",
                    "all_line_RMS_kHz",
                    "numerical_checks",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
