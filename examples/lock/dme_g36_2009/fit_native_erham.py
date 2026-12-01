#!/usr/bin/env python3
"""Fit the 6830 Endres DME components with LOCK's native ERHAM backend."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))

from matrix_rovib.erham import (  # noqa: E402
    ERHAMFourierTerm,
    ERHAMKPRTerm,
    ERHAMModel,
    ERHAMPeriodicMotion,
)
from matrix_rovib.erham_fit import (  # noqa: E402
    ERHAMMotionVariable,
    ERHAMObservation,
    collapse_erham_blends,
    erham_model_coefficients,
    fit_erham_linear,
    fit_erham_mixed,
)
from matrix_rovib.erham_observables import (  # noqa: E402
    ERHAMIntensityModel,
    erham_predictive_uncertainties,
    erham_transition_intensities,
    with_erham_intensity_weights,
)


HERE = Path(__file__).resolve().parent
ACTIVE_PARAMETERS = (
    "A", "B", "C", "DeltaJ", "DeltaJK", "DeltaK", "deltaJ", "deltaK",
    "PhiJ", "PhiJK", "PhiKJ", "PhiK", "phiJ", "phiJK", "phiK",
    "LJJK", "LJK", "LJKK", "lJ", "lJKK", "lK",
    "epsilon10", "AminusMeanBC10", "MeanBC10", "QuarterBmC10",
    "DeltaJ10", "DeltaJK10", "DeltaK10", "deltaJ10", "deltaK10",
    "phiJ10", "phiK10",
)


def dme_model() -> ERHAMModel:
    beta = math.radians(9.117)
    terms = (
        ERHAMFourierTerm("epsilon10", -3.0445, ((1, 0),)),
    )
    q10 = (1, 0)
    kpr = (
        ERHAMKPRTerm("AminusMeanBC10", 2.149e-3, q10, 0, 0, 2),
        ERHAMKPRTerm("MeanBC10", -0.416e-3, q10, 0, 2, 0),
        ERHAMKPRTerm("QuarterBmC10", -0.0908e-3, q10, 2, 0, 0),
        ERHAMKPRTerm("DeltaJ10", 0.2209e-6, q10, 0, 4, 0),
        ERHAMKPRTerm("DeltaJK10", -1.797e-6, q10, 0, 2, 2),
        ERHAMKPRTerm("DeltaK10", 1.74e-6, q10, 0, 0, 4),
        ERHAMKPRTerm("deltaJ10", 0.1579e-6, q10, 2, 2, 0),
        ERHAMKPRTerm("deltaK10", 1.099e-6, q10, 2, 0, 2),
        ERHAMKPRTerm("phiJ10", -0.0432e-9, q10, 2, 4, 0),
        ERHAMKPRTerm("phiK10", -2.29e-9, q10, 2, 0, 4),
    )
    return ERHAMModel(
        motions=(
            ERHAMPeriodicMotion(0.217131, beta),
            ERHAMPeriodicMotion(0.217131, beta),
        ),
        # These are the G36 combined torsional labels, not labels of individual tops.
        species={"AA": (0, 0), "EE": (0, 1), "AE": (1, 1), "EA": (1, -1)},
        rotational_MHz=(38788.18325, 10056.482389, 8886.829843),
        quartic_MHz=(9.085900e-3, -26.86387e-3, 341.9520e-3, 1.775148e-3, -13.8034e-3),
        sextic_MHz=(
            0.007798e-6, 0.1122e-6, -4.0865e-6, 13.7300e-6,
            0.003796e-6, 0.31571e-6, 1.010e-6,
        ),
        octic_MHz=(
            0.0, 0.00687e-9, 0.3079e-9, -0.7941e-9, 0.0,
            0.0000260e-9, 0.0, 0.290e-9, 6.671e-9,
        ),
        fourier_terms=terms,
        kpr_terms=kpr,
        equivalent_motions=True,
        projection_sign=-1,
        symmetry_code=-2,
        reduction="A",
        representation="Ir",
    )


def read_observations(target: str) -> tuple[list[dict[str, str]], tuple[ERHAMObservation, ...]]:
    with gzip.open(HERE / "observations.csv.gz", "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    observations = tuple(
        ERHAMObservation(
            species=row["torsional_species"],
            upper=(int(row["upper_J"]), int(row["upper_Ka"]), int(row["upper_Kc"])),
            lower=(int(row["lower_J"]), int(row["lower_Ka"]), int(row["lower_Kc"])),
            frequency_MHz=float(row[target]),
            uncertainty_MHz=float(row["uncertainty_MHz"]),
            feature_id=row["feature_id"],
            role=row["role"],
        )
        for row in rows
    )
    return rows, observations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--mixed-iterations", type=int, default=2)
    parser.add_argument(
        "--blend-intensities", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--target", choices=("observed_MHz", "published_calculated_MHz"),
        default="observed_MHz",
    )
    parser.add_argument("--output", type=Path, default=HERE / "native_erham_fit.json")
    args = parser.parse_args()
    rows, observations = read_observations(args.target)
    initial = dme_model()
    collapse_blends = args.target == "observed_MHz"
    intensity_model = ERHAMIntensityModel(temperature_K=300.0, dipole_debye=(0.0, 1.302, 0.0))
    if collapse_blends and args.blend_intensities:
        observations = with_erham_intensity_weights(initial, observations, intensity_model)
    base_names = ACTIVE_PARAMETERS[:21]
    fourier_names = ACTIVE_PARAMETERS[21:]
    aa_observations = tuple(row for row in observations if row.species == "AA")
    stages = []
    base = fit_erham_linear(
        initial, aa_observations, base_names, workers=args.workers,
        maximum_iterations=args.iterations, collapse_blends=collapse_blends,
    )
    stages.append(("Watson-AA", base.history))
    fourier = fit_erham_linear(
        base.model, observations, fourier_names, workers=args.workers,
        maximum_iterations=args.iterations, collapse_blends=collapse_blends,
    )
    stages.append(("Fourier-all", fourier.history))
    joint = fit_erham_linear(
        fourier.model, observations, ACTIVE_PARAMETERS, workers=args.workers,
        maximum_iterations=args.iterations, collapse_blends=collapse_blends,
    )
    stages.append(("joint-linear", joint.history))
    motion_variables = (
        ERHAMMotionVariable("rho", (1.0, 1.0), (0.0, 0.0), 1.0e-6),
        ERHAMMotionVariable("beta_rad", (0.0, 0.0), (1.0, -1.0), 1.0e-6),
    )
    result = fit_erham_mixed(
        joint.model, observations, ACTIVE_PARAMETERS, motion_variables,
        workers=args.workers, maximum_iterations=args.mixed_iterations,
        collapse_blends=collapse_blends,
    )
    stages.append(("joint-rho-beta", result.history))
    _frequencies, predictive_sigma = erham_predictive_uncertainties(
        result.model,
        observations,
        result.parameter_names,
        result.covariance,
        motion_variables={item.name: item for item in motion_variables},
        workers=args.workers,
    )
    native_intensities = erham_transition_intensities(
        result.model, observations, intensity_model
    )
    values = erham_model_coefficients(result.model)
    overall_rms = float(
        (sum(value * value for value in result.residuals_MHz) / len(observations)) ** 0.5
    )
    published_residual = [float(row["published_residual_MHz"]) for row in rows]
    published_calculated = [float(row["published_calculated_MHz"]) for row in rows]
    published_component_rms = float(
        (sum(value * value for value in published_residual) / len(published_residual)) ** 0.5
    )
    feature_observed, _feature_sigma, feature_calculated, _jacobian, feature_ids = (
        collapse_erham_blends(observations, result.calculated_MHz)
    )
    feature_residual = feature_observed - feature_calculated
    feature_rms = float((sum(value * value for value in feature_residual) / len(feature_ids)) ** 0.5)
    reproduction_rms = float(
        (
            sum(
                (reference - calculated) ** 2
                for reference, calculated in zip(
                    published_calculated, result.calculated_MHz, strict=True
                )
            )
            / len(observations)
        ) ** 0.5
    )
    roles: dict[str, dict[str, float | int]] = {}
    for role in sorted({row.role for row in observations}):
        selected = [index for index, row in enumerate(observations) if row.role == role]
        residual = result.residuals_MHz[selected]
        weighted = residual / [observations[index].uncertainty_MHz for index in selected]
        roles[role] = {
            "components": len(selected),
            "rms_MHz": float((sum(value * value for value in residual) / len(selected)) ** 0.5),
            "weighted_rms": float((sum(value * value for value in weighted) / len(selected)) ** 0.5),
            "maximum_absolute_residual_MHz": float(max(abs(value) for value in residual)),
        }
    payload = {
        "schema": "matrix.lock.dme-native-erham-fit.v1",
        "target": args.target,
        "dataset": {"components": len(observations), "features": len({row.feature_id for row in observations})},
        "operator_model": {
            "source": "Groner JCP 107, 4483 (1997), DOI 10.1063/1.474810",
            "watson": "A reduction, Ir, through octic order",
            "fourier_harmonics": "equivalent-top q=(1,0) orbit",
            "rho_axis_projection": "exact ERHAM B_kprq reduced coupled-K matrix",
            "linear_fitted_parameters": len(ACTIVE_PARAMETERS),
            "nonlinear_fitted_parameters": 2,
            "blend_weights": "frozen initial-model native 300 K b-type line strengths"
            if args.blend_intensities else "uniform component weights",
        },
        "fit": {
            "history": [
                {"stage": stage, **asdict(item)}
                for stage, history in stages for item in history
            ],
            "by_frozen_role": roles,
            "parameters_MHz": {name: values[name] for name in ACTIVE_PARAMETERS},
            "rho": result.model.motions[0].rho,
            "beta_deg": math.degrees(result.model.motions[0].beta_rad),
            "predictive_uncertainty_MHz": {
                "median": float(np.median(predictive_sigma)),
                "p90": float(np.quantile(predictive_sigma, 0.90)),
                "maximum": float(np.max(predictive_sigma)),
                "method": "full linearized covariance including rho and beta",
            },
        },
        "qualification": {
            "native_component_rms_MHz": overall_rms,
            "native_blended_feature_rms_MHz": feature_rms,
            "blended_features": len(feature_ids),
            "published_expanded_ERHAM_component_rms_MHz": published_component_rms,
            "native_vs_published_catalog_rms_MHz": reproduction_rms,
            "status": "qualified"
            if (
                reproduction_rms <= 0.1
                if args.target == "published_calculated_MHz"
                else overall_rms <= 1.02 * published_component_rms
            )
            else "not qualified",
        },
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    catalog = args.output.with_suffix(".csv.gz")
    with gzip.open(catalog, "wt", newline="") as stream:
        fieldnames = list(rows[0]) + [
            "native_calculated_MHz", "native_residual_MHz",
            "native_intensity", "native_predictive_sigma_MHz",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row, calculated, residual, strength, uncertainty in zip(
            rows, result.calculated_MHz, result.residuals_MHz,
            native_intensities, predictive_sigma, strict=True
        ):
            writer.writerow({
                **row,
                "native_calculated_MHz": calculated,
                "native_residual_MHz": residual,
                "native_intensity": strength,
                "native_predictive_sigma_MHz": uncertainty,
            })
    print(json.dumps({"output": str(args.output), "catalog": str(catalog), "roles": roles}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
