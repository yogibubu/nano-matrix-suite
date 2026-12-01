#!/usr/bin/env python3
"""Refine a compact LOCK model from QM data against 2-methylfuran lines."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from matrix_rovib import (
    LAMLevelSelector,
    LAMRotationSurface,
    fit_lam_assigned_spectrum,
    lock_native_available,
    solve_lam_rotation,
)

CM1_TO_MHZ = 29979.2458


def _load_inputs(directory: Path):
    return (
        json.loads((directory / "qm_seed.json").read_text(encoding="utf-8")),
        json.loads((directory / "experimental_lines.json").read_text(encoding="utf-8")),
    )


def _surface_and_variables(seed, grid_size: int):
    q = np.arange(grid_size, dtype=float) * (2.0 * np.pi / grid_size)
    rotor = seed["rotational_MHz"]
    torsion = seed["torsion"]
    priors = seed["fit_priors"]
    V3 = torsion["V3_cm-1"] * CM1_TO_MHZ
    V6 = torsion["V6_cm-1"] * CM1_TO_MHZ
    potential = np.full(grid_size, 0.5 * (V3 + V6))
    F = np.full((grid_size, 1, 1), torsion["F_MHz"])
    rho = np.zeros((grid_size, 3, 1))
    angle = math.radians(torsion["axis_angle_a_degree"])
    rho[:, 0, 0] = torsion["rho"] * math.cos(angle)
    rho[:, 1, 0] = torsion["rho"] * math.sin(angle)
    R = np.broadcast_to(
        np.diag([rotor["A"], rotor["B"], rotor["C"]]), (grid_size, 3, 3)
    ).copy()
    distortion = seed["quartic_kHz"]
    quartic = np.asarray(
        [
            -distortion["Delta_J"],
            -distortion["Delta_JK"],
            -distortion["Delta_K"],
            distortion["delta_J"],
            distortion["delta_K"],
        ]
    ) / 1000.0
    lam_p4 = np.ones((grid_size, 1))
    p2R = np.zeros((grid_size, 1, 3, 3))
    p2R[:, 0, 0, 0] = p2R[:, 0, 1, 1] = p2R[:, 0, 2, 2] = 1.0
    p2R[:, 0, 0, 1] = p2R[:, 0, 1, 0] = 1.0
    pJ3 = np.zeros((grid_size, 1, 3))
    pJ3[:, 0, 0] = 1.0
    sextic = np.zeros((grid_size, 7))
    sextic[:, 3] = 1.0e-6
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=R,
        periodic=(True,),
        labels=("methyl torsion",),
        quartic_distortion_MHz=np.broadcast_to(quartic, (grid_size, 5)),
        sextic_distortion_MHz=sextic,
        distortion_reduction="A",
        lam_quartic_kinetic_MHz=lam_p4,
        p2_rotational_metric_MHz=p2R,
        p_rotational_cubic_MHz=pJ3,
        torsional_symmetry_order=3,
        metadata={"source": "2-methylfuran B3LYP/aug-cc-pVTZ seed"},
    )
    variables = [
        *[
            {
                "name": f"{axis}_scale",
                "path": f"R.{index}.{index}.scale",
                "initial": 1.0,
                "scale": 0.01,
                "lower": 0.8,
                "upper": 1.2,
                "prior": {"value": 1.0, "sigma": priors["rotational_scale_sigma"]},
            }
            for index, axis in enumerate("ABC")
        ],
        {
            "name": "F_scale",
            "path": "F.0.0.scale",
            "initial": 1.0,
            "scale": 0.03,
            "lower": 0.8,
            "upper": 1.2,
            "prior": {"value": 1.0, "sigma": priors["F_scale_sigma"]},
        },
        {
            "name": "rho_a_scale",
            "path": "rho.0.0.scale",
            "initial": 1.0,
            "scale": 0.05,
            "lower": 0.5,
            "upper": 1.5,
            "prior": {"value": 1.0, "sigma": priors["rho_scale_sigma"]},
        },
        {
            "name": "V3_scale",
            "path": "potential.cos.3",
            "initial": 1.0,
            "scale": 0.05,
            "lower": 0.5,
            "upper": 1.5,
            "multiplier": -0.5 * V3,
            "prior": {"value": 1.0, "sigma": priors["V3_scale_sigma"]},
        },
        {
            "name": "V6_scale",
            "path": "potential.cos.6",
            "initial": 1.0,
            "scale": 1.0,
            "lower": -10.0,
            "upper": 10.0,
            "multiplier": -0.5 * V6,
            "prior": {"value": 1.0, "sigma": priors["V6_scale_sigma"]},
        },
        {
            "name": "k5_MHz",
            "path": "R.one_minus_cos.3.0.0",
            "initial": 0.0, "scale": 2.0, "lower": -20.0, "upper": 20.0,
            "prior": {"value": 0.0, "sigma": 10.0},
        },
        {
            "name": "Fv_MHz",
            "path": "R.one_minus_cos.3.isotropic",
            "initial": 0.0, "scale": 2.0, "lower": -20.0, "upper": 20.0,
            "prior": {"value": 0.0, "sigma": 10.0},
        },
        {
            "name": "c2_MHz",
            "path": "R.one_minus_cos.3.b_minus_c",
            "initial": 0.0, "scale": 2.0, "lower": -20.0, "upper": 20.0,
            "prior": {"value": 0.0, "sigma": 10.0},
        },
        {
            "name": "Nv_MHz",
            "path": "R.one_minus_cos.6.isotropic",
            "initial": 0.0, "scale": 1.0, "lower": -10.0, "upper": 10.0,
            "prior": {"value": 0.0, "sigma": 5.0},
        },
        {
            "name": "Delta_ab_MHz",
            "path": "p2R.0.0.1.scale",
            "initial": 0.0, "scale": 0.1, "lower": -2.0, "upper": 2.0,
            "prior": {"value": 0.0, "sigma": 1.0},
        },
        {
            "name": "Gv_MHz",
            "path": "p2R.0.isotropic.scale",
            "initial": 0.0, "scale": 0.1, "lower": -2.0, "upper": 2.0,
            "prior": {"value": 0.0, "sigma": 1.0},
        },
        {
            "name": "Lv_MHz",
            "path": "pJ3.0.0.scale",
            "initial": 0.0, "scale": 0.01, "lower": -0.2, "upper": 0.2,
            "prior": {"value": 0.0, "sigma": 0.1},
        },
        {
            "name": "k4_MHz",
            "path": "lam_p4.0.scale",
            "initial": 0.0, "scale": 3.0, "lower": -30.0, "upper": 30.0,
            "prior": {"value": 0.0, "sigma": 15.0},
        },
        {
            "name": "HK_microMHz",
            "path": "sextic.3.scale",
            "initial": 0.0, "scale": 1.0, "lower": -20.0, "upper": 20.0,
            "prior": {"value": 0.0, "sigma": 10.0},
        },
    ]
    return surface, variables


def _observation(row):
    symmetry = "A" if row["symmetry"] == "A" else "E+"
    label = (
        f'{row["upper"]["J"]}_{row["upper"]["Ka"]}{row["upper"]["Kc"]}-'
        f'{row["lower"]["J"]}_{row["lower"]["Ka"]}{row["lower"]["Kc"]}-'
        f'{row["symmetry"]}-vt{row["vt"]}'
    )
    return {
        "label": label,
        "frequency_MHz": row["frequency_MHz"],
        "uncertainty_MHz": row["uncertainty_MHz"],
        "lower": {**row["lower"], "torsional_state": row["vt"], "lam_symmetry": symmetry},
        "upper": {**row["upper"], "torsional_state": row["vt"], "lam_symmetry": symmetry},
    }


def _qm_starting_surface(surface, variables):
    potential = np.array(surface.potential_MHz, copy=True)
    q = surface.coordinates[0]
    for variable in variables:
        if variable["path"].startswith("potential.cos."):
            order = int(variable["path"].rsplit(".", 1)[1])
            potential += variable["initial"] * variable["multiplier"] * np.cos(order * q)
    sextic = np.array(surface.sextic_distortion_MHz, copy=True)
    sextic[..., 3] = 0.0
    return replace(
        surface,
        potential_MHz=potential,
        lam_quartic_kinetic_MHz=np.zeros_like(surface.lam_quartic_kinetic_MHz),
        p2_rotational_metric_MHz=np.zeros_like(surface.p2_rotational_metric_MHz),
        p_rotational_cubic_MHz=np.zeros_like(surface.p_rotational_cubic_MHz),
        sextic_distortion_MHz=sextic,
    )


def _predict(surface, observations, *, workers, j_values=None):
    selected_j = sorted(
        set(j_values or ())
        | {selector["J"] for row in observations for selector in (row["lower"], row["upper"])}
    )
    solved = solve_lam_rotation(
        surface,
        j_values=selected_j,
        lam_state_count=9,
        level_count=70,
        assembly_backend="compiled",
        diagonalizer_backend="scipy",
        workers=workers,
    )
    values = []
    for row in observations:
        energies = []
        for side in ("lower", "upper"):
            selector = LAMLevelSelector.from_dict(row[side])
            matches = [
                level.energy_MHz
                for level in solved.blocks[selector.J].levels
                if level.Ka == selector.Ka
                and level.Kc == selector.Kc
                and level.torsional_state == selector.torsional_state
                and level.lam_symmetry == selector.lam_symmetry
            ]
            if len(matches) != 1:
                raise RuntimeError(f"selector for {row['label']} matched {len(matches)} levels")
            energies.append(matches[0])
        values.append(energies[1] - energies[0])
    return np.asarray(values), solved


def _metrics(predicted, observations):
    observed = np.asarray([row["frequency_MHz"] for row in observations])
    residual = predicted - observed
    return {
        "count": len(observations),
        "rms_residual_MHz": float(np.sqrt(np.mean(residual * residual))),
        "maximum_absolute_residual_MHz": float(np.max(np.abs(residual))),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--grid-size", type=int, default=48)
    parser.add_argument("--benchmark-j-max", type=int, default=35)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.benchmark_repeats < 1:
        raise ValueError("benchmark repeats must be positive")
    if not lock_native_available():
        raise RuntimeError("the compiled matrix_rovib._lock_native extension is required")

    directory = Path(__file__).resolve().parent
    seed, data = _load_inputs(directory)
    surface, variables = _surface_and_variables(seed, args.grid_size)
    observations = [_observation(row) for row in data["lines"]]
    training = [row for index, row in enumerate(observations) if index % 4]
    validation = [row for index, row in enumerate(observations) if index % 4 == 0]

    qm_start = _qm_starting_surface(surface, variables)
    initial_training, initial_solution = _predict(qm_start, training, workers=args.workers)
    initial_validation, _ = _predict(qm_start, validation, workers=args.workers)
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 9,
        "levels_per_j": 70,
        "variables": variables,
        "observations": training,
        "options": {
            "tracking": "labels",
            "assembly_backend": "compiled",
            "diagonalizer_backend": "scipy",
            "workers": args.workers,
            "jacobian_workers": args.workers,
            "block_workers": 1,
            "jacobian_scheme": "forward",
            "max_nfev": 80,
            "ftol": 1.0e-6,
            "xtol": 1.0e-6,
            "gtol": 1.0e-6,
            "loss": "linear",
        },
    }
    started = time.perf_counter()
    fitted = fit_lam_assigned_spectrum(surface, request)
    fit_seconds = time.perf_counter() - started
    final_training, final_solution = _predict(fitted.surface, training, workers=args.workers)
    final_validation, _ = _predict(fitted.surface, validation, workers=args.workers)

    benchmark_j = range(args.benchmark_j_max + 1)
    serial_samples, parallel_samples = [], []
    for _repeat in range(args.benchmark_repeats):
        started = time.perf_counter()
        serial = solve_lam_rotation(
            fitted.surface, j_values=benchmark_j, lam_state_count=12, level_count=100,
            assembly_backend="compiled", diagonalizer_backend="scipy", workers=1,
        )
        serial_samples.append(time.perf_counter() - started)
        started = time.perf_counter()
        parallel = solve_lam_rotation(
            fitted.surface, j_values=benchmark_j, lam_state_count=12, level_count=100,
            assembly_backend="compiled", diagonalizer_backend="scipy", workers=args.workers,
        )
        parallel_samples.append(time.perf_counter() - started)
    serial_seconds = float(np.median(serial_samples))
    parallel_seconds = float(np.median(parallel_samples))
    maximum_parallel_difference = max(
        float(np.max(np.abs(serial.blocks[J].energies_MHz - parallel.blocks[J].energies_MHz)))
        for J in benchmark_j
    )

    initial_train_metrics = _metrics(initial_training, training)
    initial_validation_metrics = _metrics(initial_validation, validation)
    final_train_metrics = _metrics(final_training, training)
    final_validation_metrics = _metrics(final_validation, validation)
    fitted_values = {item["name"]: item["value"] for item in fitted.payload["variables"]}
    rotor = seed["rotational_MHz"]
    torsion = seed["torsion"]
    refined = {
        "A_MHz": rotor["A"] * fitted_values["A_scale"],
        "B_MHz": rotor["B"] * fitted_values["B_scale"],
        "C_MHz": rotor["C"] * fitted_values["C_scale"],
        "F_MHz": torsion["F_MHz"] * fitted_values["F_scale"],
        "rho_a": torsion["rho"] * math.cos(math.radians(torsion["axis_angle_a_degree"]))
        * fitted_values["rho_a_scale"],
        "V3_cm-1": torsion["V3_cm-1"] * fitted_values["V3_scale"],
        "V6_cm-1": torsion["V6_cm-1"] * fitted_values["V6_scale"],
        **{name: fitted_values[name] for name in (
            "k5_MHz", "Fv_MHz", "c2_MHz", "Nv_MHz", "Delta_ab_MHz",
            "Gv_MHz", "Lv_MHz", "k4_MHz", "HK_microMHz",
        )},
    }
    boundary_variables = [
        item["name"]
        for item, definition in zip(fitted.payload["variables"], variables, strict=True)
        if min(abs(item["value"] - definition["lower"]), abs(item["value"] - definition["upper"]))
        < 1.0e-3 * max(1.0, abs(item["value"]))
    ]
    passed = (
        fitted.payload["success"]
        and final_train_metrics["rms_residual_MHz"] < initial_train_metrics["rms_residual_MHz"] / 20.0
        and final_validation_metrics["rms_residual_MHz"]
        < initial_validation_metrics["rms_residual_MHz"] / 20.0
        and maximum_parallel_difference < 2.0e-7
        and parallel.hermiticity_error_MHz < 1.0e-7
        and "lock-cpp" in parallel.assembly_backends
    )
    report = {
        "schema": "matrix.lock.qm_seeded_refinement_report.v1",
        "molecule": seed["molecule"],
        "source": data["source"],
        "split": {"rule": "every fourth source-order line held out", "training": len(training), "validation": len(validation)},
        "qm_seed": seed,
        "model": {
            "description": "16-parameter one-dimensional DVR model with QM quartics and nine fitted higher-order torsion-rotation operators",
            "grid_size": args.grid_size,
            "fit_variables": variables,
            "deliberate_omissions": [
                "operators beyond the 16 active parameters on the selected low-J subset",
                "an explicit numerical transformation of every BELGI-Cs RAM convention into the QM principal-axis frame",
                "a fit of the complete 17894-line source table",
            ],
        },
        "refinement": {
            "fit_seconds": fit_seconds,
            "initial_training": initial_train_metrics,
            "final_training": final_train_metrics,
            "initial_validation": initial_validation_metrics,
            "final_validation": final_validation_metrics,
            "refined_parameters": refined,
            "boundary_variables": boundary_variables,
            "fit_result": fitted.to_dict(),
        },
        "performance": {
            "compiled_backend": list(parallel.assembly_backends),
            "fit_parallelism": fitted.payload["parallelism"],
            "benchmark_J_range": [0, args.benchmark_j_max],
            "serial_seconds": serial_seconds,
            "parallel_seconds": parallel_seconds,
            "serial_samples_seconds": serial_samples,
            "parallel_samples_seconds": parallel_samples,
            "repeats": args.benchmark_repeats,
            "workers": args.workers,
            "speedup": serial_seconds / parallel_seconds,
            "maximum_serial_parallel_energy_difference_MHz": maximum_parallel_difference,
            "hermiticity_error_MHz": parallel.hermiticity_error_MHz,
            "algorithmic_acceleration": [
                "dimensionless parameter multipliers improve trust-region conditioning",
                "forward finite differences halve Hamiltonian solves relative to central differences",
                "Jacobian columns and independent J blocks support parallel execution",
                "Hamiltonian evaluations are cached and assembly uses the compiled C++ kernel",
            ],
        },
        "scientific_interpretation": {
            "result": "QM-to-experiment refinement lowers both training and unseen-line errors",
            "qualification": "all nine published higher-order operator families are included; the residual remains above measurement accuracy because the example uses a small low-J subset and a direct PAS-to-DVR mapping rather than reproducing every BELGI-Cs convention",
            "boundary_diagnostic": "parameters at a bound are retained and reported as evidence that the model or data span must be enlarged, rather than silently accepted as a spectroscopic fit",
            "lock_advantages": [
                "the same typed surface carries the QM potential, kinetic metric, rotation tensor, rho coupling, and distortion",
                "p-alpha fourth-order, p-alpha-squared rotation, p-alpha rotational-cubic, coordinate-Fourier rotation, and Watson sextic terms share the contracted basis",
                "Gaussian QM priors regularize weak directions while data and augmented ranks are reported separately",
                "a deterministic holdout tests prediction instead of reporting training residuals alone",
                "variational DVR state tracking continues into spin, hyperfine, intensity, and multi-LAM workflows",
                "compiled assembly and two-level parallel scheduling preserve serial-equivalent eigenvalues",
            ],
        },
        "acceptance": {"passed": passed},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"QM refinement: train {initial_train_metrics['rms_residual_MHz']:.3f} -> "
        f"{final_train_metrics['rms_residual_MHz']:.3f} MHz; validation "
        f"{initial_validation_metrics['rms_residual_MHz']:.3f} -> "
        f"{final_validation_metrics['rms_residual_MHz']:.3f} MHz; "
        f"parallel speedup={serial_seconds / parallel_seconds:.2f}x; passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
