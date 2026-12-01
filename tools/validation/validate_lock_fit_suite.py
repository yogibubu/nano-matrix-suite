#!/usr/bin/env python3
"""Run independent LOCK fit checks and write one machine-readable report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_lock_ho2 import fit_ho2  # noqa: E402
from matrix_rovib import (  # noqa: E402
    LAMRotationSurface,
    NativeRotorParameters,
    SpinHyperfineModel,
    fit_global_assigned_spectra,
    fit_lam_assigned_spectrum,
    hellmann_feynman_diagonal,
    lock_native_available,
    solve_lam_rotation,
    solve_spin_hyperfine_rotor,
)


DEFAULT_OUTPUT = ROOT / "docs/reports/lock_fit_validation_suite_20261015.json"


def selector(level):
    return {name: getattr(level, name) for name in ("N", "two_J", "two_F", "Ka", "Kc")}


def rotor_lines(parameters, dataset):
    solved = solve_spin_hyperfine_rotor(parameters, SpinHyperfineModel(), n_values=(0, 1))
    levels = [level for block in solved.blocks for level in block.levels]
    ground = next(level for level in levels if level.N == 0)
    return [
        {
            "dataset": dataset,
            "frequency_MHz": level.energy_MHz - ground.energy_MHz,
            "uncertainty_MHz": 0.01,
            "lower": selector(ground),
            "upper": selector(level),
        }
        for level in levels
        if level.N == 1
    ]


def validate_hf():
    rng = np.random.default_rng(1701)
    raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    vectors, _ = np.linalg.qr(raw)
    operators = []
    for _index in range(5):
        raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        operators.append(0.5 * (raw + raw.conj().T))
    reference = hellmann_feynman_diagonal(vectors, operators, backend="python")
    compiled = hellmann_feynman_diagonal(vectors, operators, backend="compiled")
    error = float(np.max(np.abs(reference - compiled)))
    return {"status": "pass" if error <= 2.0e-13 else "fail", "maximum_error": error}


def validate_lam():
    q = np.arange(24, dtype=float) * (2.0 * np.pi / 24.0)
    base = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.full(24, 120.0),
        F_MHz=np.full((24, 1, 1), 900.0),
        rho=np.zeros((24, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (24, 3, 3)),
        periodic=(True,),
    )
    truth = LAMRotationSurface(
        **{**base.__dict__, "potential_MHz": 120.0 - 120.0 * np.cos(2.0 * q)}
    )
    solved = solve_lam_rotation(
        truth, j_values=(0,), lam_state_count=5, diagonalizer_backend="numpy"
    )
    energies = solved.blocks[0].energies_MHz
    observations = [
        {
            "frequency_MHz": float(energies[upper] - energies[0]),
            "uncertainty_MHz": 0.01,
            "lower": {
                "J": 0,
                "Ka": 0,
                "Kc": 0,
                "torsional_state": 0,
                "reference_index": 0,
            },
            "upper": {
                "J": 0,
                "Ka": 0,
                "Kc": 0,
                "torsional_state": upper,
                "reference_index": upper,
            },
        }
        for upper in (1, 2, 3)
    ]
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 5,
        "variables": [
            {
                "name": "V2",
                "path": "potential.cos.2",
                "initial": -80.0,
                "scale": 50.0,
                "lower": -200.0,
                "upper": 0.0,
            }
        ],
        "observations": observations,
        "options": {
            "tracking": "overlap",
            "diagonalizer_backend": "numpy",
            "assembly_backend": "compiled",
        },
    }
    result = fit_lam_assigned_spectrum(base, request).to_dict()
    recovered = float(result["variables"][0]["value"])
    error = abs(recovered + 120.0)
    return {
        "status": "pass" if result["success"] and error <= 5.0e-5 else "fail",
        "tracking": result["tracking"],
        "recovered_V2_MHz": recovered,
        "absolute_error_MHz": error,
        "rms_residual_MHz": result["metrics"]["rms_residual_MHz"],
    }


def validate_global():
    truth = {
        "main": NativeRotorParameters(10_000.0, 6_000.0, 4_000.0),
        "iso": NativeRotorParameters(9_000.0, 5_500.0, 3_700.0),
    }
    request = {
        "schema": "matrix.lock.global_spectral_fit.v1",
        "datasets": [
            {"system": name, "observations": rotor_lines(parameters, f"{name}-microwave")}
            for name, parameters in truth.items()
        ],
        "variables": [
            {
                "name": f"{system}-{axis}",
                "scale": 1000.0,
                "lower": 100.0,
                "targets": [{"system": system, "path": f"rotor.{axis}_MHz"}],
            }
            for system in truth
            for axis in ("A", "B", "C")
        ],
    }
    starts = {
        "main": (NativeRotorParameters(9800.0, 6100.0, 3900.0), SpinHyperfineModel()),
        "iso": (NativeRotorParameters(8800.0, 5600.0, 3600.0), SpinHyperfineModel()),
    }
    result = fit_global_assigned_spectra(starts, request)
    errors = [
        abs(result["systems"][system]["rotor"][f"{axis}_MHz"] - getattr(parameters, f"{axis}_MHz"))
        for system, parameters in truth.items()
        for axis in ("A", "B", "C")
    ]
    maximum = float(max(errors))
    return {
        "status": "pass" if result["success"] and maximum <= 2.0e-5 else "fail",
        "systems": result["metrics"]["system_count"],
        "rank": result["metrics"]["rank"],
        "maximum_parameter_error_MHz": maximum,
        "rms_residual_MHz": result["metrics"]["rms_residual_MHz"],
    }


def build_report():
    ho2 = fit_ho2()
    cases = {
        "ho2_literature_weighted_fit": {
            "status": "pass"
            if ho2["success"] and ho2["metrics"]["rms_residual_MHz"] < 0.04
            else "fail",
            "reference": ho2["validation"]["reference"],
            "rms_residual_MHz": ho2["metrics"]["rms_residual_MHz"],
            "rank": ho2["identifiability"]["data"]["rank"],
        },
        "compiled_hellmann_feynman_parity": validate_hf(),
        "dvr_lam_overlap_fit": validate_lam(),
        "two_isotopologue_global_fit": validate_global(),
    }
    return {
        "schema": "matrix.lock.fit_validation_suite.v1",
        "status": "pass" if all(case["status"] == "pass" for case in cases.values()) else "fail",
        "compiled_extension_available": lock_native_available(),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(args.check and report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
