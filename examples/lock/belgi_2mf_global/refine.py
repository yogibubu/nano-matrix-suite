#!/usr/bin/env python3
"""Refine the 21 varied BELGI-Cs parameters and validate persistent states."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from matrix_rovib import (
    LAMLevelSelector,
    RAMOneTopParameters,
    assign_lam_reference_states,
    fit_lam_assigned_spectrum,
    ram_one_top_surface,
    solve_lam_rotation,
    solve_transition_term_values,
)


CM1_TO_MHZ = 29_979.2458


def _rows(path: Path, j_max: int) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if max(int(row["J_upper"]), int(row["J_lower"])) <= j_max
        ]


def _quantum(row: dict[str, str], side: str) -> tuple[int, str, int, int, int]:
    return (
        int(row[f"J_{side}"]),
        "A" if row["symmetry"] == "A" else "E+",
        int(row["vt"]),
        int(row[f"Ka_{side}"]),
        int(row[f"Kc_{side}"]),
    )


def _state_id(row: dict[str, str], side: str) -> str:
    J, symmetry, vt, Ka, Kc = _quantum(row, side)
    return f"J={J};sym={symmetry};vt={vt};Ka={Ka};Kc={Kc}"


def _network(rows):
    transitions, anchors, metadata = [], {}, {}
    for row in rows:
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        belgi = float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"])
        transitions.append(
            {
                "lower_id": lower_id,
                "upper_id": upper_id,
                "frequency_MHz": belgi,
                "uncertainty_MHz": 0.001,
            }
        )
        anchors.setdefault(
            lower_id,
            {
                "state_id": lower_id,
                "energy_MHz": float(row["lower_energy_cm-1"]) * CM1_TO_MHZ,
                "uncertainty_MHz": CM1_TO_MHZ * 1.0e-4,
            },
        )
        metadata[lower_id] = _quantum(row, "lower")
        metadata[upper_id] = _quantum(row, "upper")
    return solve_transition_term_values(transitions, anchors.values()), metadata


def _selector(state_id, network, metadata):
    J, symmetry, vt, Ka, Kc = metadata[state_id]
    return {
        "J": J,
        "Ka": Ka,
        "Kc": Kc,
        "torsional_state": vt,
        "lam_symmetry": symmetry,
        "state_id": state_id,
        "reference_energy_MHz": network.energies_MHz[state_id],
    }


def _variables():
    additive = [
        ("A_delta_MHz", "R.offset.0.0", 0.01),
        ("B_delta_MHz", "R.offset.1.1", 0.01),
        ("C_delta_MHz", "R.offset.2.2", 0.01),
        ("D_ab_delta_MHz", "R.offset.0.1", 0.01),
        ("V3_cos_delta_MHz", "potential.cos.3", 0.1),
        ("V6_cos_delta_MHz", "potential.cos.6", 0.1),
        ("k5_delta_MHz", "R.one_minus_cos.3.0.0", 0.01),
        ("Fv_delta_MHz", "R.one_minus_cos.3.isotropic", 0.01),
        ("c2_delta_MHz", "R.one_minus_cos.3.b_minus_c", 0.01),
        ("Nv_delta_MHz", "R.one_minus_cos.6.isotropic", 0.01),
    ]
    scaled = [
        ("Delta_J_scale", "quartic.0.scale", 0.01),
        ("Delta_JK_scale", "quartic.1.scale", 0.01),
        ("Delta_K_scale", "quartic.2.scale", 0.01),
        ("delta_J_scale", "quartic.3.scale", 0.01),
        ("delta_K_scale", "quartic.4.scale", 0.01),
        ("rho_scale", "rho.scale", 0.001),
        ("Delta_ab_scale", "p2R.0.0.1.scale", 0.01),
        ("Lv_scale", "pJ3.0.0.scale", 0.01),
        ("Gv_scale", "p2R.0.isotropic.scale", 0.01),
        ("k4_scale", "lam_p4.0.scale", 0.01),
        ("HK_scale", "sextic.3.scale", 0.01),
    ]
    return [
        {"name": name, "path": path, "initial": 0.0, "scale": scale}
        for name, path, scale in additive
    ] + [
        {"name": name, "path": path, "initial": 1.0, "scale": scale} for name, path, scale in scaled
    ]


def _ram_parameter_table(parameters, variables):
    values = {item["name"]: item["value"] for item in variables}
    table = dict(parameters)
    for name in ("A", "B", "C", "D_ab", "k5", "Fv", "c2", "Nv"):
        table[name] += values[f"{name}_delta_MHz"] / CM1_TO_MHZ
    table["V3"] -= 2.0 * values["V3_cos_delta_MHz"] / CM1_TO_MHZ
    table["V6"] -= 2.0 * values["V6_cos_delta_MHz"] / CM1_TO_MHZ
    for name in (
        "Delta_J",
        "Delta_JK",
        "Delta_K",
        "delta_J",
        "delta_K",
        "rho",
        "Delta_ab",
        "Lv",
        "Gv",
        "k4",
        "HK",
    ):
        table[name] *= values[f"{name}_scale"]
    return table


def _validation(surface, rows, *, lam_states, workers):
    network, metadata = _network(rows)
    j_values = sorted({int(row[key]) for row in rows for key in ("J_upper", "J_lower")})
    solution = solve_lam_rotation(
        surface,
        j_values=j_values,
        lam_state_count=lam_states,
        diagonalizer_backend="scipy",
        workers=workers,
    )
    selectors = tuple(
        LAMLevelSelector.from_dict(_selector(state_id, network, metadata))
        for state_id in sorted(metadata)
    )
    resolved, assignments = assign_lam_reference_states(solution, selectors)
    indices = {item.state_id: item.reference_index for item in resolved}
    residuals = []
    for row in rows:
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        predicted = (
            solution.blocks[int(row["J_upper"])].energies_MHz[indices[upper_id]]
            - solution.blocks[int(row["J_lower"])].energies_MHz[indices[lower_id]]
        )
        belgi = float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"])
        residuals.append(float(predicted - belgi))
    residuals = np.asarray(residuals)
    return {
        "line_count": len(residuals),
        "state_count": len(assignments),
        "rms_MHz": float(np.sqrt(np.mean(residuals * residuals))),
        "maximum_absolute_MHz": float(np.max(np.abs(residuals))),
        "median_absolute_MHz": float(np.median(np.abs(residuals))),
        "percentile_90_absolute_MHz": float(np.quantile(np.abs(residuals), 0.90)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-j-max", type=int, default=20)
    parser.add_argument("--validation-j-max", type=int, default=30)
    parser.add_argument("--grid-size", type=int, default=96)
    parser.add_argument("--lam-states", type=int, default=21)
    parser.add_argument("--max-nfev", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.fit_j_max > args.validation_j_max or args.max_nfev < 1 or args.workers < 1:
        raise ValueError(
            "require fit-j-max <= validation-j-max and positive worker/evaluation counts"
        )

    directory = Path(__file__).resolve().parent
    reference = json.loads((directory / "belgi_s1.json").read_text(encoding="utf-8"))
    parameters = RAMOneTopParameters.from_cm1(**reference["parameters"])
    surface = ram_one_top_surface(parameters, grid_size=args.grid_size)
    fit_rows = _rows(directory / "lines.csv.gz", args.fit_j_max)
    network, metadata = _network(fit_rows)
    observations = [
        {
            "label": f"S3-{row['source_line']}",
            "frequency_MHz": float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"]),
            "uncertainty_MHz": reference["fit"]["total_standard_deviation_kHz"] / 1000.0,
            "lower": _selector(_state_id(row, "lower"), network, metadata),
            "upper": _selector(_state_id(row, "upper"), network, metadata),
        }
        for row in fit_rows
    ]
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": args.lam_states,
        "variables": _variables(),
        "observations": observations,
        "options": {
            "tracking": "overlap",
            "diagonalizer_backend": "scipy",
            "assembly_backend": "compiled",
            "workers": args.workers,
            "jacobian_workers": args.workers,
            "block_workers": 1,
            "max_nfev": args.max_nfev,
            "ftol": 1.0e-9,
            "xtol": 1.0e-9,
            "gtol": 1.0e-9,
        },
    }
    fitted = fit_lam_assigned_spectrum(surface, request)
    validation_rows = _rows(directory / "lines.csv.gz", args.validation_j_max)
    validation = _validation(
        fitted.surface, validation_rows, lam_states=args.lam_states, workers=args.workers
    )
    training_count = fitted.payload["metrics"]["observation_count"]
    extrapolation_count = validation["line_count"] - training_count
    if extrapolation_count > 0:
        total_square_sum = validation["line_count"] * validation["rms_MHz"] ** 2
        training_square_sum = training_count * fitted.payload["metrics"]["rms_residual_MHz"] ** 2
        validation["extrapolation_above_fit_j"] = {
            "line_count": extrapolation_count,
            "rms_MHz": float(
                np.sqrt(max(0.0, total_square_sum - training_square_sum) / extrapolation_count)
            ),
        }
    threshold = reference["fit"]["total_standard_deviation_kHz"] / 1000.0
    payload = {
        "schema": "matrix.lock.belgi_refit_report.v1",
        "molecule": reference["molecule"],
        "source": reference["source"],
        "configuration": {
            "fit_j_max": args.fit_j_max,
            "validation_j_max": args.validation_j_max,
            "grid_size": args.grid_size,
            "lam_states": args.lam_states,
            "workers": args.workers,
            "max_nfev": args.max_nfev,
        },
        "fit": fitted.to_dict(),
        "fitted_ram_parameters_cm-1": _ram_parameter_table(
            reference["parameters"], fitted.payload["variables"]
        ),
        "validation": validation,
        "acceptance": {
            "full_numerical_rank": fitted.payload["metrics"]["rank"] == 21,
            "training_rms_below_10_kHz": fitted.payload["metrics"]["rms_residual_MHz"] < 0.01,
            "validation_better_than_published_fit": validation["rms_MHz"] < threshold,
            "optimizer_converged": fitted.payload["status"] == "converged",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"BELGI refit: training RMS={fitted.payload['metrics']['rms_residual_MHz']:.6f} "
        f"MHz, validation RMS={validation['rms_MHz']:.6f} MHz, "
        f"rank={fitted.payload['metrics']['rank']}/21, "
        f"optimizer={fitted.payload['status']}"
    )
    accepted = all(
        payload["acceptance"][key]
        for key in (
            "full_numerical_rank",
            "training_rms_below_10_kHz",
            "validation_better_than_published_fit",
        )
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
