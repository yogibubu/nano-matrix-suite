#!/usr/bin/env python3
"""QM-seeded two-LAM acetone refinement with a blind experimental holdout."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_rovib import LAMRotationSurface, fit_lam_assigned_spectrum, solve_lam_rotation

CM1_TO_MHZ = 29979.2458


def _inputs(directory: Path):
    return (
        json.loads((directory / "qm_seed.json").read_text()),
        json.loads((directory / "experimental_lines.json").read_text()),
    )


def _surface(seed, grid_size: int) -> LAMRotationSurface:
    if grid_size % 3:
        raise ValueError("the acetone product-symmetry grid must be divisible by three")
    q = np.arange(grid_size, dtype=float) * 2.0 * np.pi / grid_size
    shape = (grid_size, grid_size)
    torsion = seed["torsion"]
    barrier = torsion["V3_cm-1"] * CM1_TO_MHZ
    potential = 0.5 * barrier * (
        2.0 - np.cos(3.0 * q[:, None]) - np.cos(3.0 * q[None, :])
    )
    F = np.zeros(shape + (2, 2))
    F[..., 0, 0] = F[..., 1, 1] = torsion["F_MHz"]
    rho = np.zeros(shape + (3, 2))
    angle = math.radians(torsion["axis_angle_degree"])
    rho[..., 0, 0] = rho[..., 0, 1] = torsion["rho"] * math.cos(angle)
    rho[..., 1, 0] = torsion["rho"] * math.sin(angle)
    rho[..., 1, 1] = -torsion["rho"] * math.sin(angle)
    rotor = seed["rotational_MHz"]
    R = np.broadcast_to(
        np.diag([rotor["A"], rotor["B"], rotor["C"]]), shape + (3, 3)
    ).copy()
    return LAMRotationSurface(
        coordinates=(q, q),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=R,
        periodic=(True, True),
        labels=("methyl-1 torsion", "methyl-2 torsion"),
        torsional_symmetry_order=3,
        lam_symmetry_orders=(3, 3),
        metadata={"source": seed["source"], "molecule": seed["molecule"]},
    )


def _solve(surface, rows, workers: int):
    j_values = sorted({side["J"] for row in rows for side in (row["lower"], row["upper"])})
    return solve_lam_rotation(
        surface,
        j_values=j_values,
        lam_state_count=36,
        level_count=None,
        assembly_backend="compiled",
        diagonalizer_backend="scipy",
        workers=workers,
    )


def _bind(surface, data, workers: int, model_error_MHz: float):
    seed_rows = [
        {
            "lower": {"J": row["lower"]["J"]},
            "upper": {"J": row["upper"]["J"]},
        }
        for row in data["lines"]
    ]
    reference = _solve(surface, seed_rows, workers)
    observations = []
    for row in data["lines"]:
        symmetry = data["symmetry_mapping"][row["symmetry"]]
        selectors = {}
        for side in ("lower", "upper"):
            state = row[side]
            candidates = sorted(
                (
                    level
                    for level in reference.blocks[state["J"]].levels
                    if level.lam_symmetry == symmetry and level.torsional_state == 0
                ),
                key=lambda level: level.energy_MHz,
            )
            if not 1 <= state["rank"] <= len(candidates):
                raise RuntimeError(f"ERHAM rank outside LOCK block at source line {row['source_line']}")
            level = candidates[state["rank"] - 1]
            selectors[side] = {
                "J": state["J"],
                "reference_index": level.index,
                "state_id": f"{row['symmetry']}:J{state['J']}:rank{state['rank']}",
            }
        observations.append(
            {
                "label": f"ERHAM-source-line-{row['source_line']}",
                "frequency_MHz": row["frequency_MHz"],
                # This compact Hamiltonian has a model discrepancy far above the
                # laboratory uncertainty.  Keep the measurement uncertainty in
                # the source file and use an explicit model-error scale here.
                "uncertainty_MHz": model_error_MHz,
                **selectors,
            }
        )
    return reference, observations


def _vectors(result):
    return {
        J: np.kron(result.basis.vectors, np.eye(2 * J + 1)) @ block.vectors
        for J, block in result.blocks.items()
    }


def _mapping(reference, current):
    result = {}
    for J, left in _vectors(reference).items():
        right = _vectors(current)[J]
        rows, columns = linear_sum_assignment(-(np.abs(left.conj().T @ right) ** 2))
        result[J] = {int(row): int(column) for row, column in zip(rows, columns, strict=True)}
    return result


def _predict(result, rows, mapping=None):
    values = []
    for row in rows:
        energy = {}
        for side in ("lower", "upper"):
            selector = row[side]
            index = selector["reference_index"]
            if mapping is not None:
                index = mapping[selector["J"]][index]
            energy[side] = result.blocks[selector["J"]].energies_MHz[index]
        values.append(energy["upper"] - energy["lower"])
    return np.asarray(values)


def _metrics(values, rows):
    observed = np.asarray([row["frequency_MHz"] for row in rows])
    residual = values - observed
    return {
        "count": len(rows),
        "rms_residual_MHz": float(np.sqrt(np.mean(residual * residual))),
        "maximum_absolute_residual_MHz": float(np.max(np.abs(residual))),
        "mean_residual_MHz": float(np.mean(residual)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model-error-MHz", type=float, default=100.0)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="fit the general off-diagonal rotor and second two-top Fourier coupling",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--legacy-barrier-only", action="store_true",
                        help="replay the superseded historical algorithmic diagnostic")
    args = parser.parse_args()
    if not args.legacy_barrier_only:
        if args.extended or args.grid_size != 24 or args.model_error_MHz != 100.:
            parser.error("custom legacy controls require --legacy-barrier-only; use physical_fit_request.json for the corrected model")
        import importlib.util
        spec = importlib.util.spec_from_file_location("acetone_physical", Path(__file__).with_name("refine_physical.py"))
        physical = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(physical)
        physical.main(["--out", str(args.out), "--states", "600", "--workers", str(args.workers)])
        result = json.loads(args.out.read_text())
        if args.check and not result["result"]["success"]:
            raise SystemExit(1)
        return 0
    directory = Path(__file__).resolve().parent
    seed, data = _inputs(directory)
    surface = _surface(seed, args.grid_size)
    if args.model_error_MHz <= 0.0:
        raise ValueError("model-error-MHz must be positive")
    reference, observations = _bind(surface, data, args.workers, args.model_error_MHz)
    training = [row for index, row in enumerate(observations) if index % 5 != 2]
    holdout = [row for index, row in enumerate(observations) if index % 5 == 2]
    priors = seed["priors"]
    variables = [
        *[
            {
                "name": f"{axis}_scale",
                "path": f"R.{index}.{index}.scale",
                "initial": 1.0,
                "scale": 0.01,
                "lower": 0.85,
                "upper": 1.15,
                "prior": {"value": 1.0, "sigma": priors["rotational_scale_sigma"]},
            }
            for index, axis in enumerate("ABC")
        ],
        {
            "name": "V_surface_scale",
            "path": "potential.scale",
            "initial": 1.0,
            "scale": 0.05,
            "lower": 0.6,
            "upper": 1.4,
            "prior": {"value": 1.0, "sigma": priors["potential_scale_sigma"]},
        },
        {
            "name": "F_scale",
            "path": "F.scale",
            "initial": 1.0,
            "scale": 0.03,
            "lower": 0.75,
            "upper": 1.25,
            "prior": {"value": 1.0, "sigma": priors["F_scale_sigma"]},
        },
        {
            "name": "rho_scale",
            "path": "rho.scale",
            "initial": 1.0,
            "scale": 0.05,
            "lower": 0.5,
            "upper": 1.5,
            "prior": {"value": 1.0, "sigma": priors["rho_scale_sigma"]},
        },
        {
            "name": "V33_MHz",
            "path": "potential.fourier.cos,cos.3,3",
            "initial": 0.0,
            "scale": 100000.0,
            "lower": -900000.0,
            "upper": 900000.0,
            "prior": {"value": 0.0, "sigma": priors["cross_barrier_sigma_MHz"]},
        },
    ]
    if args.extended:
        # A rank screen on the training split retains D_ab.  The ac/bc terms
        # and a sine-sine V33 term have null columns for this symmetric,
        # torsional-ground-state subset and are recorded as rejected below.
        variables.append(
            {
                "name": "R_ab_offset_MHz",
                "path": "R.offset.0.1",
                "initial": 0.0,
                "scale": 20.0,
                "lower": -500.0,
                "upper": 500.0,
                "prior": {"value": 0.0, "sigma": 50.0},
            }
        )
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 36,
        "variables": variables,
        "observations": training,
        "options": {
            "workers": args.workers,
            "block_workers": 1,
            "jacobian_workers": args.workers,
            "jacobian_scheme": "analytic",
            "basis_response_states": 27,
            "tracking": "overlap",
            "loss": "soft_l1",
            "max_nfev": 40,
            "ftol": 1.0e-9,
            "xtol": 1.0e-9,
            "gtol": 1.0e-9
        },
    }
    initial_training = _predict(reference, training)
    initial_holdout = _predict(reference, holdout)
    started = time.perf_counter()
    fitted = fit_lam_assigned_spectrum(surface, request)
    elapsed = time.perf_counter() - started
    final_solution = _solve(fitted.surface, observations, args.workers)
    overlap = _mapping(reference, final_solution)
    final_training = _predict(final_solution, training, overlap)
    final_holdout = _predict(final_solution, holdout, overlap)
    report = {
        "schema": "matrix.lock.acetone_qm_blind_validation.v1",
        "molecule": data["molecule"],
        "sources": {"qm": seed["source"], "experiment": data["source"]},
        "model": {
            "coordinates": 2,
            "symmetry_orders": [3, 3],
            "symmetry_sector_count": 9,
            "fit_parameters": len(variables),
            "model_error_MHz": args.model_error_MHz,
            "model_variant": "extended" if args.extended else "compact",
            "rank_screen_rejected": (
                ["R.offset.0.2", "R.offset.1.2", "potential.fourier.sin,sin.3,3"]
                if args.extended
                else []
            ),
            "experimental_uncertainty_range_MHz": [
                min(row["experimental_uncertainty_MHz"] for row in data["lines"]),
                max(row["experimental_uncertainty_MHz"] for row in data["lines"]),
            ],
        },
        "partition": {
            "rule": "source-order index modulo 5; residue two is blind holdout",
            "training_lines": len(training),
            "holdout_lines": len(holdout),
        },
        "initial": {
            "training": _metrics(initial_training, training),
            "holdout": _metrics(initial_holdout, holdout),
        },
        "fitted": {
            "training": _metrics(final_training, training),
            "holdout": _metrics(final_holdout, holdout),
            "fit_seconds": elapsed,
            "result": fitted.to_dict(),
        },
    }
    report["accepted"] = bool(
        fitted.payload["status"] == "converged"
        and report["fitted"]["training"]["rms_residual_MHz"]
        < report["initial"]["training"]["rms_residual_MHz"]
        and report["fitted"]["holdout"]["rms_residual_MHz"]
        < report["initial"]["holdout"]["rms_residual_MHz"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "acetone QM blind: "
        f"train {report['initial']['training']['rms_residual_MHz']:.3f} -> "
        f"{report['fitted']['training']['rms_residual_MHz']:.3f} MHz; "
        f"holdout {report['initial']['holdout']['rms_residual_MHz']:.3f} -> "
        f"{report['fitted']['holdout']['rms_residual_MHz']:.3f} MHz; "
        f"accepted={report['accepted']}"
    )
    if args.check and not report["accepted"]:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
