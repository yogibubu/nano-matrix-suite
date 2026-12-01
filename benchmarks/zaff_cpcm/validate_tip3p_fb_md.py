#!/usr/bin/env python3
"""Validate rigid TIP3P-FB integration from an equilibrated MD archive."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from matrix_architect import Tip3pFbMifuneEvaluator  # noqa: E402
from matrix_mifune import (  # noqa: E402
    FEMTOSECOND_TO_ATOMIC_TIME,
    KB_HARTREE_PER_KELVIN,
    RigidBodyBAOABLangevin,
    RigidBodyEllipsoidalReflectingBoundary,
    RigidBodyVelocityVerlet,
    analyze_energy_conservation,
)
from run_tip3p_fb_md import (  # noqa: E402
    ANGSTROM_TO_BOHR,
    HARTREE_TO_KCAL_PER_MOL,
    _atomic_json,
    _initialize_state,
)


def _load_archive_frame(
    path: Path,
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Return one equilibrated O-H-H water frame, axes and its source step."""

    with np.load(path, allow_pickle=False) as archive:
        if "frames_angstrom" not in archive or "axes_angstrom" not in archive:
            raise ValueError("archive must contain frames_angstrom and axes_angstrom")
        frames = np.asarray(archive["frames_angstrom"], dtype=float)
        axes = np.asarray(archive["axes_angstrom"], dtype=float)
        steps = (
            np.asarray(archive["sample_steps"], dtype=np.int64)
            if "sample_steps" in archive
            else None
        )
    if (
        frames.ndim != 4
        or frames.shape[2:] != (3, 3)
        or len(frames) == 0
        or np.any(~np.isfinite(frames))
    ):
        raise ValueError("frames must have shape (samples, waters, 3, 3)")
    if axes.shape != (3,) or np.any(~np.isfinite(axes)) or np.any(axes <= 0.0):
        raise ValueError("archive ellipsoid axes must be finite and positive")
    index = int(frame_index)
    if index < 0:
        index += len(frames)
    if not 0 <= index < len(frames):
        raise IndexError("requested frame is outside the archive")
    source_step = None if steps is None else int(steps[index])
    return frames[index].copy(), axes.copy(), source_step


def _temperature_components(
    translational_hartree: np.ndarray,
    rotational_hartree: np.ndarray,
    water_count: int,
) -> tuple[float, float]:
    degrees = 3 * int(water_count)
    return (
        float(np.mean(2.0 * translational_hartree / (degrees * KB_HARTREE_PER_KELVIN))),
        float(np.mean(2.0 * rotational_hartree / (degrees * KB_HARTREE_PER_KELVIN))),
    )


def _reversibility_audit(
    state,
    propagator: RigidBodyVelocityVerlet,
    evaluator: Tip3pFbMifuneEvaluator,
    steps: int,
) -> dict[str, float | int]:
    initial_coordinates = state.atomic_coordinates_bohr()
    initial_velocities = state.linear_velocities_bohr_per_atomic_time.copy()
    initial_momenta = state.angular_momenta_atomic.copy()
    trial = state
    for _ in range(int(steps)):
        trial, _diagnostics = propagator.step(trial, evaluator)
    trial = replace(
        trial,
        linear_velocities_bohr_per_atomic_time=(
            -trial.linear_velocities_bohr_per_atomic_time
        ),
        angular_momenta_atomic=-trial.angular_momenta_atomic,
    )
    for _ in range(int(steps)):
        trial, _diagnostics = propagator.step(trial, evaluator)
    coordinate_error = (
        trial.atomic_coordinates_bohr() - initial_coordinates
    ) / ANGSTROM_TO_BOHR
    velocity_error = (
        trial.linear_velocities_bohr_per_atomic_time + initial_velocities
    )
    momentum_error = trial.angular_momenta_atomic + initial_momenta
    return {
        "steps_each_direction": int(steps),
        "coordinate_rms_angstrom": float(np.sqrt(np.mean(coordinate_error**2))),
        "coordinate_maximum_angstrom": float(np.max(np.abs(coordinate_error))),
        "linear_velocity_rms_atomic": float(np.sqrt(np.mean(velocity_error**2))),
        "angular_momentum_rms_atomic": float(np.sqrt(np.mean(momentum_error**2))),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("initial_archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--ensemble", choices=("nve", "nvt"), default="nve")
    parser.add_argument("--time-step-fs", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--sample-every-steps", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--friction-per-fs", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=926001)
    parser.add_argument("--reversibility-steps", type=int, default=10)
    parser.add_argument("--maximum-degree", type=int, default=3)
    parser.add_argument("--fmm-precision", type=float, default=1.0e-9)
    parser.add_argument("--fmm-minimum-sites", type=int, default=256)
    parser.add_argument("--allow-direct-large-system", action="store_true")
    args = parser.parse_args()
    if (
        args.time_step_fs <= 0.0
        or args.steps < 2
        or args.sample_every_steps < 1
        or args.temperature <= 0.0
        or args.friction_per_fs < 0.0
        or args.reversibility_steps < 0
    ):
        parser.error("integration controls are invalid")

    waters, axes, source_step = _load_archive_frame(
        args.initial_archive,
        args.frame_index,
    )
    state = _initialize_state(waters, args.temperature, args.seed)
    evaluator_start = time.perf_counter()
    evaluator = Tip3pFbMifuneEvaluator(
        len(waters),
        axes,
        maximum_degree=args.maximum_degree,
        fmm_precision=args.fmm_precision,
        fmm_minimum_sites=args.fmm_minimum_sites,
        require_fmm_for_large_systems=not args.allow_direct_large_system,
    )
    compile_seconds = time.perf_counter() - evaluator_start
    boundary = RigidBodyEllipsoidalReflectingBoundary(
        np.zeros(3),
        axes * ANGSTROM_TO_BOHR,
        np.eye(3),
    )
    if args.ensemble == "nve":
        propagator = RigidBodyVelocityVerlet(
            args.time_step_fs * FEMTOSECOND_TO_ATOMIC_TIME,
            reflecting_boundary=boundary,
        )
    else:
        propagator = RigidBodyBAOABLangevin.from_femtoseconds(
            args.time_step_fs,
            args.temperature,
            args.friction_per_fs,
            args.friction_per_fs,
            initial_seed=args.seed,
            reflecting_boundary=boundary,
        )

    diagnostics = []
    start = time.perf_counter()
    for _ in range(args.steps):
        state, record = propagator.step(state, evaluator)
        if state.step % args.sample_every_steps == 0:
            diagnostics.append(record)
    elapsed_seconds = time.perf_counter() - start
    if len(diagnostics) < 2:
        raise ValueError("sampling controls must retain at least two records")

    potential = np.asarray(
        [record.potential_energy_hartree for record in diagnostics]
    )
    total = np.asarray([record.total_energy_hartree for record in diagnostics])
    temperature = np.asarray(
        [record.instantaneous_temperature_kelvin for record in diagnostics]
    )
    translational = np.asarray(
        [record.translational_kinetic_energy_hartree for record in diagnostics]
    )
    rotational = np.asarray(
        [record.rotational_kinetic_energy_hartree for record in diagnostics]
    )
    translation_temperature, rotation_temperature = _temperature_components(
        translational,
        rotational,
        len(waters),
    )
    payload: dict[str, object] = {
        "schema": "matrix.mifune.tip3p_fb_md_validation.v1",
        "configuration": {
            "archive": str(args.initial_archive.resolve()),
            "frame_index": args.frame_index,
            "source_sample_step": source_step,
            "water_count": len(waters),
            "axes_angstrom": axes.tolist(),
            "ensemble": args.ensemble.upper(),
            "time_step_femtosecond": args.time_step_fs,
            "steps": args.steps,
            "sample_every_steps": args.sample_every_steps,
            "temperature_kelvin": args.temperature,
            "friction_per_femtosecond": args.friction_per_fs,
            "seed": args.seed,
        },
        "backend": {
            "electrostatics": evaluator.electrostatics.selected_backend,
            "evaluator_compile_seconds": compile_seconds,
            "elapsed_seconds": elapsed_seconds,
            "force_evaluations": evaluator.evaluation_count,
            "wall_collisions": boundary.collision_count,
        },
        "statistics": {
            "sample_count": len(diagnostics),
            "temperature_mean_kelvin": float(np.mean(temperature)),
            "temperature_standard_deviation_kelvin": float(np.std(temperature)),
            "translational_temperature_mean_kelvin": translation_temperature,
            "rotational_temperature_mean_kelvin": rotation_temperature,
            "potential_energy_mean_kcal_per_mol_per_water": float(
                np.mean(potential) * HARTREE_TO_KCAL_PER_MOL / len(waters)
            ),
            "total_energy_mean_kcal_per_mol_per_water": float(
                np.mean(total) * HARTREE_TO_KCAL_PER_MOL / len(waters)
            ),
        },
    }
    if args.ensemble == "nve":
        conservation = analyze_energy_conservation(diagnostics)
        report = asdict(conservation)
        report["rms_fluctuation_kcal_per_mol_per_water"] = (
            conservation.rms_fluctuation_hartree
            * HARTREE_TO_KCAL_PER_MOL
            / len(waters)
        )
        report["maximum_deviation_kcal_per_mol_per_water"] = (
            conservation.maximum_deviation_hartree
            * HARTREE_TO_KCAL_PER_MOL
            / len(waters)
        )
        report["endpoint_drift_kcal_per_mol_per_water"] = (
            conservation.endpoint_drift_hartree
            * HARTREE_TO_KCAL_PER_MOL
            / len(waters)
        )
        payload["energy_conservation"] = report
        if args.reversibility_steps:
            audit_state = _initialize_state(waters, args.temperature, args.seed)
            audit_boundary = RigidBodyEllipsoidalReflectingBoundary(
                np.zeros(3),
                axes * ANGSTROM_TO_BOHR,
                np.eye(3),
            )
            audit_propagator = RigidBodyVelocityVerlet(
                args.time_step_fs * FEMTOSECOND_TO_ATOMIC_TIME,
                reflecting_boundary=audit_boundary,
            )
            payload["reversibility"] = _reversibility_audit(
                audit_state,
                audit_propagator,
                evaluator,
                args.reversibility_steps,
            )

    _atomic_json(args.output, payload)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
