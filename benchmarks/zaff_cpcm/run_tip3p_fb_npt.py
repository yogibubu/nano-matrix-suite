#!/usr/bin/env python3
"""Hybrid rigid-water NPT with ellipsoid volume-and-shape moves."""

from __future__ import annotations

import argparse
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
    EllipsoidCellState,
    EllipsoidMoveTuner,
    EllipsoidVolumeShapeMove,
    RigidBodyBAOABLangevin,
    RigidBodyEllipsoidalReflectingBoundary,
    RigidBodyState,
    rigid_body_restart_payload,
    rigid_body_state_from_restart,
    validate_rigid_body_restart,
)
from matrix_epoc.cpcm import ellipsoidal_cavitation_energy_and_gradient  # noqa: E402
from run_tip3p_fb_md import (  # noqa: E402
    ANGSTROM_TO_BOHR,
    HARTREE_TO_KCAL_PER_MOL,
    _atomic_json,
    _atomic_savez,
    _initialize_state,
)
from validate_tip3p_fb_md import _load_archive_frame  # noqa: E402


ATMOSPHERE_TO_HARTREE_PER_BOHR3 = 3.443966366783219e-9
AVOGADRO_PER_ANGSTROM3_TO_GRAM_PER_CM3 = 0.602214076
WATER_MOLAR_MASS_GRAM_PER_MOL = 18.01528
MILLNEWTON_PER_METER_TO_HARTREE_PER_BOHR2 = 6.42304855861641e-7


def _water_density_gram_per_cm3(water_count: int, volume_angstrom3: float) -> float:
    return (
        int(water_count)
        * WATER_MOLAR_MASS_GRAM_PER_MOL
        / (AVOGADRO_PER_ANGSTROM3_TO_GRAM_PER_CM3 * float(volume_angstrom3))
    )


def _load_initial_archive_frame(
    path: Path,
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Load either a fixed-cell MD frame or its matched variable-cell NPT frame."""

    with np.load(path, allow_pickle=False) as archive:
        if "axes_angstrom" in archive:
            return _load_archive_frame(path, frame_index)
        required = {"frames_angstrom", "axes_samples_angstrom"}
        if not required.issubset(archive.files):
            raise ValueError(
                "archive must contain fixed axes_angstrom or matched axes_samples_angstrom"
            )
        frames = np.asarray(archive["frames_angstrom"], dtype=float)
        axes_samples = np.asarray(archive["axes_samples_angstrom"], dtype=float)
        steps = (
            np.asarray(archive["sample_volume_move"], dtype=np.int64)
            if "sample_volume_move" in archive
            else None
        )
    if (
        frames.ndim != 4
        or frames.shape[2:] != (3, 3)
        or len(frames) == 0
        or axes_samples.shape != (len(frames), 3)
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(axes_samples))
        or np.any(axes_samples <= 0.0)
        or (steps is not None and steps.shape != (len(frames),))
    ):
        raise ValueError("variable-cell archive frames and axes are inconsistent")
    index = int(frame_index)
    if index < 0:
        index += len(frames)
    if not 0 <= index < len(frames):
        raise IndexError("requested frame is outside the archive")
    source_step = None if steps is None else int(steps[index])
    return frames[index].copy(), axes_samples[index].copy(), source_step


def _load_terminal_restart(
    path: Path,
) -> tuple[RigidBodyState, EllipsoidCellState] | None:
    """Restore the terminal dynamical and cell RNG state when it is available."""

    cell_required = {
        "terminal_cell_center_bohr",
        "terminal_cell_semiaxes_bohr",
        "terminal_cell_rng_json",
    }
    legacy_state = {
        "terminal_centers_bohr",
        "terminal_quaternions",
        "terminal_linear_velocities_bohr_per_atomic_time",
        "terminal_angular_momenta_atomic",
        "terminal_state_rng_json",
    }
    with np.load(path, allow_pickle=False) as archive:
        has_portable_state = {
            "terminal_state_json",
            "terminal_atomic_coordinates_bohr",
        }.issubset(archive.files)
        if not has_portable_state and legacy_state.intersection(archive.files):
            raise ValueError(
                "legacy rigid restart lacks its body-fixed topology; use "
                "--independent-continuation from a stored atomic frame"
            )
        if not has_portable_state:
            return None
        if not cell_required.issubset(archive.files):
            raise ValueError("portable NPT restart lacks its terminal cell state")
        state = rigid_body_state_from_restart(archive, prefix="terminal_")
        cell = EllipsoidCellState(
            center_bohr=np.asarray(
                archive["terminal_cell_center_bohr"],
                dtype=float,
            ),
            semiaxes_bohr=np.asarray(
                archive["terminal_cell_semiaxes_bohr"],
                dtype=float,
            ),
            rng_state=json.loads(str(archive["terminal_cell_rng_json"].item())),
        )
    return state, cell


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("initial_archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument(
        "--independent-continuation",
        action="store_true",
        help=(
            "reuse the selected terminal geometry and cell, but draw new "
            "momenta and RNG streams from --seed"
        ),
    )
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--pressure-atm", type=float, default=1.0)
    parser.add_argument(
        "--surface-tension-millinewton-per-meter",
        type=float,
        default=71.97,
    )
    parser.add_argument("--target-density-gram-per-cm3", type=float, default=0.9970)
    parser.add_argument(
        "--density-restraint-kcal-per-mol",
        type=float,
        default=10000.0,
        help="force constant for 1/2*k*(rho/rho_exp-1)^2",
    )
    parser.add_argument("--time-step-fs", type=float, default=1.0)
    parser.add_argument("--friction-per-fs", type=float, default=0.001)
    parser.add_argument("--steps-per-volume-move", type=int, default=10)
    parser.add_argument("--equilibration-volume-moves", type=int, default=20)
    parser.add_argument("--production-volume-moves", type=int, default=100)
    parser.add_argument("--sample-every-volume-moves", type=int, default=1)
    parser.add_argument("--scalar-every-volume-moves", type=int, default=1)
    parser.add_argument("--maximum-log-volume-step", type=float, default=0.002)
    parser.add_argument("--maximum-log-shape-step", type=float, default=0.002)
    parser.add_argument("--shape-move-probability", type=float, default=0.5)
    parser.add_argument(
        "--adapt-cell-steps",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--target-volume-acceptance", type=float, default=0.44)
    parser.add_argument("--target-shape-acceptance", type=float, default=0.35)
    parser.add_argument("--maximum-degree", type=int, default=3)
    parser.add_argument("--fmm-precision", type=float, default=1.0e-9)
    parser.add_argument("--fmm-minimum-sites", type=int, default=256)
    parser.add_argument("--allow-direct-large-system", action="store_true")
    parser.add_argument("--seed", type=int, default=936001)
    args = parser.parse_args()
    if (
        args.temperature <= 0.0
        or args.pressure_atm < 0.0
        or args.surface_tension_millinewton_per_meter < 0.0
        or args.target_density_gram_per_cm3 <= 0.0
        or args.density_restraint_kcal_per_mol < 0.0
        or args.time_step_fs <= 0.0
        or args.friction_per_fs < 0.0
        or min(
            args.steps_per_volume_move,
            args.production_volume_moves,
            args.sample_every_volume_moves,
            args.scalar_every_volume_moves,
        )
        < 1
        or args.equilibration_volume_moves < 0
        or args.sample_every_volume_moves > args.production_volume_moves
        or args.scalar_every_volume_moves > args.production_volume_moves
        or args.maximum_log_volume_step <= 0.0
        or args.maximum_log_shape_step < 0.0
        or not 0.0 <= args.shape_move_probability <= 1.0
        or not 0.0 < args.target_volume_acceptance < 1.0
        or not 0.0 < args.target_shape_acceptance < 1.0
    ):
        parser.error("NPT controls are invalid")

    waters, axes_angstrom, source_step = _load_initial_archive_frame(
        args.initial_archive,
        args.frame_index,
    )
    state = _initialize_state(waters, args.temperature, args.seed)
    terminal_restart = (
        _load_terminal_restart(args.initial_archive)
        if args.frame_index == -1 and not args.independent_continuation
        else None
    )

    def evaluator_factory(axes_bohr: np.ndarray) -> Tip3pFbMifuneEvaluator:
        return Tip3pFbMifuneEvaluator(
            len(waters),
            np.asarray(axes_bohr) / ANGSTROM_TO_BOHR,
            maximum_degree=args.maximum_degree,
            fmm_precision=args.fmm_precision,
            fmm_minimum_sites=args.fmm_minimum_sites,
            require_fmm_for_large_systems=not args.allow_direct_large_system,
        )

    if terminal_restart is None:
        cell = EllipsoidCellState.from_axes(
            axes_angstrom * ANGSTROM_TO_BOHR,
            seed=args.seed + 1,
        )
    else:
        state, cell = terminal_restart
    evaluator = evaluator_factory(cell.semiaxes_bohr)
    if terminal_restart is not None:
        state = validate_rigid_body_restart(state, evaluator)
    volume_move = EllipsoidVolumeShapeMove(
        temperature_kelvin=args.temperature,
        external_pressure_hartree_per_bohr3=(
            args.pressure_atm * ATMOSPHERE_TO_HARTREE_PER_BOHR3
        ),
        maximum_log_volume_step=args.maximum_log_volume_step,
        maximum_log_shape_step=args.maximum_log_shape_step,
        shape_move_probability=args.shape_move_probability,
    )
    tuner = EllipsoidMoveTuner(
        maximum_log_volume_step=volume_move.maximum_log_volume_step,
        maximum_log_shape_step=volume_move.maximum_log_shape_step,
        target_volume_acceptance=args.target_volume_acceptance,
        target_shape_acceptance=args.target_shape_acceptance,
    )
    surface_tension = (
        args.surface_tension_millinewton_per_meter * MILLNEWTON_PER_METER_TO_HARTREE_PER_BOHR2
    )

    def cell_energy_hartree(active_axes_bohr: np.ndarray) -> float:
        result = ellipsoidal_cavitation_energy_and_gradient(
            active_axes_bohr,
            surface_tension_hartree_per_bohr2=surface_tension,
            pressure_hartree_per_bohr3=0.0,
            solvent_molecule_count=len(waters),
            solvent_molar_mass_gram_per_mol=WATER_MOLAR_MASS_GRAM_PER_MOL,
            target_density_gram_per_cm3=args.target_density_gram_per_cm3,
            density_restraint_hartree=(
                args.density_restraint_kcal_per_mol / HARTREE_TO_KCAL_PER_MOL
            ),
        )
        return result.energy_hartree

    def propagator_for(active_cell: EllipsoidCellState):
        return RigidBodyBAOABLangevin.from_femtoseconds(
            args.time_step_fs,
            args.temperature,
            args.friction_per_fs,
            args.friction_per_fs,
            initial_seed=args.seed,
            reflecting_boundary=RigidBodyEllipsoidalReflectingBoundary(
                active_cell.center_bohr,
                active_cell.semiaxes_bohr,
                np.eye(3),
            ),
        )

    propagator = propagator_for(cell)
    progress_path = args.output.with_suffix(".progress.json")
    total_moves = args.equilibration_volume_moves + args.production_volume_moves
    frames = []
    frame_axes_samples = []
    frame_volume_samples = []
    frame_density_samples = []
    frame_energy_samples = []
    frame_temperature_samples = []
    frame_move_indices = []
    scalar_axes_samples = []
    scalar_volume_samples = []
    scalar_density_samples = []
    scalar_energy_samples = []
    scalar_temperature_samples = []
    scalar_move_indices = []
    reports = []
    wall_collisions = 0
    start = time.perf_counter()
    for move_index in range(1, total_moves + 1):
        diagnostics = None
        for _ in range(args.steps_per_volume_move):
            state, diagnostics = propagator.step(state, evaluator)
        assert diagnostics is not None
        previous_evaluator = evaluator
        proposal_volume_step = volume_move.maximum_log_volume_step
        proposal_shape_step = volume_move.maximum_log_shape_step
        state, cell, evaluator, report = volume_move.attempt(
            state,
            cell,
            evaluator,
            evaluator_factory,
            cell_energy_hartree=cell_energy_hartree,
        )
        reports.append(
            {
                "move": move_index,
                "move_kind": report.move_kind,
                "accepted": report.accepted,
                "log_volume_change": report.log_volume_change,
                "log_shape_change": report.log_shape_change.tolist(),
                "log_axis_change": report.log_axis_change.tolist(),
                "log_acceptance_ratio": report.log_acceptance_ratio,
                "rejection_reason": report.rejection_reason,
                "old_surface_energy_hartree": report.old_cell_energy_hartree,
                "new_surface_energy_hartree": report.new_cell_energy_hartree,
                "maximum_log_volume_step": proposal_volume_step,
                "maximum_log_shape_step": proposal_shape_step,
            }
        )
        if args.adapt_cell_steps and move_index <= args.equilibration_volume_moves:
            tuner = tuner.update(report)
            volume_move = tuner.apply(volume_move)
        if evaluator is not previous_evaluator:
            wall_collisions += propagator.reflecting_boundary.collision_count
            propagator = propagator_for(cell)

        production_move = move_index - args.equilibration_volume_moves
        volume_angstrom3 = cell.volume_bohr3 / ANGSTROM_TO_BOHR**3
        density_gram_per_cm3 = _water_density_gram_per_cm3(
            len(waters),
            volume_angstrom3,
        )
        energy_kcal_per_mol = (
            float(state.energy_hartree) * HARTREE_TO_KCAL_PER_MOL
        )
        temperature_kelvin = diagnostics.instantaneous_temperature_kelvin
        if (
            production_move > 0
            and production_move % args.scalar_every_volume_moves == 0
        ):
            scalar_axes_samples.append(cell.semiaxes_bohr / ANGSTROM_TO_BOHR)
            scalar_volume_samples.append(volume_angstrom3)
            scalar_density_samples.append(density_gram_per_cm3)
            scalar_energy_samples.append(energy_kcal_per_mol)
            scalar_temperature_samples.append(temperature_kelvin)
            scalar_move_indices.append(move_index)
        if production_move > 0 and production_move % args.sample_every_volume_moves == 0:
            frames.append(
                state.atomic_coordinates_bohr().reshape(len(waters), 3, 3) / ANGSTROM_TO_BOHR
            )
            frame_axes_samples.append(cell.semiaxes_bohr / ANGSTROM_TO_BOHR)
            frame_volume_samples.append(volume_angstrom3)
            frame_density_samples.append(density_gram_per_cm3)
            frame_energy_samples.append(energy_kcal_per_mol)
            frame_temperature_samples.append(temperature_kelvin)
            frame_move_indices.append(move_index)
        payload = {
            "event": "complete" if move_index == total_moves else "progress",
            "ensemble": "NPT_HYBRID_FLEXIBLE_ELLIPSOID",
            "completed_volume_moves": move_index,
            "total_volume_moves": total_moves,
            "completed_md_steps": state.step,
            "axes_angstrom": (cell.semiaxes_bohr / ANGSTROM_TO_BOHR).tolist(),
            "volume_angstrom3": volume_angstrom3,
            "acceptance_fraction": cell.acceptance_fraction,
            "last_move_accepted": report.accepted,
            "last_move_kind": report.move_kind,
            "maximum_log_volume_step": volume_move.maximum_log_volume_step,
            "maximum_log_shape_step": volume_move.maximum_log_shape_step,
            "adaptation_active": bool(
                args.adapt_cell_steps
                and move_index <= args.equilibration_volume_moves
            ),
            "temperature_kelvin": temperature_kelvin,
            "elapsed_seconds": time.perf_counter() - start,
        }
        _atomic_json(progress_path, payload)
        print(json.dumps(payload, sort_keys=True), flush=True)

    wall_collisions += propagator.reflecting_boundary.collision_count
    scalar_volume_array = np.asarray(scalar_volume_samples)
    scalar_density_array = np.asarray(scalar_density_samples)
    configuration = {
        "source_archive": str(args.initial_archive.resolve()),
        "source_frame_index": args.frame_index,
        "source_sample_step": source_step,
        "continuation_mode": (
            "independent"
            if args.independent_continuation
            else "exact_when_available"
        ),
        "water_count": len(waters),
        "temperature_kelvin": args.temperature,
        "pressure_atm": args.pressure_atm,
        "surface_tension_millinewton_per_meter": (args.surface_tension_millinewton_per_meter),
        "target_density_gram_per_cm3": args.target_density_gram_per_cm3,
        "density_restraint_kcal_per_mol": args.density_restraint_kcal_per_mol,
        "cell_energy": "pV + gamma*A_exact + 1/2*k_rho*(rho/rho_exp-1)^2",
        "time_step_femtosecond": args.time_step_fs,
        "friction_per_femtosecond": args.friction_per_fs,
        "steps_per_volume_move": args.steps_per_volume_move,
        "equilibration_volume_moves": args.equilibration_volume_moves,
        "production_volume_moves": args.production_volume_moves,
        "coordinate_sample_every_volume_moves": args.sample_every_volume_moves,
        "scalar_sample_every_volume_moves": args.scalar_every_volume_moves,
        "initial_maximum_log_volume_step": args.maximum_log_volume_step,
        "initial_maximum_log_shape_step": args.maximum_log_shape_step,
        "production_maximum_log_volume_step": (
            volume_move.maximum_log_volume_step
        ),
        "production_maximum_log_shape_step": (
            volume_move.maximum_log_shape_step
        ),
        "shape_move_probability": args.shape_move_probability,
        "adapt_cell_steps_during_equilibration": args.adapt_cell_steps,
        "target_volume_acceptance": args.target_volume_acceptance,
        "target_shape_acceptance": args.target_shape_acceptance,
        "seed": args.seed,
    }
    summary = {
        "schema": "matrix.mifune.tip3p_fb_npt_summary.v3",
        "configuration": configuration,
        "accepted_volume_moves": cell.accepted_moves,
        "attempted_volume_moves": cell.attempted_moves,
        "acceptance_fraction": cell.acceptance_fraction,
        "move_kind_counts": {
            kind: sum(report["move_kind"] == kind for report in reports)
            for kind in ("volume", "shape", "coupled")
        },
        "move_kind_acceptance": {
            kind: (
                sum(
                    report["accepted"]
                    for report in reports
                    if report["move_kind"] == kind
                )
                / sum(report["move_kind"] == kind for report in reports)
                if any(report["move_kind"] == kind for report in reports)
                else None
            )
            for kind in ("volume", "shape", "coupled")
        },
        "equilibration_tuner": tuner.to_dict(),
        "mean_volume_angstrom3": float(np.mean(scalar_volume_array)),
        "volume_standard_deviation_angstrom3": float(
            np.std(scalar_volume_array)
        ),
        "mean_density_gram_per_cm3": float(np.mean(scalar_density_array)),
        "density_standard_deviation_gram_per_cm3": float(
            np.std(scalar_density_array)
        ),
        "final_axes_angstrom": (cell.semiaxes_bohr / ANGSTROM_TO_BOHR).tolist(),
        "wall_collisions": wall_collisions,
        "elapsed_seconds": time.perf_counter() - start,
        "moves": reports,
    }
    _atomic_json(args.output.with_suffix(".summary.json"), summary)
    _atomic_savez(
        args.output,
        frames_angstrom=np.asarray(frames),
        axes_samples_angstrom=np.asarray(frame_axes_samples),
        volume_angstrom3=np.asarray(frame_volume_samples),
        density_gram_per_cm3=np.asarray(frame_density_samples),
        sample_energy_kcal_per_mol=np.asarray(frame_energy_samples),
        sample_temperature_kelvin=np.asarray(frame_temperature_samples),
        sample_volume_move=np.asarray(frame_move_indices, dtype=np.int64),
        scalar_axes_samples_angstrom=np.asarray(scalar_axes_samples),
        scalar_volume_angstrom3=scalar_volume_array,
        scalar_density_gram_per_cm3=scalar_density_array,
        scalar_energy_kcal_per_mol=np.asarray(scalar_energy_samples),
        scalar_temperature_kelvin=np.asarray(scalar_temperature_samples),
        scalar_volume_move=np.asarray(scalar_move_indices, dtype=np.int64),
        final_axes_angstrom=cell.semiaxes_bohr / ANGSTROM_TO_BOHR,
        configuration_json=json.dumps(configuration, sort_keys=True),
        summary_json=json.dumps(summary, sort_keys=True),
        sampler="MIFUNE_RIGID_BAOAB_PLUS_ELLIPSOID_METROPOLIS",
        ensemble="NPT_HYBRID_FLEXIBLE_ELLIPSOID",
        terminal_centers_bohr=state.centers_bohr,
        terminal_quaternions=state.quaternions,
        terminal_linear_velocities_bohr_per_atomic_time=(
            state.linear_velocities_bohr_per_atomic_time
        ),
        terminal_angular_momenta_atomic=state.angular_momenta_atomic,
        terminal_state_rng_json=json.dumps(state.rng_state, sort_keys=True),
        **rigid_body_restart_payload(state, prefix="terminal_"),
        terminal_cell_center_bohr=cell.center_bohr,
        terminal_cell_semiaxes_bohr=cell.semiaxes_bohr,
        terminal_cell_rng_json=json.dumps(cell.rng_state, sort_keys=True),
        terminal_cell_tuner_json=json.dumps(tuner.to_dict(), sort_keys=True),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
