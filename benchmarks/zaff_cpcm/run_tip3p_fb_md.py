#!/usr/bin/env python3
"""Rigid-water MIFUNE NVT benchmark using the MC-equilibrated finite droplet."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_architect import (  # noqa: E402
    Tip3pFbMifuneEvaluator,
    tip3p_fb_parameters,
)
from matrix_mifune import (  # noqa: E402
    AMU_TO_ELECTRON_MASS,
    KB_HARTREE_PER_KELVIN,
    RigidBodyBAOABLangevin,
    RigidBodyEllipsoidalReflectingBoundary,
    RigidBodyState,
    quaternion_rotation_matrix,
)


ANGSTROM_TO_BOHR = 1.8897261254578281
HARTREE_TO_KCAL_PER_MOL = 627.5094740631
CHECKPOINT_SCHEMA = "matrix.mifune.tip3p_fb_md.checkpoint.v1"
LEGACY_MOLECULAR_BOUNDARY = "ANALYTIC_ELLIPSOIDAL_MORSE_SITE_BARRIER"
REFLECTING_MOLECULAR_BOUNDARY = (
    "ANALYTIC_ELLIPSOIDAL_REPULSIVE_SITE_BARRIER_PLUS_"
    "SPECULAR_RIGID_BODY_REFLECTION"
)


def _atomic_savez(path: Path, **payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(path)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_water_xyz(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_count = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + atom_count]]
    if len(records) != atom_count or atom_count % 3:
        raise ValueError("water XYZ must contain complete O-H-H triplets")
    elements = tuple(record[0].upper() for record in records)
    if any(
        elements[index : index + 3] != ("O", "H", "H")
        for index in range(0, atom_count, 3)
    ):
        raise ValueError("water XYZ ordering must be O-H-H for every molecule")
    coordinates = np.asarray(
        [[float(value) for value in record[1:4]] for record in records],
        dtype=float,
    )
    return coordinates.reshape(-1, 3, 3)


def _initialize_state(
    waters_angstrom: np.ndarray,
    temperature_kelvin: float,
    seed: int,
) -> RigidBodyState:
    parameters = tip3p_fb_parameters()
    atom_masses = (
        np.asarray(
            (
                parameters.oxygen_mass_dalton,
                parameters.hydrogen_mass_dalton,
                parameters.hydrogen_mass_dalton,
            )
        )
        * AMU_TO_ELECTRON_MASS
    )
    water_count = len(waters_angstrom)
    state = RigidBodyState.from_body_geometries(
        tuple(waters_angstrom * ANGSTROM_TO_BOHR),
        tuple(atom_masses.copy() for _ in range(water_count)),
    )
    rng = np.random.default_rng(int(seed))
    masses = state.topology.body_masses_electron
    velocities = rng.normal(size=(water_count, 3)) * np.sqrt(
        KB_HARTREE_PER_KELVIN * temperature_kelvin / masses
    )[:, None]
    center_velocity = np.sum(masses[:, None] * velocities, axis=0) / np.sum(masses)
    velocities -= center_velocity
    momenta = np.zeros((water_count, 3))
    for index in range(water_count):
        body_momentum = rng.normal(size=3) * np.sqrt(
            state.topology.body_inertia_electron_bohr2[index]
            * KB_HARTREE_PER_KELVIN
            * temperature_kelvin
        )
        momenta[index] = (
            quaternion_rotation_matrix(state.quaternions[index])
            @ body_momentum
        )
    return RigidBodyState(
        topology=state.topology,
        centers_bohr=state.centers_bohr,
        quaternions=state.quaternions,
        linear_velocities_bohr_per_atomic_time=velocities,
        angular_momenta_atomic=momenta,
        mobile_bodies=state.mobile_bodies,
        rng_state=deepcopy(rng.bit_generator.state),
    )


def _checkpoint_payload(
    state: RigidBodyState,
    frames: list[np.ndarray],
    energy: list[float],
    temperature: list[float],
    sample_steps: list[int],
    *,
    elapsed_seconds: float,
    configuration: dict[str, object],
) -> dict[str, object]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "configuration_json": json.dumps(configuration, sort_keys=True),
        "centers_bohr": state.centers_bohr,
        "quaternions": state.quaternions,
        "linear_velocities_bohr_per_atomic_time": (
            state.linear_velocities_bohr_per_atomic_time
        ),
        "angular_momenta_atomic": state.angular_momenta_atomic,
        "energy_hartree": (
            np.nan if state.energy_hartree is None else state.energy_hartree
        ),
        "gradient_hartree_per_bohr": (
            np.empty((0, 3))
            if state.atomic_gradient_hartree_per_bohr is None
            else state.atomic_gradient_hartree_per_bohr
        ),
        "step": state.step,
        "time_atomic": state.time_atomic,
        "rng_state_json": json.dumps(state.rng_state, sort_keys=True),
        "frames_angstrom": np.asarray(frames),
        "sample_energy_kcal_per_mol": np.asarray(energy),
        "sample_temperature_kelvin": np.asarray(temperature),
        "sample_steps": np.asarray(sample_steps, dtype=np.int64),
        "elapsed_seconds": float(elapsed_seconds),
    }


def _restore_checkpoint(
    path: Path,
    template: RigidBodyState,
    configuration: dict[str, object],
    *,
    allow_production_extension: bool = False,
    allow_production_truncation: bool = False,
    allow_equilibration_extension: bool = False,
    allow_reflecting_boundary_upgrade: bool = False,
) -> tuple[RigidBodyState, list[np.ndarray], list[float], list[float], list[int], float]:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"].item()) != CHECKPOINT_SCHEMA:
            raise ValueError("unsupported MIFUNE water checkpoint")
        stored_configuration = json.loads(
            str(archive["configuration_json"].item())
        )
        comparable_stored = dict(stored_configuration)
        comparable_requested = dict(configuration)
        stored_production_steps = int(
            comparable_stored.pop("production_steps")
        )
        requested_production_steps = int(
            comparable_requested.pop("production_steps")
        )
        stored_equilibration_steps = int(
            comparable_stored.pop("equilibration_steps")
        )
        requested_equilibration_steps = int(
            comparable_requested.pop("equilibration_steps")
        )
        stored_boundary = comparable_stored.pop("molecular_boundary", None)
        requested_boundary = comparable_requested.pop("molecular_boundary", None)
        boundary_is_compatible = stored_boundary == requested_boundary or (
            allow_reflecting_boundary_upgrade
            and stored_boundary == LEGACY_MOLECULAR_BOUNDARY
            and requested_boundary == REFLECTING_MOLECULAR_BOUNDARY
        )
        checkpoint_step = int(archive["step"])
        stored_frames = np.asarray(archive["frames_angstrom"], dtype=float)
        production_is_compatible = (
            requested_production_steps == stored_production_steps
            or (
                allow_production_extension
                and requested_production_steps >= stored_production_steps
            )
            or (
                allow_production_truncation
                and requested_production_steps < stored_production_steps
                and checkpoint_step
                <= requested_equilibration_steps + requested_production_steps
                and (
                    len(stored_frames) == 0
                    or int(np.max(archive["sample_steps"]))
                    <= requested_equilibration_steps
                    + requested_production_steps
                )
            )
        )
        equilibration_is_compatible = (
            requested_equilibration_steps == stored_equilibration_steps
            or (
                allow_equilibration_extension
                and requested_equilibration_steps > stored_equilibration_steps
                and checkpoint_step <= stored_equilibration_steps
                and len(stored_frames) == 0
            )
        )
        boundary_was_upgraded = stored_boundary != requested_boundary
        configuration_is_compatible = (
            comparable_stored == comparable_requested
            and production_is_compatible
            and equilibration_is_compatible
            and boundary_is_compatible
        )
        if stored_configuration != configuration and not configuration_is_compatible:
            raise ValueError("MIFUNE checkpoint configuration differs from request")
        gradient = np.asarray(archive["gradient_hartree_per_bohr"], dtype=float)
        state = RigidBodyState(
            topology=template.topology,
            centers_bohr=np.asarray(archive["centers_bohr"], dtype=float),
            quaternions=np.asarray(archive["quaternions"], dtype=float),
            linear_velocities_bohr_per_atomic_time=np.asarray(
                archive["linear_velocities_bohr_per_atomic_time"],
                dtype=float,
            ),
            angular_momenta_atomic=np.asarray(
                archive["angular_momenta_atomic"],
                dtype=float,
            ),
            mobile_bodies=template.mobile_bodies,
            energy_hartree=(
                None
                if boundary_was_upgraded
                or np.isnan(float(archive["energy_hartree"]))
                else float(archive["energy_hartree"])
            ),
            atomic_gradient_hartree_per_bohr=(
                None
                if boundary_was_upgraded or gradient.size == 0
                else gradient
            ),
            step=0 if boundary_was_upgraded else checkpoint_step,
            time_atomic=(
                0.0
                if boundary_was_upgraded
                else float(archive["time_atomic"])
            ),
            rng_state=json.loads(str(archive["rng_state_json"].item())),
        )
        if boundary_was_upgraded:
            return state, [], [], [], [], 0.0
        return (
            state,
            list(stored_frames),
            np.asarray(archive["sample_energy_kcal_per_mol"], dtype=float).tolist(),
            np.asarray(archive["sample_temperature_kelvin"], dtype=float).tolist(),
            np.asarray(archive["sample_steps"], dtype=int).tolist(),
            float(archive["elapsed_seconds"]),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("initial_xyz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--axes", type=float, nargs=3, default=(21.0, 20.0, 19.0))
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--time-step-fs", type=float, default=2.0)
    parser.add_argument("--friction-per-fs", type=float, default=0.001)
    parser.add_argument("--equilibration-steps", type=int, default=2500)
    parser.add_argument("--production-steps", type=int, default=10000)
    parser.add_argument("--sample-every-steps", type=int, default=50)
    parser.add_argument("--report-every-steps", type=int, default=50)
    parser.add_argument("--checkpoint-every-steps", type=int, default=500)
    parser.add_argument("--maximum-degree", type=int, default=3)
    parser.add_argument("--fmm-precision", type=float, default=1.0e-9)
    parser.add_argument("--fmm-minimum-sites", type=int, default=256)
    parser.add_argument("--allow-direct-large-system", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--maximum-preflight-seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=926001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-production-extension",
        action="store_true",
        help=(
            "allow a resumed checkpoint to increase only the requested "
            "production-step endpoint"
        ),
    )
    parser.add_argument(
        "--allow-production-truncation",
        action="store_true",
        help=(
            "shorten a resumed production endpoint only when the checkpoint "
            "and every retained sample are still within the new endpoint"
        ),
    )
    parser.add_argument(
        "--allow-reflecting-boundary-upgrade",
        action="store_true",
        help=(
            "resume a legacy repulsive-wall checkpoint with the new specular "
            "rigid-body collision guard"
        ),
    )
    parser.add_argument(
        "--allow-equilibration-extension",
        action="store_true",
        help=(
            "resume a checkpoint that is still in equilibration with a later "
            "equilibration endpoint and no retained production frames"
        ),
    )
    args = parser.parse_args()
    if (
        args.temperature <= 0.0
        or args.time_step_fs <= 0.0
        or args.friction_per_fs < 0.0
        or min(
            args.equilibration_steps,
            args.production_steps,
            args.sample_every_steps,
            args.report_every_steps,
            args.checkpoint_every_steps,
        )
        < 1
        or args.fmm_minimum_sites < 2
        or args.maximum_preflight_seconds <= 0.0
    ):
        parser.error("temperature, step counts and integration controls are invalid")

    waters = _read_water_xyz(args.initial_xyz)
    axes = np.asarray(args.axes, dtype=float)
    initial_hash = hashlib.sha256(args.initial_xyz.read_bytes()).hexdigest()
    configuration = {
        "initial_xyz_sha256": initial_hash,
        "water_count": len(waters),
        "axes_angstrom": axes.tolist(),
        "temperature_kelvin": args.temperature,
        "time_step_femtosecond": args.time_step_fs,
        "friction_per_femtosecond": args.friction_per_fs,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "sample_every_steps": args.sample_every_steps,
        "maximum_degree": args.maximum_degree,
        "fmm_precision": args.fmm_precision,
        "fmm_minimum_sites": args.fmm_minimum_sites,
        "seed": args.seed,
        "ensemble": "NVT_FIXED_ELLIPSOID",
        "resolution": "ALL_RIGID_TIP3P_FB",
        "molecular_boundary": REFLECTING_MOLECULAR_BOUNDARY,
    }
    template = _initialize_state(waters, args.temperature, args.seed)
    checkpoint = args.output.with_suffix(args.output.suffix + ".partial")
    if args.resume and checkpoint.exists():
        (
            state,
            frames,
            energies,
            temperatures,
            sample_steps,
            previous_elapsed,
        ) = _restore_checkpoint(
            checkpoint,
            template,
            configuration,
            allow_production_extension=args.allow_production_extension,
            allow_production_truncation=args.allow_production_truncation,
            allow_equilibration_extension=args.allow_equilibration_extension,
            allow_reflecting_boundary_upgrade=(
                args.allow_reflecting_boundary_upgrade
            ),
        )
    else:
        state = template
        frames = []
        energies = []
        temperatures = []
        sample_steps = []
        previous_elapsed = 0.0
    progress_path = args.output.with_suffix(".progress.json")
    _atomic_json(
        progress_path,
        {
            "event": "initializing",
            "sampler": "MIFUNE_RIGID_BAOAB",
            "water_count": len(waters),
            "requested_fmm_precision": args.fmm_precision,
        },
    )
    evaluator_start = time.perf_counter()
    evaluator = Tip3pFbMifuneEvaluator(
        len(waters),
        axes,
        maximum_degree=args.maximum_degree,
        fmm_precision=args.fmm_precision,
        fmm_minimum_sites=args.fmm_minimum_sites,
        require_fmm_for_large_systems=not args.allow_direct_large_system,
    )
    evaluator_compile_seconds = time.perf_counter() - evaluator_start
    if args.preflight_only:
        force_start = time.perf_counter()
        evaluation = evaluator.energy_gradient(
            template.atomic_coordinates_bohr()
        )
        force_seconds = time.perf_counter() - force_start
        payload = {
            "event": "preflight_complete",
            "sampler": "MIFUNE_RIGID_BAOAB",
            "water_count": len(waters),
            "electrostatic_backend": evaluator.electrostatics.selected_backend,
            "evaluator_compile_seconds": evaluator_compile_seconds,
            "force_evaluation_seconds": force_seconds,
            "potential_energy_kcal_per_mol": (
                evaluation.energy_hartree * HARTREE_TO_KCAL_PER_MOL
            ),
            "pair_list_candidates": len(evaluator.oxygen_pairs.candidate_pairs),
        }
        _atomic_json(progress_path, payload)
        print(json.dumps(payload, sort_keys=True), flush=True)
        if force_seconds > args.maximum_preflight_seconds:
            raise RuntimeError(
                "MIFUNE force preflight exceeded the production limit: "
                f"{force_seconds:.3f} > {args.maximum_preflight_seconds:.3f} s"
            )
        return 0
    _atomic_json(
        progress_path,
        {
            "event": "ready",
            "sampler": "MIFUNE_RIGID_BAOAB",
            "water_count": len(waters),
            "electrostatic_backend": evaluator.electrostatics.selected_backend,
            "evaluator_compile_seconds": evaluator_compile_seconds,
            "completed_steps": state.step,
        },
    )
    propagator = RigidBodyBAOABLangevin.from_femtoseconds(
        args.time_step_fs,
        args.temperature,
        args.friction_per_fs,
        args.friction_per_fs,
        initial_seed=args.seed,
        reflecting_boundary=RigidBodyEllipsoidalReflectingBoundary(
            np.zeros(3),
            axes * ANGSTROM_TO_BOHR,
            np.eye(3),
        ),
    )
    total_steps = args.equilibration_steps + args.production_steps
    start = time.perf_counter()
    while state.step < total_steps:
        state, diagnostics = propagator.step(state, evaluator)
        production_step = state.step - args.equilibration_steps
        if (
            production_step > 0
            and production_step % args.sample_every_steps == 0
        ):
            frames.append(
                state.atomic_coordinates_bohr().reshape(len(waters), 3, 3)
                / ANGSTROM_TO_BOHR
            )
            energies.append(
                diagnostics.potential_energy_hartree
                * HARTREE_TO_KCAL_PER_MOL
            )
            temperatures.append(diagnostics.instantaneous_temperature_kelvin)
            sample_steps.append(state.step)
        elapsed = previous_elapsed + time.perf_counter() - start
        if (
            state.step % args.report_every_steps == 0
            or state.step == total_steps
        ):
            payload = {
                "event": "progress" if state.step < total_steps else "complete",
                "sampler": "MIFUNE_RIGID_BAOAB",
                "ensemble": "NVT_FIXED_ELLIPSOID",
                "completed_steps": state.step,
                "total_steps": total_steps,
                "production_steps_completed": max(production_step, 0),
                "saved_frames": len(frames),
                "temperature_kelvin": diagnostics.instantaneous_temperature_kelvin,
                "potential_energy_kcal_per_mol": (
                    diagnostics.potential_energy_hartree
                    * HARTREE_TO_KCAL_PER_MOL
                ),
                "elapsed_seconds": elapsed,
                "fmm_backend": evaluator.electrostatics.selected_backend,
                "pair_list_rebuilds": evaluator.oxygen_pairs.rebuild_count,
                "pair_list_reuses": evaluator.oxygen_pairs.reuse_count,
                "wall_collisions": (
                    propagator.reflecting_boundary.collision_count
                    if propagator.reflecting_boundary is not None
                    else 0
                ),
            }
            _atomic_json(progress_path, payload)
            print(json.dumps(payload, sort_keys=True), flush=True)
        if (
            state.step % args.checkpoint_every_steps == 0
            or state.step == total_steps
        ):
            _atomic_savez(
                checkpoint,
                **_checkpoint_payload(
                    state,
                    frames,
                    energies,
                    temperatures,
                    sample_steps,
                    elapsed_seconds=elapsed,
                    configuration=configuration,
                ),
            )

    elapsed = previous_elapsed + time.perf_counter() - start
    _atomic_savez(
        args.output,
        frames_angstrom=np.asarray(frames),
        sample_energy_kcal_per_mol=np.asarray(energies),
        sweep_energy_kcal_per_mol=np.asarray(energies),
        sample_temperature_kelvin=np.asarray(temperatures),
        sample_steps=np.asarray(sample_steps, dtype=np.int64),
        axes_angstrom=axes,
        temperature_kelvin=args.temperature,
        replica_temperature_kelvin=args.temperature,
        water_count=len(waters),
        elapsed_seconds=elapsed,
        sampler="MIFUNE_RIGID_BAOAB",
        ensemble="NVT_FIXED_ELLIPSOID",
        resolution="ALL_RIGID_TIP3P_FB",
        resolution_shells_json=json.dumps(
            {
                "active": ["rigid TIP3P-FB"],
                "available_hierarchy": [
                    "flexible atomistic",
                    "rigid TIP3P-FB",
                    "coarse-grained orientable point dipole",
                    "CPCM continuum",
                ],
                "interfaces": "analytic C2 buffers",
                "time_stepping": "nested reversible r-RESPA",
            },
            sort_keys=True,
        ),
        molecular_boundary=REFLECTING_MOLECULAR_BOUNDARY,
        time_step_femtosecond=args.time_step_fs,
        friction_per_femtosecond=args.friction_per_fs,
        equilibration_steps=args.equilibration_steps,
        production_steps=args.production_steps,
        initial_xyz_sha256=initial_hash,
        solute_elements=np.asarray((), dtype=str),
        solute_coordinates_angstrom=np.empty((0, 3)),
        energy_components_json=json.dumps(
            evaluator.last_components_hartree,
            sort_keys=True,
        ),
        fmm_backend=evaluator.electrostatics.selected_backend,
        fmm_precision=args.fmm_precision,
        pair_list_rebuilds=evaluator.oxygen_pairs.rebuild_count,
        pair_list_reuses=evaluator.oxygen_pairs.reuse_count,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
