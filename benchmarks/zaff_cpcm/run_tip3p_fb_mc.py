#!/usr/bin/env python3
"""Large rigid-water Monte Carlo benchmark for ZAFF-CPCM/SENTINEL.

The default system contains 1112 TIP3P-FB waters in a 21 x 20 x 19 A
ellipsoid.  Its volume and molecule count match, to within one percent, the
20 A spherical water boxes used by Mancini et al. (JCTC 2022).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import erf


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    CPCMConfinement,
    CPCMReactionField,
    IceShellSpecification,
    TIP3P_FB_RIGID_SITE_BARRIER_TYPE,
    TIP3P_FB_UVDW_TYPE,
    build_tip3p_fb_ice_ellipsoid,
    build_tip3p_fb_ice_shell,
    compile_zaff_seed_model,
    ellipsoidal_molecular_constraint_violation,
    exppe_from_minimum,
    mie_minimum_derivatives,
    tip3p_fb_parameters,
    tip3p_fb_rigid_site_confinement,
    tip3p_fb_uvdw_confinement,
)
from matrix_architect.dynamic_nonbonded import (  # noqa: E402
    DynamicCenterPairList,
    DynamicMolecularFMM,
    audit_accelerated_reference,
    audit_incremental_state,
)
from matrix_chem import (  # noqa: E402
    kabsch_rotation,
    rotation_matrix_from_vector,
    rotation_vector_from_matrix,
)
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_sentinel import (  # noqa: E402
    MonteCarloStrategy,
    PointEvaluation,
    ProposalBlock,
    metropolis_correction_from_log_acceptance,
    multiple_try_log_acceptance,
    replica_exchange_decision,
    select_log_weighted,
)


ANGSTROM_TO_BOHR = 1.8897261254578281
HARTREE_TO_KCAL_PER_MOL = 627.5094740631
COULOMB_KCAL_ANGSTROM_PER_MOL_E2 = 332.063713299
KB_KCAL_PER_MOL_K = 0.00198720425864083


def _fcc_oxygen_centers(
    count: int,
    axes: np.ndarray,
    *,
    excluded_coordinates: np.ndarray | None = None,
    excluded_distances: np.ndarray | None = None,
) -> np.ndarray:
    density = 0.995 / 18.01528 * 6.02214076e23 / 1.0e24
    lattice = (4.0 / density) ** (1.0 / 3.0) * 0.99
    extent = int(math.ceil(float(np.max(axes)) / lattice)) + 2
    basis = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
    )
    points = []
    for i in range(-extent, extent + 1):
        for j in range(-extent, extent + 1):
            for k in range(-extent, extent + 1):
                cell = np.asarray([i, j, k], dtype=float)
                for offset in basis:
                    point = (cell + offset) * lattice
                    rho = float(np.linalg.norm(point / axes))
                    excluded = False
                    if excluded_coordinates is not None:
                        assert excluded_distances is not None
                        excluded = bool(
                            np.any(
                                np.linalg.norm(
                                    excluded_coordinates - point[None, :], axis=1
                                )
                                < excluded_distances
                            )
                        )
                    if rho < 0.999 and not excluded:
                        points.append((rho, point))
    if len(points) < count:
        raise RuntimeError("ellipsoid is too small for the requested water count")
    points.sort(key=lambda item: item[0])
    return np.asarray([point for _rho, point in points[:count]])


def _initial_pose_vector(
    count: int,
    axes: np.ndarray,
    seed: int,
    *,
    excluded_coordinates: np.ndarray | None = None,
    excluded_distances: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = _fcc_oxygen_centers(
        count,
        axes,
        excluded_coordinates=excluded_coordinates,
        excluded_distances=excluded_distances,
    )
    reference = tip3p_fb_parameters().reference_geometry_bohr() / ANGSTROM_TO_BOHR
    rotations = np.empty((count, 3))
    for index, center in enumerate(centers):
        for _attempt in range(10000):
            quaternion = rng.normal(size=4)
            quaternion /= np.linalg.norm(quaternion)
            w, x, y, z = quaternion
            rotation_matrix = np.asarray(
                (
                    (
                        1.0 - 2.0 * (y * y + z * z),
                        2.0 * (x * y - z * w),
                        2.0 * (x * z + y * w),
                    ),
                    (
                        2.0 * (x * y + z * w),
                        1.0 - 2.0 * (x * x + z * z),
                        2.0 * (y * z - x * w),
                    ),
                    (
                        2.0 * (x * z - y * w),
                        2.0 * (y * z + x * w),
                        1.0 - 2.0 * (x * x + y * y),
                    ),
                )
            )
            rotation = rotation_vector_from_matrix(rotation_matrix)
            molecule = _water_geometry(center, rotation, reference)
            if np.max(np.linalg.norm(molecule / axes, axis=1)) < 0.999:
                rotations[index] = rotation
                break
        else:
            raise RuntimeError("could not orient an initial water inside the cavity")
    poses = np.concatenate((centers, rotations), axis=1)
    return poses.reshape(-1), centers


def _poses_from_rigid_frame(
    frame_angstrom: np.ndarray,
    axes_angstrom: np.ndarray,
    *,
    maximum_geometry_error_angstrom: float = 5.0e-6,
) -> np.ndarray:
    """Recover MC translation/rotation coordinates from one rigid-water frame.

    The default tolerance admits sub-microbohr coordinate quantization in saved
    MD trajectories while remaining far below any meaningful bond distortion.
    """

    frame = np.asarray(frame_angstrom, dtype=float)
    axes = np.asarray(axes_angstrom, dtype=float).reshape(3)
    if (
        frame.ndim != 3
        or frame.shape[1:] != (3, 3)
        or np.any(~np.isfinite(frame))
        or np.any(~np.isfinite(axes))
        or np.any(axes <= 0.0)
        or not math.isfinite(maximum_geometry_error_angstrom)
        or maximum_geometry_error_angstrom <= 0.0
    ):
        raise ValueError("initial rigid-water frame or ellipsoid is invalid")
    reference = (
        tip3p_fb_parameters().reference_geometry_bohr() / ANGSTROM_TO_BOHR
    )
    poses = np.empty((len(frame), 6), dtype=float)
    for index, molecule in enumerate(frame):
        translation = molecule[0]
        relative = molecule - translation
        rotation = kabsch_rotation(relative, reference)
        rotation_vector = rotation_vector_from_matrix(rotation)
        reconstructed = _water_geometry(
            translation,
            rotation_vector,
            reference,
        )
        maximum_error = float(np.max(np.linalg.norm(reconstructed - molecule, axis=1)))
        if maximum_error > maximum_geometry_error_angstrom:
            raise ValueError(
                "initial archive contains a non-rigid or incompatible water "
                f"at index {index}: {maximum_error:.6g} A"
            )
        if (
            ellipsoidal_molecular_constraint_violation(
                molecule * ANGSTROM_TO_BOHR,
                np.zeros(3),
                axes * ANGSTROM_TO_BOHR,
                np.eye(3),
            )
            != 0.0
        ):
            raise ValueError(
                f"initial archive water {index} crosses the guarded ellipsoid"
            )
        poses[index, :3] = translation
        poses[index, 3:] = rotation_vector
    return poses.reshape(-1)


def _load_initial_rigid_frame(
    path: Path,
    frame_index: int,
    *,
    expected_waters: int,
    expected_axes_angstrom: np.ndarray,
) -> tuple[np.ndarray, int, int | None]:
    """Load and validate one rigid-water configuration from an MC/MD archive."""

    archive_path = Path(path)
    with np.load(archive_path, allow_pickle=False) as archive:
        if "frames_angstrom" not in archive:
            raise ValueError("initial archive does not contain frames_angstrom")
        frames = np.asarray(archive["frames_angstrom"], dtype=float)
        if frames.ndim != 4 or frames.shape[2:] != (3, 3) or len(frames) == 0:
            raise ValueError("initial archive has no rigid three-site frames")
        stored_count = (
            int(archive["water_count"])
            if "water_count" in archive
            else int(frames.shape[1])
        )
        if stored_count != int(expected_waters) or frames.shape[1] != int(
            expected_waters
        ):
            raise ValueError(
                "initial archive water count differs from the requested calculation"
            )
        if "axes_angstrom" not in archive or not np.allclose(
            np.asarray(archive["axes_angstrom"], dtype=float),
            np.asarray(expected_axes_angstrom, dtype=float),
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError(
                "initial archive ellipsoid differs from the requested calculation"
            )
        selected = int(frame_index)
        if selected < 0:
            selected += len(frames)
        if not 0 <= selected < len(frames):
            raise IndexError("initial archive frame index is out of range")
        sample_step = (
            int(np.asarray(archive["sample_steps"])[selected])
            if "sample_steps" in archive
            else None
        )
        frame = frames[selected]
    return (
        _poses_from_rigid_frame(frame, expected_axes_angstrom),
        selected,
        sample_step,
    )


def _initial_dipole_audit(frame_angstrom: np.ndarray) -> dict[str, object]:
    """Return total solvent dipole and its isotropic random-walk normalization."""

    frame = np.asarray(frame_angstrom, dtype=float)
    if frame.ndim != 3 or frame.shape[1:] != (3, 3):
        raise ValueError("initial dipole audit needs rigid three-site waters")
    charges = tip3p_fb_parameters().charges_e
    molecular = np.einsum("msd,s->md", frame, charges)
    squared_scale = float(np.sum(molecular * molecular))
    if squared_scale <= 0.0 or not math.isfinite(squared_scale):
        raise ValueError("initial molecular dipoles are invalid")
    vector_e_angstrom = np.sum(molecular, axis=0)
    return {
        "vector_debye": (vector_e_angstrom * 4.80320471257).tolist(),
        "magnitude_debye": float(
            np.linalg.norm(vector_e_angstrom) * 4.80320471257
        ),
        "random_walk_ratio": float(
            np.linalg.norm(vector_e_angstrom) / math.sqrt(squared_scale)
        ),
    }


def _water_geometry(
    translation: np.ndarray, rotation_vector: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    return translation + reference @ rotation_matrix_from_vector(rotation_vector).T


def _symmetric_pose_trials(
    rng: np.random.Generator,
    source_pose: np.ndarray,
    *,
    kind: str,
    scale: float,
    count: int,
) -> np.ndarray:
    """Generate symmetric local rigid-water proposals without boundary truncation."""

    source = np.asarray(source_pose, dtype=float).reshape(6)
    trials = np.tile(source, (int(count), 1))
    if kind in {"linear", "rigid-body"}:
        trials[:, :3] += rng.normal(0.0, float(scale), size=(int(count), 3))
    if kind in {"rotation", "rigid-body"}:
        source_rotation = rotation_matrix_from_vector(source[3:])
        for index, increment in enumerate(
            rng.normal(0.0, float(scale), size=(int(count), 3))
        ):
            trials[index, 3:] = rotation_vector_from_matrix(
                rotation_matrix_from_vector(increment) @ source_rotation
            )
    return trials


def _so3_left_jacobian(rotation_vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=float).reshape(3)
    angle = float(np.linalg.norm(vector))
    cross = np.asarray(
        (
            (0.0, -vector[2], vector[1]),
            (vector[2], 0.0, -vector[0]),
            (-vector[1], vector[0], 0.0),
        )
    )
    if angle < 1.0e-7:
        return np.eye(3) + 0.5 * cross + cross @ cross / 6.0
    return (
        np.eye(3)
        + (1.0 - math.cos(angle)) / angle**2 * cross
        + (angle - math.sin(angle)) / angle**3 * (cross @ cross)
    )


def _water_hydrogen_bond_neighbors(
    waters: np.ndarray,
    index: int,
    *,
    distance_cutoff: float = 2.5,
    angle_cutoff_degree: float = 135.0,
) -> np.ndarray:
    """Return waters connected to one water by either H-bond direction."""

    frame = np.asarray(waters, dtype=float)
    primary = int(index)
    cosine_limit = math.cos(math.radians(float(angle_cutoff_degree)))
    connected = np.zeros(len(frame), dtype=bool)
    acceptors = frame[:, 0]
    for hydrogen_site in (1, 2):
        hydrogen = frame[primary, hydrogen_site]
        displacement = acceptors - hydrogen
        distance = np.linalg.norm(displacement, axis=1)
        donor = frame[primary, 0] - hydrogen
        cosine = displacement @ donor / (
            np.maximum(distance, 1.0e-12) * np.linalg.norm(donor)
        )
        connected |= (distance <= distance_cutoff) & (cosine <= cosine_limit)
        donor_hydrogen = frame[:, hydrogen_site]
        reverse_displacement = frame[primary, 0] - donor_hydrogen
        reverse_distance = np.linalg.norm(reverse_displacement, axis=1)
        reverse_donor = acceptors - donor_hydrogen
        reverse_cosine = np.einsum(
            "ij,ij->i", reverse_displacement, reverse_donor
        ) / (
            np.maximum(reverse_distance, 1.0e-12)
            * np.maximum(np.linalg.norm(reverse_donor, axis=1), 1.0e-12)
        )
        connected |= (
            (reverse_distance <= distance_cutoff)
            & (reverse_cosine <= cosine_limit)
        )
    connected[primary] = False
    return np.flatnonzero(connected)


def _collective_pair_poses(
    rng: np.random.Generator,
    poses: np.ndarray,
    indices: tuple[int, int],
    *,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one symmetric common translation and rotation to an H-bonded pair."""

    left, right = indices
    selected = np.asarray((poses[left], poses[right]), dtype=float).copy()
    translation = rng.normal(0.0, float(scale), 3)
    increment = rng.normal(0.0, float(scale), 3)
    rotation = rotation_matrix_from_vector(increment)
    center = np.mean(selected[:, :3], axis=0)
    for local in range(2):
        selected[local, :3] = (
            center
            + (selected[local, :3] - center) @ rotation.T
            + translation
        )
        selected[local, 3:] = rotation_vector_from_matrix(
            rotation @ rotation_matrix_from_vector(selected[local, 3:])
        )
    return selected[0], selected[1]


def _read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("solute XYZ is empty")
    atom_count = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + atom_count]]
    if len(records) != atom_count or any(len(record) < 4 for record in records):
        raise ValueError("solute XYZ is incomplete")
    elements = tuple(record[0] for record in records)
    coordinates = np.asarray(
        [[float(value) for value in record[1:4]] for record in records]
    )
    coordinates -= np.mean(coordinates, axis=0)
    return elements, coordinates


CHECKPOINT_SCHEMA = "matrix.zaff-cpcm.tip3p-fb-mc.checkpoint.v3"


def _atomic_savez(path: Path, **payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _filesystem_replica_label_exchange(
    directory: Path,
    *,
    round_index: int,
    process_index: int,
    temperature_slot: int,
    temperatures_kelvin: np.ndarray,
    energy_kcal_per_mol: float,
    timeout_seconds: float,
    seed: int,
) -> tuple[int, bool]:
    """Exchange thermodynamic labels without serializing configurations."""

    round_directory = directory / f"round-{int(round_index):06d}"
    round_directory.mkdir(parents=True, exist_ok=True)
    state_path = round_directory / f"process-{int(process_index):04d}.json"
    _atomic_write_json(
        state_path,
        {
            "process_index": int(process_index),
            "temperature_slot": int(temperature_slot),
            "energy_kcal_per_mol": float(energy_kcal_per_mol),
        },
    )
    deadline = time.monotonic() + float(timeout_seconds)
    expected = len(temperatures_kelvin)
    while len(tuple(round_directory.glob("process-*.json"))) < expected:
        if time.monotonic() >= deadline:
            raise TimeoutError("replica-exchange label barrier timed out")
        time.sleep(0.1)
    decision_path = round_directory / "decision.json"
    if process_index == 0 and not decision_path.exists():
        records = [
            json.loads(
                (
                    round_directory / f"process-{index:04d}.json"
                ).read_text(encoding="utf-8")
            )
            for index in range(expected)
        ]
        slots = np.asarray(
            [int(record["temperature_slot"]) for record in records],
            dtype=int,
        )
        if not np.array_equal(np.sort(slots), np.arange(expected)):
            raise RuntimeError("replica-exchange temperature labels are not unique")
        energies = np.empty(expected, dtype=float)
        process_by_slot = np.empty(expected, dtype=int)
        for process, record in enumerate(records):
            slot = int(record["temperature_slot"])
            energies[slot] = float(record["energy_kcal_per_mol"])
            process_by_slot[slot] = process
        decision = replica_exchange_decision(
            energies,
            KB_KCAL_PER_MOL_K * temperatures_kelvin,
            parity=round_index,
            rng=np.random.default_rng(int(seed) + 104729 * int(round_index)),
        )
        new_slot_by_process = np.empty(expected, dtype=int)
        for target_slot, source_slot in enumerate(decision.permutation):
            new_slot_by_process[process_by_slot[int(source_slot)]] = target_slot
        _atomic_write_json(
            decision_path,
            {
                "configuration_permutation_by_temperature_slot": (
                    decision.permutation.tolist()
                ),
                "new_temperature_slot_by_process": (
                    new_slot_by_process.tolist()
                ),
                "attempted_pairs": decision.attempted_pairs.tolist(),
                "accepted_pairs": decision.accepted_pairs.tolist(),
            },
        )
    while not decision_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("replica-exchange decision barrier timed out")
        time.sleep(0.1)
    decision_payload = json.loads(decision_path.read_text(encoding="utf-8"))
    new_slot = int(
        decision_payload["new_temperature_slot_by_process"][process_index]
    )
    return new_slot, new_slot != int(temperature_slot)


def _checkpoint_configuration(
    args: argparse.Namespace,
    axes: np.ndarray,
    solute_elements: tuple[str, ...],
    solute_coordinates: np.ndarray | None,
) -> dict[str, object]:
    return {
        "waters": int(args.waters),
        "axes_angstrom": axes.tolist(),
        "temperature_kelvin": float(args.temperature),
        "warmup_sweeps": int(args.warmup_sweeps),
        "production_sweeps": int(args.production_sweeps),
        "sample_every_sweeps": int(args.sample_every_sweeps),
        "move_scale": float(args.move_scale),
        "translation_scale": (
            None if args.translation_scale is None else float(args.translation_scale)
        ),
        "rotation_scale": (
            None if args.rotation_scale is None else float(args.rotation_scale)
        ),
        "coupled_scale": (
            None if args.coupled_scale is None else float(args.coupled_scale)
        ),
        "translation_weight": float(args.translation_weight),
        "rotation_weight": float(args.rotation_weight),
        "coupled_weight": float(args.coupled_weight),
        "multiple_try_count": int(args.multiple_try_count),
        "force_bias_fraction": float(args.force_bias_fraction),
        "force_drift_limit": float(args.force_drift_limit),
        "collective_fraction": float(args.collective_fraction),
        "collective_scale": float(args.collective_scale),
        "replica_exchange_temperatures_kelvin": [
            float(value) for value in args.replica_exchange_temperatures
        ],
        "replica_index": int(args.replica_index),
        "replica_exchange_every_sweeps": int(args.replica_exchange_every_sweeps),
        "maximum_degree": int(args.maximum_degree),
        "water_fmm_minimum_molecules": int(args.water_fmm_minimum_molecules),
        "water_fmm_opening_angle": float(args.water_fmm_opening_angle),
        "water_fmm_expansion_order": int(args.water_fmm_expansion_order),
        "water_pair_switch_angstrom": float(args.water_pair_switch),
        "water_pair_cutoff_angstrom": float(args.water_pair_cutoff),
        "water_fmm_delta_tolerance_kcal": float(
            args.water_fmm_delta_tolerance
        ),
        "water_fmm_minimum_speedup": float(args.water_fmm_minimum_speedup),
        "water_fmm_audit_samples": int(args.water_fmm_audit_samples),
        "end_to_end_minimum_speedup": float(
            args.end_to_end_minimum_speedup
        ),
        "end_to_end_audit_samples": int(args.end_to_end_audit_samples),
        "seed": int(args.seed),
        "initialization_seed": int(
            args.seed if args.initialization_seed is None else args.initialization_seed
        ),
        "initialization": str(args.initialization),
        "initial_archive": (
            None if args.initial_archive is None else str(args.initial_archive)
        ),
        "initial_frame_index": int(args.initial_frame_index),
        "maximum_initial_dipole_random_walk_ratio": float(
            args.maximum_initial_dipole_random_walk_ratio
        ),
        "padding_angstrom": float(args.padding),
        "density_tolerance_fraction": float(args.density_tolerance),
        "density_compensation_max_iterations": int(args.density_compensation_iterations),
        "state_audit_every_sweeps": int(args.state_audit_every_sweeps),
        "maximum_state_energy_correction_kcal": float(
            args.maximum_state_energy_correction
        ),
        "maximum_relative_moment_error": float(
            args.maximum_relative_moment_error
        ),
        "anneal_temperatures_kelvin": [
            float(value) for value in args.anneal_temperatures
        ],
        "anneal_sweeps_per_stage": int(args.anneal_sweeps_per_stage),
        "solute_elements": list(solute_elements),
        "solute_coordinates_angstrom": (
            [] if solute_coordinates is None else solute_coordinates.tolist()
        ),
    }


def _load_checkpoint(
    path: Path,
    expected_configuration: dict[str, object],
) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        schema = str(archive["schema"].item())
        if schema != CHECKPOINT_SCHEMA:
            raise ValueError(f"unsupported ZAFF-CPCM checkpoint schema: {schema}")
        configuration = json.loads(str(archive["configuration_json"].item()))
        runtime_controls = {
            "production_sweeps",
            "state_audit_every_sweeps",
            "maximum_state_energy_correction_kcal",
            "maximum_relative_moment_error",
            "maximum_initial_dipole_random_walk_ratio",
        }
        checkpoint_physics = {
            key: value
            for key, value in configuration.items()
            if key not in runtime_controls
        }
        requested_physics = {
            key: value
            for key, value in expected_configuration.items()
            if key not in runtime_controls
        }
        if checkpoint_physics != requested_physics:
            raise ValueError(
                "checkpoint configuration differs from the requested calculation"
            )
        return {
            "strategy": json.loads(str(archive["strategy_json"].item())),
            "evaluator_xyz": np.asarray(archive["evaluator_xyz_angstrom"], dtype=float),
            "evaluator_moments": np.asarray(archive["evaluator_moments"], dtype=float),
            "evaluator_energy": float(archive["evaluator_energy_kcal_per_mol"]),
            "frames": [
                np.asarray(frame, dtype=float)
                for frame in archive["frames_angstrom"]
            ],
            "sweep_energy": np.asarray(
                archive["sweep_energy_kcal_per_mol"], dtype=float
            ).tolist(),
            "sweep_acceptance": np.asarray(
                archive["sweep_acceptance"], dtype=float
            ).tolist(),
            "state_audits": json.loads(str(archive["state_audits_json"].item())),
            "sample_temperature_slots": (
                np.asarray(archive["sample_temperature_slots"], dtype=int).tolist()
                if "sample_temperature_slots" in archive
                else []
            ),
            "replica_temperature_slot": int(
                archive["replica_temperature_slot"]
                if "replica_temperature_slot" in archive
                else expected_configuration.get("replica_index", 0)
            ),
            "accepted_before": int(archive["accepted_before"]),
            "attempted_before": int(archive["attempted_before"]),
            "elapsed_seconds": float(archive["elapsed_seconds"]),
        }


class Tip3pFbEllipsoidEnergy:
    """Incremental rigid-water TIP3P-FB + CPCM + UvdW evaluator."""

    def __init__(
        self,
        poses: np.ndarray,
        axes_angstrom: np.ndarray,
        maximum_degree: int,
        *,
        solute_elements: tuple[str, ...] = (),
        solute_coordinates_angstrom: np.ndarray | None = None,
        water_fmm_minimum_molecules: int = 256,
        water_fmm_opening_angle: float = 0.14,
        water_fmm_expansion_order: int = 3,
        water_pair_switch_angstrom: float = 10.0,
        water_pair_cutoff_angstrom: float = 12.0,
        water_fmm_delta_tolerance_kcal: float = 5.0e-3,
        water_fmm_minimum_speedup: float = 1.10,
        water_fmm_audit_samples: int = 32,
        end_to_end_minimum_speedup: float = 1.25,
        end_to_end_audit_samples: int = 16,
    ) -> None:
        parameters = tip3p_fb_parameters()
        self.count = len(poses)
        self.axes = np.asarray(axes_angstrom, dtype=float)
        self.reference = parameters.reference_geometry_bohr() / ANGSTROM_TO_BOHR
        self.q = parameters.charges_e
        self.sigma = parameters.oxygen_sigma_angstrom
        self.epsilon = parameters.oxygen_epsilon_kcal_per_mol
        self.water_pair_switch = float(water_pair_switch_angstrom)
        self.water_pair_cutoff = float(water_pair_cutoff_angstrom)
        if not 0.0 < self.water_pair_switch < self.water_pair_cutoff:
            raise ValueError("water pair switch must lie inside the positive cutoff")
        self.solute_elements = tuple(solute_elements)
        self.solute_xyz = (
            np.empty((0, 3))
            if solute_coordinates_angstrom is None
            else np.asarray(solute_coordinates_angstrom, dtype=float).reshape(-1, 3)
        )
        self.solute_model = None
        self.solute_charges = np.zeros(0)
        self.solute_widths_bohr = np.zeros(0)
        self.cross_rmin = np.zeros(0)
        self.cross_epsilon_hartree = np.zeros(0)
        self.cross_alpha = np.zeros(0)
        if self.solute_elements:
            if len(self.solute_elements) != len(self.solute_xyz):
                raise ValueError("solute elements and coordinates do not match")
            self.solute_model = compile_zaff_seed_model(
                self.solute_elements,
                self.solute_xyz,
            )
            atom_parameters = tuple(self.solute_model["nonbonded_atoms"])
            self.solute_charges = np.asarray(
                [float(item["atomic_charge"]) for item in atom_parameters]
            )
            self.solute_widths_bohr = np.asarray(
                [
                    float(covalent_radius(int(atomic_number(symbol) or 0)) or 0.75)
                    * ANGSTROM_TO_BOHR
                    for symbol in self.solute_elements
                ]
            )
            water_rmin_half = (
                2.0 ** (1.0 / 6.0) * self.sigma / 2.0
            )
            self.cross_rmin = np.asarray(
                [
                    water_rmin_half + float(item["rmin_half_angstrom"])
                    for item in atom_parameters
                ]
            )
            water_epsilon_hartree = self.epsilon / HARTREE_TO_KCAL_PER_MOL
            self.cross_epsilon_hartree = np.sqrt(
                water_epsilon_hartree
                * np.asarray(
                    [float(item["epsilon_hartree"]) for item in atom_parameters]
                )
            )
            self.cross_alpha = np.asarray(
                [
                    exppe_from_minimum(
                        mie_minimum_derivatives(float(depth), float(radius), 12.0, 6.0)
                    ).alpha
                    for depth, radius in zip(
                        self.cross_epsilon_hartree,
                        self.cross_rmin,
                        strict=True,
                    )
                ]
            )
        self.xyz = np.asarray(
            [
                _water_geometry(pose[:3], pose[3:], self.reference)
                for pose in poses
            ]
        )
        self.water_fmm = (
            DynamicMolecularFMM(
                self.xyz,
                self.q,
                expansion_order=water_fmm_expansion_order,
                opening_angle=water_fmm_opening_angle,
                leaf_size=12,
            )
            if self.count >= int(water_fmm_minimum_molecules)
            else None
        )
        self.water_pair_list = DynamicCenterPairList(
            self.xyz[:, 0],
            cutoff=self.water_pair_cutoff,
        )
        self.water_electrostatic_backend = (
            "DIRECT" if self.water_fmm is None else self.water_fmm.backend
        )
        self.water_short_range_backend = (
            f"CELL_PAIR_LIST_SWITCH_{self.water_pair_switch:.3f}_"
            f"CUTOFF_{self.water_pair_cutoff:.3f}_ANGSTROM"
        )
        self.water_acceleration_audit = self._audit_water_acceleration(
            delta_tolerance_kcal=float(water_fmm_delta_tolerance_kcal),
            minimum_speedup=float(water_fmm_minimum_speedup),
            sample_count=int(water_fmm_audit_samples),
        )
        self.field = CPCMReactionField.compile(
            CPCMConfinement(
                center_bohr=np.zeros(3),
                semiaxes_bohr=self.axes * ANGSTROM_TO_BOHR,
                rotation=np.eye(3),
                dielectric=78.4,
                maximum_degree=maximum_degree,
            )
        )
        self.confinement = tip3p_fb_uvdw_confinement(
            np.zeros(3),
            self.axes * ANGSTROM_TO_BOHR,
            np.eye(3),
        )
        self.site_boundary = tip3p_fb_rigid_site_confinement(
            np.zeros(3),
            self.axes * ANGSTROM_TO_BOHR,
            np.eye(3),
        )
        self.flat_q = np.concatenate(
            (self.solute_charges, np.tile(self.q, self.count))
        )
        cpcm_coordinates = np.concatenate(
            (self.solute_xyz, self.xyz.reshape(-1, 3)), axis=0
        )
        self.moments = self.field.modal_moments(
            cpcm_coordinates * ANGSTROM_TO_BOHR,
            self.flat_q,
        )
        self.energy = self._full_energy()
        self.end_to_end_acceleration_audit = (
            self._audit_end_to_end_acceleration(
                delta_tolerance_kcal=float(water_fmm_delta_tolerance_kcal),
                minimum_speedup=float(end_to_end_minimum_speedup),
                sample_count=int(end_to_end_audit_samples),
            )
        )

    def _audit_end_to_end_acceleration(
        self,
        *,
        delta_tolerance_kcal: float,
        minimum_speedup: float,
        sample_count: int,
    ) -> dict[str, float | int]:
        if minimum_speedup <= 0.0 or sample_count < 4:
            raise ValueError("end-to-end acceleration audit controls are inconsistent")
        indices = np.linspace(
            0,
            self.count - 1,
            min(sample_count, self.count),
            dtype=int,
        )
        phase = np.arange(len(indices), dtype=float) + 1.0
        shifts = np.column_stack(
            (np.sin(phase), np.cos(1.3 * phase), np.sin(1.9 * phase))
        )
        shifts *= 0.04 / np.linalg.norm(shifts, axis=1)[:, None]
        candidates = []
        for index, shift in zip(indices, shifts, strict=True):
            molecule = self.xyz[index]
            candidate = None
            for scale in (1.0, -1.0, 0.5, -0.5, 0.25, -0.25):
                trial = molecule + scale * shift
                if self._inside(trial):
                    candidate = trial
                    break
            if candidate is None:
                center = molecule[0]
                norm = float(np.linalg.norm(center))
                inward = (
                    np.asarray((1.0, 0.0, 0.0))
                    if norm == 0.0
                    else -center / norm
                )
                for scale in (0.04, 0.02, 0.01, 0.005):
                    trial = molecule + scale * inward
                    if self._inside(trial):
                        candidate = trial
                        break
            candidates.append(molecule.copy() if candidate is None else candidate)

        def accelerated() -> np.ndarray:
            return np.asarray(
                [
                    self._candidate_energy(
                        candidate,
                        int(index),
                        self._pair_energy_delta(
                            candidate,
                            self.xyz[index],
                            int(index),
                        ),
                    )[0]
                    for index, candidate in zip(indices, candidates, strict=True)
                ]
            )

        def direct() -> np.ndarray:
            return np.asarray(
                [
                    self._candidate_energy(
                        candidate,
                        int(index),
                        self._pair_energy_direct(candidate, int(index))
                        - self._pair_energy_direct(
                            self.xyz[index],
                            int(index),
                        ),
                    )[0]
                    for index, candidate in zip(indices, candidates, strict=True)
                ]
            )

        audit = audit_accelerated_reference(
            accelerated,
            direct,
            maximum_error=delta_tolerance_kcal,
            minimum_speedup=minimum_speedup if self.water_fmm is not None else 0.0,
            repeats=3,
            unit="kcal/mol",
        )
        return {
            "sample_count": len(indices),
            "maximum_energy_error_kcal_per_mol": audit.maximum_absolute_error,
            "rms_energy_error_kcal_per_mol": audit.rms_error,
            "measured_speedup_over_direct": audit.measured_speedup,
        }

    def _audit_water_acceleration(
        self,
        *,
        delta_tolerance_kcal: float,
        minimum_speedup: float,
        sample_count: int,
    ) -> dict[str, float | int | str]:
        if (
            not math.isfinite(delta_tolerance_kcal)
            or delta_tolerance_kcal <= 0.0
            or not math.isfinite(minimum_speedup)
            or minimum_speedup <= 0.0
            or sample_count < 4
        ):
            raise ValueError("water acceleration audit controls are inconsistent")
        if self.water_fmm is None:
            return {
                "backend": "DIRECT_BELOW_THRESHOLD",
                "sample_count": 0,
                "maximum_delta_error_kcal_per_mol": 0.0,
                "rms_delta_error_kcal_per_mol": 0.0,
                "measured_speedup_over_direct": 1.0,
            }
        indices = np.linspace(
            0,
            self.count - 1,
            min(sample_count, self.count),
            dtype=int,
        )
        phases = np.arange(len(indices), dtype=float) + 1.0
        shifts = 0.05 * np.column_stack(
            (
                np.sin(phases),
                np.cos(1.7 * phases),
                np.sin(2.3 * phases + 0.2),
            )
        )
        shifts /= np.linalg.norm(shifts, axis=1)[:, None]
        shifts *= 0.05
        candidates = [
            self.xyz[index] + shift
            for index, shift in zip(indices, shifts, strict=True)
        ]

        def accelerated_deltas() -> np.ndarray:
            return np.asarray(
                [
                    self._pair_energy_delta(
                        candidate,
                        self.xyz[index],
                        int(index),
                    )
                    for index, candidate in zip(indices, candidates, strict=True)
                ]
            )

        def direct_deltas() -> np.ndarray:
            return np.asarray(
                [
                    self._pair_energy_direct(candidate, int(index))
                    - self._pair_energy_direct(self.xyz[index], int(index))
                    for index, candidate in zip(indices, candidates, strict=True)
                ]
            )

        audit = audit_accelerated_reference(
            accelerated_deltas,
            direct_deltas,
            maximum_error=delta_tolerance_kcal,
            minimum_speedup=minimum_speedup,
            repeats=3,
            unit="kcal/mol",
        )
        return {
            "backend": self.water_electrostatic_backend,
            "short_range_backend": self.water_short_range_backend,
            "sample_count": len(indices),
            "maximum_delta_error_kcal_per_mol": audit.maximum_absolute_error,
            "rms_delta_error_kcal_per_mol": audit.rms_error,
            "measured_speedup_over_direct": audit.measured_speedup,
        }

    def _inside(self, molecule: np.ndarray) -> bool:
        return (
            ellipsoidal_molecular_constraint_violation(
                np.asarray(molecule, dtype=float) * ANGSTROM_TO_BOHR,
                np.zeros(3),
                self.axes * ANGSTROM_TO_BOHR,
                np.eye(3),
            )
            == 0.0
        )

    def _pair_energy(self, molecule: np.ndarray, index: int) -> float:
        electrostatic = (
            self._direct_electrostatic_interaction(molecule, index)
            if self.water_fmm is None
            else COULOMB_KCAL_ANGSTROM_PER_MOL_E2
            * self.water_fmm.interaction_energy(molecule, index)
        )
        return electrostatic + self._pair_list_lj_energy(molecule, index)

    def _pair_energy_direct(self, molecule: np.ndarray, index: int) -> float:
        """Exact O(N) reference for validation of one local move."""

        return self._direct_electrostatic_interaction(
            molecule, index
        ) + self._direct_switched_lj_energy(molecule, index)

    def _pair_energy_delta(
        self,
        candidate: np.ndarray,
        reference: np.ndarray,
        index: int,
    ) -> float:
        if self.water_fmm is None:
            electrostatic = (
                self._direct_electrostatic_interaction(candidate, index)
                - self._direct_electrostatic_interaction(reference, index)
            )
        else:
            electrostatic = (
                COULOMB_KCAL_ANGSTROM_PER_MOL_E2
                * self.water_fmm.interaction_energy_difference(
                    candidate,
                    reference,
                    index,
                )
            )
        return electrostatic + (
            self._pair_list_lj_energy(candidate, index)
            - self._pair_list_lj_energy(reference, index)
        )

    def _direct_electrostatic_interaction(
        self,
        molecule: np.ndarray,
        index: int,
    ) -> float:
        other = np.concatenate((self.xyz[:index], self.xyz[index + 1 :]), axis=0)
        displacement = molecule[:, None, :] - other.reshape(1, -1, 3)
        distance = np.linalg.norm(displacement, axis=2)
        other_charges = np.tile(self.q, len(other))
        return COULOMB_KCAL_ANGSTROM_PER_MOL_E2 * float(
            np.sum(self.q[:, None] * other_charges[None, :] / distance)
        )

    def _switch_values(self, distance: np.ndarray) -> np.ndarray:
        values = np.ones_like(distance)
        values[distance >= self.water_pair_cutoff] = 0.0
        transition = (distance > self.water_pair_switch) & (
            distance < self.water_pair_cutoff
        )
        reduced = (
            distance[transition] - self.water_pair_switch
        ) / (self.water_pair_cutoff - self.water_pair_switch)
        values[transition] = (
            1.0
            - 10.0 * reduced**3
            + 15.0 * reduced**4
            - 6.0 * reduced**5
        )
        return values

    def _lj_from_indices(
        self,
        molecule: np.ndarray,
        indices: np.ndarray,
    ) -> float:
        if not len(indices):
            return 0.0
        oxygen_distance = np.linalg.norm(
            molecule[0] - self.xyz[indices, 0], axis=1
        )
        retained = oxygen_distance < self.water_pair_cutoff
        if not np.any(retained):
            return 0.0
        distance = oxygen_distance[retained]
        ratio6 = (self.sigma / distance) ** 6
        return 4.0 * self.epsilon * float(
            np.sum((ratio6**2 - ratio6) * self._switch_values(distance))
        )

    def _pair_list_lj_energy(self, molecule: np.ndarray, index: int) -> float:
        indices = self.water_pair_list.candidates(
            molecule[0],
            excluded_group=index,
        )
        return self._lj_from_indices(molecule, indices)

    def _direct_switched_lj_energy(self, molecule: np.ndarray, index: int) -> float:
        indices = np.concatenate(
            (
                np.arange(index, dtype=int),
                np.arange(index + 1, self.count, dtype=int),
            )
        )
        return self._lj_from_indices(molecule, indices)

    def _interaction_energy(
        self,
        molecule: np.ndarray,
        other: np.ndarray,
    ) -> float:
        displacement = molecule[:, None, :] - other.reshape(1, -1, 3)
        distance = np.linalg.norm(displacement, axis=2)
        other_charges = np.tile(self.q, len(other))
        coulomb = COULOMB_KCAL_ANGSTROM_PER_MOL_E2 * float(
            np.sum(self.q[:, None] * other_charges[None, :] / distance)
        )
        oxygen_distance = np.linalg.norm(molecule[0] - other[:, 0], axis=1)
        ratio6 = (self.sigma / oxygen_distance) ** 6
        lennard_jones = 4.0 * self.epsilon * float(
            np.sum(
                (ratio6**2 - ratio6)
                * self._switch_values(oxygen_distance)
            )
        )
        return coulomb + lennard_jones

    def _pair_gradient(self, molecule: np.ndarray, index: int) -> np.ndarray:
        if self.water_fmm is None:
            other = np.concatenate(
                (self.xyz[:index], self.xyz[index + 1 :]),
                axis=0,
            )
            other_sites = other.reshape(-1, 3)
            displacement = molecule[:, None, :] - other_sites[None, :, :]
            distance = np.linalg.norm(displacement, axis=2)
            other_charges = np.tile(self.q, self.count - 1)
            gradient = -COULOMB_KCAL_ANGSTROM_PER_MOL_E2 * np.sum(
                self.q[:, None, None]
                * other_charges[None, :, None]
                * displacement
                / distance[:, :, None] ** 3,
                axis=1,
            )
        else:
            _energy, gradient = self.water_fmm.interaction_energy_gradient(
                molecule,
                index,
            )
            gradient *= COULOMB_KCAL_ANGSTROM_PER_MOL_E2

        neighbors = self.water_pair_list.candidates(
            molecule[0],
            excluded_group=index,
        )
        if not len(neighbors):
            return gradient
        oxygen_displacement = molecule[0] - self.xyz[neighbors, 0]
        oxygen_distance2 = np.einsum(
            "ij,ij->i",
            oxygen_displacement,
            oxygen_displacement,
        )
        oxygen_distance = np.sqrt(oxygen_distance2)
        retained = oxygen_distance < self.water_pair_cutoff
        oxygen_displacement = oxygen_displacement[retained]
        oxygen_distance2 = oxygen_distance2[retained]
        oxygen_distance = oxygen_distance[retained]
        ratio6 = (self.sigma**2 / oxygen_distance2) ** 3
        switch = self._switch_values(oxygen_distance)
        switch_derivative = np.zeros_like(oxygen_distance)
        transition = oxygen_distance > self.water_pair_switch
        reduced = (
            oxygen_distance[transition] - self.water_pair_switch
        ) / (self.water_pair_cutoff - self.water_pair_switch)
        switch_derivative[transition] = (
            -30.0 * reduced**2
            + 60.0 * reduced**3
            - 30.0 * reduced**4
        ) / (self.water_pair_cutoff - self.water_pair_switch)
        radial_derivative = (
            24.0
            * self.epsilon
            * (ratio6 - 2.0 * ratio6**2)
            / oxygen_distance
            * switch
            + 4.0
            * self.epsilon
            * (ratio6**2 - ratio6)
            * switch_derivative
        )
        gradient[0] += np.sum(
            radial_derivative[:, None]
            * oxygen_displacement
            / oxygen_distance[:, None],
            axis=0,
        )
        return gradient

    def _uvdw_energy(self, molecule: np.ndarray) -> float:
        oxygen = (
            self.confinement.energy_single_type(
                molecule[:1] * ANGSTROM_TO_BOHR,
                TIP3P_FB_UVDW_TYPE,
            )
            * HARTREE_TO_KCAL_PER_MOL
        )
        site_barrier = (
            self.site_boundary.energy_single_type(
                molecule * ANGSTROM_TO_BOHR,
                TIP3P_FB_RIGID_SITE_BARRIER_TYPE,
            )
            * HARTREE_TO_KCAL_PER_MOL
        )
        return float(oxygen + site_barrier)

    def _solute_water_energy(self, molecule: np.ndarray) -> float:
        if not self.solute_elements:
            return 0.0
        displacement = molecule[:, None, :] - self.solute_xyz[None, :, :]
        distance_angstrom = np.linalg.norm(displacement, axis=2)
        if np.any(distance_angstrom <= 1.0e-12):
            return 1.0e12
        distance_bohr = distance_angstrom * ANGSTROM_TO_BOHR
        water_widths_bohr = np.asarray(
            [
                float(covalent_radius(8) or 0.66),
                float(covalent_radius(1) or 0.31),
                float(covalent_radius(1) or 0.31),
            ]
        ) * ANGSTROM_TO_BOHR
        beta = 1.0 / np.sqrt(
            2.0
            * (
                water_widths_bohr[:, None] ** 2
                + self.solute_widths_bohr[None, :] ** 2
            )
        )
        electrostatic = np.sum(
            self.q[:, None]
            * self.solute_charges[None, :]
            * erf(beta * distance_bohr)
            / distance_bohr
        )
        oxygen_distance = distance_angstrom[0]
        scaled = oxygen_distance / self.cross_rmin
        exp_full = np.exp(self.cross_alpha * (1.0 - scaled))
        exp_half = np.exp(0.5 * self.cross_alpha * (1.0 - scaled))
        polynomial = scaled**4 - 2.0 * scaled**2 + 3.0
        ratio = (0.72 * self.cross_rmin / oxygen_distance) ** 8
        vdw = np.sum(
            self.cross_epsilon_hartree
            * (exp_full - polynomial * exp_half)
            / (1.0 + ratio)
        )
        return float(electrostatic + vdw) * HARTREE_TO_KCAL_PER_MOL

    def _solute_water_gradient(self, molecule: np.ndarray) -> np.ndarray:
        if not self.solute_elements:
            return np.zeros((3, 3))
        displacement = molecule[:, None, :] - self.solute_xyz[None, :, :]
        distance_angstrom = np.linalg.norm(displacement, axis=2)
        distance_bohr = distance_angstrom * ANGSTROM_TO_BOHR
        unit = displacement / distance_angstrom[:, :, None]
        water_widths_bohr = np.asarray(
            [
                float(covalent_radius(8) or 0.66),
                float(covalent_radius(1) or 0.31),
                float(covalent_radius(1) or 0.31),
            ]
        ) * ANGSTROM_TO_BOHR
        beta = 1.0 / np.sqrt(
            2.0
            * (
                water_widths_bohr[:, None] ** 2
                + self.solute_widths_bohr[None, :] ** 2
            )
        )
        argument = beta * distance_bohr
        radial = (
            2.0
            * beta
            / math.sqrt(math.pi)
            * np.exp(-(argument**2))
            / distance_bohr
            - erf(argument) / distance_bohr**2
        )
        electrostatic = np.sum(
            self.q[:, None, None]
            * self.solute_charges[None, :, None]
            * radial[:, :, None]
            * unit,
            axis=1,
        )
        oxygen_distance = distance_angstrom[0]
        scaled = oxygen_distance / self.cross_rmin
        exp_full = np.exp(self.cross_alpha * (1.0 - scaled))
        exp_half = np.exp(0.5 * self.cross_alpha * (1.0 - scaled))
        polynomial = scaled**4 - 2.0 * scaled**2 + 3.0
        polynomial_derivative = 4.0 * scaled**3 - 4.0 * scaled
        ratio = (0.72 / scaled) ** 8
        numerator = exp_full - polynomial * exp_half
        numerator_derivative = (
            -self.cross_alpha * exp_full
            - polynomial_derivative * exp_half
            + 0.5 * self.cross_alpha * polynomial * exp_half
        )
        denominator = 1.0 + ratio
        denominator_derivative = -8.0 * ratio / scaled
        radial_vdw = (
            self.cross_epsilon_hartree
            / self.cross_rmin
            * (
                numerator_derivative * denominator
                - numerator * denominator_derivative
            )
            / denominator**2
        )
        gradient = electrostatic * ANGSTROM_TO_BOHR
        gradient[0] += np.sum(
            radial_vdw[:, None] * unit[0],
            axis=0,
        )
        return gradient * HARTREE_TO_KCAL_PER_MOL

    def pose_energy_gradient(
        self,
        index: int,
        pose: np.ndarray,
        *,
        molecule: np.ndarray | None = None,
        moments: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return exact translation/rotation-vector gradient for one rigid water."""

        values = np.asarray(pose, dtype=float).reshape(6)
        geometry = (
            _water_geometry(values[:3], values[3:], self.reference)
            if molecule is None
            else np.asarray(molecule, dtype=float).reshape(3, 3)
        )
        active_moments = self.moments if moments is None else np.asarray(moments, dtype=float)
        site_gradient = self._pair_gradient(geometry, int(index))
        site_gradient += self._solute_water_gradient(geometry)
        confinement = self.confinement.evaluate_single_type(
            geometry[:1] * ANGSTROM_TO_BOHR,
            TIP3P_FB_UVDW_TYPE,
        )
        site_gradient[0] += (
            confinement.gradient_hartree_per_bohr.reshape(1, 3)[0]
            * HARTREE_TO_KCAL_PER_MOL
            * ANGSTROM_TO_BOHR
        )
        site_boundary = self.site_boundary.evaluate_single_type(
            geometry * ANGSTROM_TO_BOHR,
            TIP3P_FB_RIGID_SITE_BARRIER_TYPE,
        )
        site_gradient += (
            site_boundary.gradient_hartree_per_bohr.reshape(3, 3)
            * HARTREE_TO_KCAL_PER_MOL
            * ANGSTROM_TO_BOHR
        )
        cpcm_gradient = self.field.reaction_gradient_from_modal_moments(
            geometry * ANGSTROM_TO_BOHR,
            self.q,
            active_moments,
        )
        site_gradient += (
            cpcm_gradient * HARTREE_TO_KCAL_PER_MOL * ANGSTROM_TO_BOHR
        )
        translation_gradient = np.sum(site_gradient, axis=0)
        relative = geometry - values[:3]
        spatial_torque_gradient = np.sum(np.cross(relative, site_gradient), axis=0)
        rotation_gradient = -(
            _so3_left_jacobian(values[3:]) @ spatial_torque_gradient
        )
        return np.concatenate((translation_gradient, rotation_gradient))

    def _cpcm_energy(self, moments: np.ndarray) -> float:
        return (
            self.field.reaction_energy_from_modal_moments(moments)
            * HARTREE_TO_KCAL_PER_MOL
        )

    def _full_energy(self) -> float:
        pair = 0.0
        for index in range(self.count):
            pair += 0.5 * self._pair_energy(self.xyz[index], index)
        confinement = sum(self._uvdw_energy(molecule) for molecule in self.xyz)
        solute = sum(self._solute_water_energy(molecule) for molecule in self.xyz)
        return pair + solute + confinement + self._cpcm_energy(self.moments)

    def audit_and_resynchronize(
        self,
        *,
        maximum_energy_correction_kcal: float,
        maximum_relative_moment_error: float = 5.0e-12,
        enforce_tolerance: bool = True,
    ) -> dict[str, float]:
        """Audit exact state, rebuild spatial data, and remove drift.

        A checkpoint resume sets ``enforce_tolerance=False`` because saved
        coordinates are authoritative while cached incremental moments and
        energy are disposable acceleration state. Periodic production audits
        remain strict and fail closed.
        """

        cpcm_coordinates = np.concatenate(
            (self.solute_xyz, self.xyz.reshape(-1, 3)),
            axis=0,
        )
        exact_moments = self.field.modal_moments(
            cpcm_coordinates * ANGSTROM_TO_BOHR,
            self.flat_q,
        )
        requested_moment_tolerance = float(maximum_relative_moment_error)
        corruption_limit = max(1.0e-6, 1.0e4 * requested_moment_tolerance)
        moment_audit = audit_incremental_state(
            self.moments,
            exact_moments,
            maximum_relative_error=(
                corruption_limit
                if enforce_tolerance
                else math.inf
            ),
            unit="CPCM modal moment",
        )
        water = 0.5 * sum(
            self._pair_energy_direct(self.xyz[index], index)
            for index in range(self.count)
        )
        exact_energy = (
            water
            + sum(self._solute_water_energy(molecule) for molecule in self.xyz)
            + sum(self._uvdw_energy(molecule) for molecule in self.xyz)
            + self._cpcm_energy(exact_moments)
        )
        correction = float(exact_energy - self.energy)
        if enforce_tolerance and abs(correction) > float(maximum_energy_correction_kcal):
            raise RuntimeError(
                "accelerated water energy drift failed consistency audit: "
                f"{correction:.6g} kcal/mol exceeds "
                f"{maximum_energy_correction_kcal:.6g}"
            )
        self.restore_state(self.xyz, exact_moments, exact_energy)
        return {
            "energy_correction_kcal_per_mol": correction,
            "maximum_absolute_modal_moment_error": (
                moment_audit.maximum_absolute_error
            ),
            "maximum_relative_modal_moment_error": (
                moment_audit.maximum_relative_error
            ),
            "moment_resynchronization_triggered": float(
                moment_audit.maximum_relative_error
                > requested_moment_tolerance
            ),
            "relative_modal_moment_corruption_limit": corruption_limit,
            "strict_gate": float(bool(enforce_tolerance)),
        }

    def propose(
        self,
        index: int,
        translation: np.ndarray,
        rotation_vector: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        candidate = _water_geometry(translation, rotation_vector, self.reference)
        if not self._inside(candidate):
            return None
        old = self.xyz[index]
        pair_delta = self._pair_energy_delta(candidate, old, index)
        return self._candidate_energy(candidate, index, pair_delta)

    def _candidate_energy(
        self,
        candidate: np.ndarray,
        index: int,
        pair_delta: float,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Complete one candidate energy from a supplied water-pair delta."""

        old = self.xyz[index]
        solute_delta = (
            self._solute_water_energy(candidate) - self._solute_water_energy(old)
        )
        uvdw_delta = self._uvdw_energy(candidate) - self._uvdw_energy(old)
        old_values = self.field.modal_values(old * ANGSTROM_TO_BOHR)
        new_values = self.field.modal_values(candidate * ANGSTROM_TO_BOHR)
        moment_delta = (new_values - old_values).T @ self.q
        new_moments = self.moments + moment_delta
        cpcm_delta = self._cpcm_energy(new_moments) - self._cpcm_energy(self.moments)
        return (
            self.energy + pair_delta + solute_delta + uvdw_delta + cpcm_delta,
            candidate,
            new_moments,
        )

    def propose_pair(
        self,
        indices: tuple[int, int],
        poses: tuple[np.ndarray, np.ndarray],
    ) -> tuple[float, tuple[np.ndarray, np.ndarray], np.ndarray] | None:
        """Evaluate an exact incremental two-water collective proposal."""

        left, right = (int(indices[0]), int(indices[1]))
        if left == right:
            raise ValueError("collective water indices must be distinct")
        candidates = tuple(
            _water_geometry(pose[:3], pose[3:], self.reference)
            for pose in poses
        )
        if any(not self._inside(candidate) for candidate in candidates):
            return None
        old_left = self.xyz[left]
        old_right = self.xyz[right]
        pair_delta = (
            self._pair_energy_delta(candidates[0], old_left, left)
            + self._pair_energy_delta(candidates[1], old_right, right)
            + self._interaction_energy(candidates[0], candidates[1][None, :, :])
            - self._interaction_energy(candidates[0], old_right[None, :, :])
            - self._interaction_energy(candidates[1], old_left[None, :, :])
            + self._interaction_energy(old_left, old_right[None, :, :])
        )
        local_delta = sum(
            self._solute_water_energy(candidate)
            - self._solute_water_energy(old)
            + self._uvdw_energy(candidate)
            - self._uvdw_energy(old)
            for candidate, old in zip(
                candidates,
                (old_left, old_right),
                strict=True,
            )
        )
        old_values = self.field.modal_values(
            np.concatenate((old_left, old_right), axis=0) * ANGSTROM_TO_BOHR
        )
        new_values = self.field.modal_values(
            np.concatenate(candidates, axis=0) * ANGSTROM_TO_BOHR
        )
        pair_charges = np.tile(self.q, 2)
        moment_delta = (new_values - old_values).T @ pair_charges
        new_moments = self.moments + moment_delta
        cpcm_delta = self._cpcm_energy(new_moments) - self._cpcm_energy(
            self.moments
        )
        return (
            self.energy + pair_delta + local_delta + cpcm_delta,
            candidates,
            new_moments,
        )

    def accept(
        self,
        index: int,
        candidate: np.ndarray,
        moments: np.ndarray,
        energy: float,
    ) -> None:
        self.xyz[index] = candidate
        if self.water_fmm is not None:
            self.water_fmm.update_group(index, candidate)
        self.water_pair_list.update_group(index, candidate[0])
        self.moments = moments
        self.energy = float(energy)

    def accept_pair(
        self,
        indices: tuple[int, int],
        candidates: tuple[np.ndarray, np.ndarray],
        moments: np.ndarray,
        energy: float,
    ) -> None:
        self.xyz[int(indices[0])] = candidates[0]
        self.xyz[int(indices[1])] = candidates[1]
        if self.water_fmm is not None:
            self.water_fmm.update_group(int(indices[0]), candidates[0])
            self.water_fmm.update_group(int(indices[1]), candidates[1])
        self.water_pair_list.update_group(int(indices[0]), candidates[0][0])
        self.water_pair_list.update_group(int(indices[1]), candidates[1][0])
        self.moments = moments
        self.energy = float(energy)

    def restore_state(
        self,
        xyz_angstrom: np.ndarray,
        moments: np.ndarray,
        energy_kcal_per_mol: float,
    ) -> None:
        """Restore a checkpoint while rebuilding every persistent spatial index."""

        xyz = np.asarray(xyz_angstrom, dtype=float)
        accumulated = np.asarray(moments, dtype=float).reshape(-1)
        energy = float(energy_kcal_per_mol)
        if (
            xyz.shape != self.xyz.shape
            or np.any(~np.isfinite(xyz))
            or accumulated.shape != self.moments.shape
            or np.any(~np.isfinite(accumulated))
            or not math.isfinite(energy)
            or any(not self._inside(molecule) for molecule in xyz)
        ):
            raise ValueError("restored Monte Carlo evaluator state is inconsistent")
        self.xyz = xyz.copy()
        if self.water_fmm is not None:
            self.water_fmm.reset_coordinates(self.xyz)
        self.water_pair_list.reset_centers(self.xyz[:, 0])
        self.moments = accumulated.copy()
        self.energy = energy


def run_replica(args: argparse.Namespace) -> None:
    if args.report_every_sweeps < 1:
        raise ValueError("--report-every-sweeps must be positive")
    if args.report_every_moves < 1:
        raise ValueError("--report-every-moves must be positive")
    if args.checkpoint_every_moves < 1:
        raise ValueError("--checkpoint-every-moves must be positive")
    if args.multiple_try_count < 1:
        raise ValueError("--multiple-try-count must be positive")
    if not 0.0 <= args.force_bias_fraction <= 1.0:
        raise ValueError("--force-bias-fraction must lie in [0, 1]")
    if args.force_drift_limit <= 0.0:
        raise ValueError("--force-drift-limit must be positive")
    if not 0.0 <= args.collective_fraction <= 1.0:
        raise ValueError("--collective-fraction must lie in [0, 1]")
    if args.collective_scale <= 0.0:
        raise ValueError("--collective-scale must be positive")
    if (
        not math.isfinite(args.maximum_initial_dipole_random_walk_ratio)
        or args.maximum_initial_dipole_random_walk_ratio <= 0.0
    ):
        raise ValueError(
            "--maximum-initial-dipole-random-walk-ratio must be positive"
        )
    replica_temperatures = np.asarray(
        args.replica_exchange_temperatures,
        dtype=float,
    )
    if len(replica_temperatures) and (
        np.any(~np.isfinite(replica_temperatures))
        or np.any(replica_temperatures <= 0.0)
        or np.any(np.diff(replica_temperatures) < 0.0)
        or not 0 <= args.replica_index < len(replica_temperatures)
        or args.replica_exchange_directory is None
        or args.replica_exchange_every_sweeps < 1
        or args.replica_exchange_timeout <= 0.0
    ):
        raise ValueError("replica-exchange ladder or process settings are invalid")
    if args.anneal_sweeps_per_stage < 1:
        raise ValueError("--anneal-sweeps-per-stage must be positive")
    if any(
        not math.isfinite(float(temperature)) or float(temperature) <= 0.0
        for temperature in args.anneal_temperatures
    ):
        raise ValueError("--anneal-temperatures must be finite and positive")
    if any(
        left <= right
        for left, right in zip(
            args.anneal_temperatures,
            args.anneal_temperatures[1:],
            strict=False,
        )
    ):
        raise ValueError("--anneal-temperatures must be strictly decreasing")
    if args.padding <= 0.0 or args.number_density <= 0.0:
        raise ValueError("solvent padding and number density must be positive")
    if not 0.0 < args.density_tolerance < 1.0:
        raise ValueError("density tolerance must lie between zero and one")
    if args.density_compensation_iterations < 1:
        raise ValueError("density compensation needs at least one iteration")
    if args.state_audit_every_sweeps < 1:
        raise ValueError("--state-audit-every-sweeps must be positive")
    if (
        not math.isfinite(args.maximum_state_energy_correction)
        or args.maximum_state_energy_correction <= 0.0
    ):
        raise ValueError("--maximum-state-energy-correction must be positive")
    if (
        not math.isfinite(args.maximum_relative_moment_error)
        or args.maximum_relative_moment_error <= 0.0
    ):
        raise ValueError("--maximum-relative-moment-error must be positive")
    if (
        args.water_fmm_minimum_molecules < 1
        or args.water_fmm_expansion_order not in (1, 2, 3, 4)
        or not 0.0 < args.water_fmm_opening_angle < 1.0
        or not 0.0 < args.water_pair_switch < args.water_pair_cutoff
        or args.water_fmm_delta_tolerance <= 0.0
        or args.water_fmm_minimum_speedup <= 0.0
        or args.water_fmm_audit_samples < 4
        or args.end_to_end_minimum_speedup <= 0.0
        or args.end_to_end_audit_samples < 4
    ):
        raise ValueError("water FMM/pair-list controls are inconsistent")
    axes = np.asarray(args.axes, dtype=float)
    if args.initial_archive is not None and args.initialization == "ice-ic":
        raise ValueError("--initial-archive and --initialization ice-ic are exclusive")
    if args.initial_archive is not None and args.solute_xyz is not None:
        raise ValueError("archive initialization currently supports pure water only")
    solute_elements: tuple[str, ...] = ()
    solute_coordinates = None
    excluded_distances = None
    ice_build = None
    if args.solute_xyz is not None:
        solute_elements, solute_coordinates = _read_xyz(args.solute_xyz)
        if args.initialization == "ice-ic":
            initialization_seed = (
                args.seed if args.initialization_seed is None else args.initialization_seed
            )
            ice_build = build_tip3p_fb_ice_shell(
                solute_elements,
                solute_coordinates,
                specification=IceShellSpecification(
                    padding_angstrom=args.padding,
                    target_number_density_angstrom3=args.number_density,
                    density_tolerance_fraction=args.density_tolerance,
                    density_compensation_max_iterations=(
                        args.density_compensation_iterations
                    ),
                    seed=initialization_seed,
                ),
            )
            solute_coordinates = ice_build.solute_coordinates_angstrom
            axes = ice_build.semiaxes_angstrom
            args.waters = len(ice_build.water_poses_angstrom_radian)
        water_rmin_half = (
            2.0 ** (1.0 / 6.0)
            * tip3p_fb_parameters().oxygen_sigma_angstrom
            / 2.0
        )
        excluded_distances = np.asarray(
            [
                water_rmin_half
                + float(covalent_radius(int(atomic_number(symbol) or 0)) or 0.75)
                for symbol in solute_elements
            ]
        )
        if np.max(np.linalg.norm(solute_coordinates / axes, axis=1)) >= 0.90:
            raise ValueError("centered solute does not fit safely inside the ellipsoid")
    elif args.initialization == "ice-ic":
        initialization_seed = (
            args.seed if args.initialization_seed is None else args.initialization_seed
        )
        ice_build = build_tip3p_fb_ice_ellipsoid(
            axes,
            specification=IceShellSpecification(
                target_number_density_angstrom3=args.number_density,
                density_tolerance_fraction=args.density_tolerance,
                density_compensation_max_iterations=(
                    args.density_compensation_iterations
                ),
                seed=initialization_seed,
            ),
        )
        args.waters = len(ice_build.water_poses_angstrom_radian)
    archive_reference = None
    archive_frame_index = None
    archive_sample_step = None
    if args.initial_archive is not None:
        archive_reference, archive_frame_index, archive_sample_step = (
            _load_initial_rigid_frame(
                args.initial_archive,
                args.initial_frame_index,
                expected_waters=args.waters,
                expected_axes_angstrom=axes,
            )
        )
    output = Path(args.output)
    checkpoint_path = (
        output.with_suffix(".partial")
        if args.checkpoint_path is None
        else Path(args.checkpoint_path)
    )
    progress_path = output.with_suffix(".progress.json")
    configuration = _checkpoint_configuration(
        args,
        axes,
        solute_elements,
        solute_coordinates,
    )
    resume_path = args.resume_from
    if resume_path is None and args.resume and checkpoint_path.exists():
        resume_path = checkpoint_path
    checkpoint = (
        None
        if resume_path is None
        else _load_checkpoint(Path(resume_path), configuration)
    )
    if checkpoint is None:
        if archive_reference is not None:
            reference = archive_reference
        elif ice_build is None:
            reference, _centers = _initial_pose_vector(
                args.waters,
                axes,
                args.seed,
                excluded_coordinates=solute_coordinates,
                excluded_distances=excluded_distances,
            )
        else:
            reference = ice_build.water_poses_angstrom_radian.reshape(-1)
    else:
        strategy_state = checkpoint["strategy"]
        assert isinstance(strategy_state, dict)
        reference = np.asarray(strategy_state["current"], dtype=float)[0]
    poses = reference.reshape(args.waters, 6)
    reference_geometry = (
        tip3p_fb_parameters().reference_geometry_bohr() / ANGSTROM_TO_BOHR
    )
    initial_frame = np.asarray(
        [
            _water_geometry(pose[:3], pose[3:], reference_geometry)
            for pose in poses
        ]
    )
    initial_dipole_audit = _initial_dipole_audit(initial_frame)
    if (
        initial_dipole_audit["random_walk_ratio"]
        > args.maximum_initial_dipole_random_walk_ratio
    ):
        raise RuntimeError(
            "initial solvent polarization exceeds the fail-closed random-walk "
            f"limit: {initial_dipole_audit['random_walk_ratio']:.6g} > "
            f"{args.maximum_initial_dipole_random_walk_ratio:.6g}"
        )
    evaluator = Tip3pFbEllipsoidEnergy(
        poses,
        axes,
        args.maximum_degree,
        solute_elements=solute_elements,
        solute_coordinates_angstrom=solute_coordinates,
        water_fmm_minimum_molecules=args.water_fmm_minimum_molecules,
        water_fmm_opening_angle=args.water_fmm_opening_angle,
        water_fmm_expansion_order=args.water_fmm_expansion_order,
        water_pair_switch_angstrom=args.water_pair_switch,
        water_pair_cutoff_angstrom=args.water_pair_cutoff,
        water_fmm_delta_tolerance_kcal=args.water_fmm_delta_tolerance,
        water_fmm_minimum_speedup=args.water_fmm_minimum_speedup,
        water_fmm_audit_samples=args.water_fmm_audit_samples,
        end_to_end_minimum_speedup=args.end_to_end_minimum_speedup,
        end_to_end_audit_samples=args.end_to_end_audit_samples,
    )
    preflight_payload = {
        "event": "preflight_complete",
        "output": str(output),
        "waters": int(args.waters),
        "axes_angstrom": axes.tolist(),
        "initialization": (
            "archive" if args.initial_archive is not None else args.initialization
        ),
        "initial_archive": (
            None if args.initial_archive is None else str(args.initial_archive)
        ),
        "initial_archive_frame_index": archive_frame_index,
        "initial_archive_sample_step": archive_sample_step,
        "initial_dipole": initial_dipole_audit,
        "initial_energy_kcal_per_mol": float(evaluator.energy),
        "water_acceleration_audit": evaluator.water_acceleration_audit,
        "end_to_end_acceleration_audit": evaluator.end_to_end_acceleration_audit,
    }
    if args.preflight_only:
        _atomic_write_json(progress_path, preflight_payload)
        print(json.dumps(preflight_payload, sort_keys=True), flush=True)
        return
    bounds = []
    blocks = []
    block_water_indices = []
    for index in range(args.waters):
        start = 6 * index
        bounds.extend(
            [
                (-axes[0], axes[0]),
                (-axes[1], axes[1]),
                (-axes[2], axes[2]),
                (-math.pi, math.pi),
                (-math.pi, math.pi),
                (-math.pi, math.pi),
            ]
        )
        blocks.extend(
            (
                ProposalBlock(
                    f"water-{index:04d}-translate",
                    tuple(range(start, start + 3)),
                    kind="translation",
                    scale=args.move_scale if args.translation_scale is None else args.translation_scale,
                    weight=args.translation_weight,
                    target_acceptance=0.40,
                    adaptation_group="water-translation",
                ),
                ProposalBlock(
                    f"water-{index:04d}-rotate",
                    tuple(range(start + 3, start + 6)),
                    kind="rotation",
                    scale=args.move_scale if args.rotation_scale is None else args.rotation_scale,
                    weight=args.rotation_weight,
                    target_acceptance=0.40,
                    adaptation_group="water-rotation",
                ),
                ProposalBlock(
                    f"water-{index:04d}-rigid",
                    tuple(range(start, start + 6)),
                    kind="rigid-body",
                    scale=args.move_scale if args.coupled_scale is None else args.coupled_scale,
                    weight=args.coupled_weight,
                    target_acceptance=0.30,
                    adaptation_group="water-rigid",
                ),
            )
        )
        block_water_indices.extend((index, index, index))
    anneal_sweeps = len(args.anneal_temperatures) * args.anneal_sweeps_per_stage
    total_warmup_sweeps = anneal_sweeps + args.warmup_sweeps
    total_sweeps = total_warmup_sweeps + args.production_sweeps
    attempted_moves = total_sweeps * args.waters
    initial_temperature = (
        float(args.anneal_temperatures[0])
        if args.anneal_temperatures
        else float(args.temperature)
    )
    strategy = MonteCarloStrategy(
        reference,
        bounds,
        walkers=1,
        steps=attempted_moves + 1,
        temperature_hartree=(
            KB_KCAL_PER_MOL_K * initial_temperature / HARTREE_TO_KCAL_PER_MOL
        ),
        proposal="blocked",
        proposal_blocks=blocks,
        warmup_steps=total_warmup_sweeps * args.waters,
        adaptation_rate=0.35,
        seed=args.seed,
    )
    if checkpoint is None:
        frames: list[np.ndarray] = []
        sample_temperature_slots: list[int] = []
        sweep_energy: list[float] = []
        sweep_acceptance: list[float] = []
        state_audits: list[dict[str, float | int]] = []
        elapsed_before = 0.0
        initial = strategy.propose()[0]
        strategy.update(
            (
                PointEvaluation(
                    initial.point_id,
                    evaluator.energy / HARTREE_TO_KCAL_PER_MOL,
                ),
            )
        )
        accepted_before = strategy.accepted
        attempted_before = strategy.attempted
    else:
        strategy.load_state_dict(checkpoint["strategy"])  # type: ignore[arg-type]
        if strategy.step > strategy.steps:
            raise ValueError(
                "requested production horizon ends before the checkpoint state"
            )
        evaluator.restore_state(
            np.asarray(checkpoint["evaluator_xyz"], dtype=float),
            np.asarray(checkpoint["evaluator_moments"], dtype=float),
            float(checkpoint["evaluator_energy"]),
        )
        frames = checkpoint["frames"]  # type: ignore[assignment]
        sample_temperature_slots = checkpoint[  # type: ignore[assignment]
            "sample_temperature_slots"
        ]
        sweep_energy = checkpoint["sweep_energy"]  # type: ignore[assignment]
        sweep_acceptance = checkpoint["sweep_acceptance"]  # type: ignore[assignment]
        state_audits = checkpoint["state_audits"]  # type: ignore[assignment]
        resume_audit = evaluator.audit_and_resynchronize(
            maximum_energy_correction_kcal=(
                args.maximum_state_energy_correction
            ),
            maximum_relative_moment_error=(
                args.maximum_relative_moment_error
            ),
            enforce_tolerance=False,
        )
        resume_audit["sweep"] = max(0, strategy.step - 1) // args.waters
        state_audits.append(resume_audit)
        current_hartree = evaluator.energy / HARTREE_TO_KCAL_PER_MOL
        strategy.energies[0] = current_hartree
        strategy.physical_energies[0] = current_hartree
        accepted_before = int(checkpoint["accepted_before"])
        attempted_before = int(checkpoint["attempted_before"])
        elapsed_before = float(checkpoint["elapsed_seconds"])
        print(
            json.dumps(
                {
                    "event": "resumed",
                    "checkpoint": str(resume_path),
                    "completed_moves": strategy.step - 1,
                    "total_moves": attempted_moves,
                    "saved_frames": len(frames),
                    "elapsed_seconds_before_restart": elapsed_before,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    start_time = time.perf_counter()
    replica_temperature_slot = (
        int(args.replica_index)
        if checkpoint is None
        else int(checkpoint["replica_temperature_slot"])
    )

    def elapsed_seconds() -> float:
        return elapsed_before + time.perf_counter() - start_time

    def active_temperature() -> tuple[float, str]:
        completed_sweeps = max(0, strategy.step - 1) // args.waters
        if completed_sweeps < anneal_sweeps:
            stage = completed_sweeps // args.anneal_sweeps_per_stage
            return float(args.anneal_temperatures[stage]), f"anneal-{stage + 1}"
        if completed_sweeps < total_warmup_sweeps:
            return float(args.temperature), "equilibration"
        if len(replica_temperatures):
            return (
                float(replica_temperatures[replica_temperature_slot]),
                "production-exchange",
            )
        return float(args.temperature), "production"

    def apply_active_temperature() -> tuple[float, str]:
        temperature, phase = active_temperature()
        temperature_hartree = (
            KB_KCAL_PER_MOL_K * temperature / HARTREE_TO_KCAL_PER_MOL
        )
        strategy.temperature_hartree = temperature_hartree
        strategy.temperatures_hartree[:] = temperature_hartree
        return temperature, phase

    def progress_payload(event: str) -> dict[str, object]:
        completed_moves = max(0, strategy.step - 1)
        temperature, phase = active_temperature()
        return {
            "event": event,
            "completed_moves": completed_moves,
            "total_moves": attempted_moves,
            "phase": phase,
            "temperature_kelvin": temperature,
            "completed_sweeps": completed_moves // args.waters,
            "current_sweep_fraction": (completed_moves % args.waters) / args.waters,
            "energy_kcal_per_mol": evaluator.energy,
            "acceptance": strategy.acceptance_rate,
            "saved_frames": len(frames),
            "elapsed_seconds": elapsed_seconds(),
        }

    def write_checkpoint() -> None:
        _atomic_savez(
            checkpoint_path,
            schema=np.asarray(CHECKPOINT_SCHEMA),
            configuration_json=np.asarray(
                json.dumps(configuration, sort_keys=True, separators=(",", ":"))
            ),
            strategy_json=np.asarray(
                json.dumps(strategy.state_dict(), sort_keys=True, separators=(",", ":"))
            ),
            evaluator_xyz_angstrom=evaluator.xyz,
            evaluator_moments=evaluator.moments,
            evaluator_energy_kcal_per_mol=evaluator.energy,
            frames_angstrom=np.asarray(frames),
            sweep_energy_kcal_per_mol=np.asarray(sweep_energy),
            sweep_acceptance=np.asarray(sweep_acceptance),
            state_audits_json=np.asarray(
                json.dumps(state_audits, sort_keys=True, separators=(",", ":"))
            ),
            sample_temperature_slots=np.asarray(
                sample_temperature_slots,
                dtype=np.int64,
            ),
            replica_temperature_slot=np.asarray(
                replica_temperature_slot,
                dtype=np.int64,
            ),
            accepted_before=accepted_before,
            attempted_before=attempted_before,
            elapsed_seconds=elapsed_seconds(),
        )

    while not strategy.complete:
        temperature_kelvin, _phase = apply_active_temperature()
        proposal = strategy.propose_arrays()
        if not proposal:
            continue
        point_id, point_values = proposal[0]
        block_index = int(strategy.selected_blocks[0])
        index = block_water_indices[block_index]
        values = np.asarray(point_values, dtype=float).reshape(args.waters, 6)
        block = blocks[block_index]
        collective_indices = None
        collective_candidates = None
        use_collective = strategy.rng.random() < args.collective_fraction
        use_force_bias = strategy.rng.random() < args.force_bias_fraction
        if use_collective:
            source_values = strategy.current[0].reshape(args.waters, 6).copy()
            neighbors = _water_hydrogen_bond_neighbors(evaluator.xyz, index)
            if len(neighbors):
                partner = int(strategy.rng.choice(neighbors))
                collective_indices = (index, partner)
                pair_poses = _collective_pair_poses(
                    strategy.rng,
                    source_values,
                    collective_indices,
                    scale=args.collective_scale,
                )
                pair_trial = evaluator.propose_pair(
                    collective_indices,
                    pair_poses,
                )
                if pair_trial is not None:
                    energy_kcal, collective_candidates, candidate_moments = pair_trial
                    candidate_frame = evaluator.xyz.copy()
                    candidate_frame[index] = collective_candidates[0]
                    candidate_frame[partner] = collective_candidates[1]
                    reverse_neighbors = _water_hydrogen_bond_neighbors(
                        candidate_frame,
                        index,
                    )
                    if partner in reverse_neighbors:
                        values = source_values
                        values[index] = pair_poses[0]
                        values[partner] = pair_poses[1]
                        strategy.override_blocked_candidate(
                            0,
                            values.reshape(-1),
                            log_hastings_correction=math.log(
                                len(neighbors) / len(reverse_neighbors)
                            ),
                        )
                        trial = (
                            energy_kcal,
                            collective_candidates,
                            candidate_moments,
                        )
                    else:
                        trial = None
                else:
                    trial = None
            else:
                trial = None
            if trial is None:
                collective_indices = None
                collective_candidates = None
                values = source_values
                strategy.override_blocked_candidate(
                    0,
                    values.reshape(-1),
                    log_hastings_correction=0.0,
                )
        elif use_force_bias:
            source_values = strategy.current[0].reshape(args.waters, 6).copy()
            source_pose = source_values[index].copy()
            local_indices = (
                np.arange(3)
                if block.kind == "linear"
                else np.arange(3, 6)
                if block.kind == "rotation"
                else np.arange(6)
            )
            scale = float(strategy.block_scales[block_index])
            thermal_energy = KB_KCAL_PER_MOL_K * temperature_kelvin
            current_gradient = evaluator.pose_energy_gradient(index, source_pose)
            current_drift = -0.5 * scale**2 * current_gradient[local_indices] / thermal_energy
            current_drift = np.clip(
                current_drift,
                -args.force_drift_limit * scale,
                args.force_drift_limit * scale,
            )
            forward_mean = source_pose[local_indices] + current_drift
            selected_pose = source_pose.copy()
            selected_pose[local_indices] = forward_mean + strategy.rng.normal(
                0.0,
                scale,
                len(local_indices),
            )
            trial = evaluator.propose(index, selected_pose[:3], selected_pose[3:])
            if trial is not None:
                energy_kcal, candidate_geometry, candidate_moments = trial
                proposed_gradient = evaluator.pose_energy_gradient(
                    index,
                    selected_pose,
                    molecule=candidate_geometry,
                    moments=candidate_moments,
                )
                reverse_drift = (
                    -0.5
                    * scale**2
                    * proposed_gradient[local_indices]
                    / thermal_energy
                )
                reverse_drift = np.clip(
                    reverse_drift,
                    -args.force_drift_limit * scale,
                    args.force_drift_limit * scale,
                )
                reverse_mean = selected_pose[local_indices] + reverse_drift
                forward_log_density = -0.5 * float(
                    np.sum(
                        (
                            (selected_pose[local_indices] - forward_mean)
                            / scale
                        )
                        ** 2
                    )
                )
                reverse_log_density = -0.5 * float(
                    np.sum(
                        ((source_pose[local_indices] - reverse_mean) / scale) ** 2
                    )
                )
                values = source_values
                values[index] = selected_pose
                strategy.override_blocked_candidate(
                    0,
                    values.reshape(-1),
                    log_hastings_correction=(
                        reverse_log_density - forward_log_density
                    ),
                )
            else:
                values = source_values
                strategy.override_blocked_candidate(
                    0,
                    values.reshape(-1),
                    log_hastings_correction=0.0,
                )
        elif args.multiple_try_count > 1:
            source_pose = strategy.current[0].reshape(args.waters, 6)[index].copy()
            forward_poses = _symmetric_pose_trials(
                strategy.rng,
                source_pose,
                kind=block.kind,
                scale=float(strategy.block_scales[block_index]),
                count=args.multiple_try_count,
            )
            forward_trials = [
                evaluator.propose(index, pose[:3], pose[3:])
                for pose in forward_poses
            ]
            forward_energies = np.asarray(
                [
                    np.inf if candidate is None else float(candidate[0])
                    for candidate in forward_trials
                ]
            )
            if np.any(np.isfinite(forward_energies)):
                thermal_energy = KB_KCAL_PER_MOL_K * temperature_kelvin
                forward_log_weights = -forward_energies / thermal_energy
                chosen = select_log_weighted(
                    forward_log_weights,
                    rng=strategy.rng,
                )
                selected_pose = forward_poses[chosen]
                trial = forward_trials[chosen]
                assert trial is not None
                reverse_poses = _symmetric_pose_trials(
                    strategy.rng,
                    selected_pose,
                    kind=block.kind,
                    scale=float(strategy.block_scales[block_index]),
                    count=args.multiple_try_count - 1,
                )
                reverse_trials = [
                    evaluator.propose(index, pose[:3], pose[3:])
                    for pose in reverse_poses
                ]
                reverse_energies = np.asarray(
                    [evaluator.energy]
                    + [
                        np.inf if candidate is None else float(candidate[0])
                        for candidate in reverse_trials
                    ]
                )
                log_acceptance = multiple_try_log_acceptance(
                    forward_log_weights,
                    -reverse_energies / thermal_energy,
                )
                correction = metropolis_correction_from_log_acceptance(
                    log_acceptance,
                    current_energy=evaluator.energy,
                    proposed_energy=float(trial[0]),
                    temperature=thermal_energy,
                )
                values = strategy.current[0].reshape(args.waters, 6).copy()
                values[index] = selected_pose
                strategy.override_blocked_candidate(
                    0,
                    values.reshape(-1),
                    log_hastings_correction=correction,
                )
            else:
                trial = None
                values = strategy.current[0].reshape(args.waters, 6).copy()
                strategy.override_blocked_candidate(
                    0,
                    values.reshape(-1),
                    log_hastings_correction=0.0,
                )
        else:
            trial = evaluator.propose(index, values[index, :3], values[index, 3:])
        if trial is None:
            energy_kcal = evaluator.energy + 1.0e6
            candidate = None
            moments = None
        else:
            energy_kcal, candidate, moments = trial
        strategy.update(
            (PointEvaluation(point_id, energy_kcal / HARTREE_TO_KCAL_PER_MOL),)
        )
        if (
            collective_indices is not None
            and collective_candidates is not None
            and all(
                np.allclose(
                    strategy.current[0, 6 * water : 6 * water + 6],
                    values[water],
                    atol=1.0e-12,
                    rtol=0.0,
                )
                for water in collective_indices
            )
        ):
            assert moments is not None
            evaluator.accept_pair(
                collective_indices,
                collective_candidates,
                moments,
                energy_kcal,
            )
        elif candidate is not None and np.allclose(
            strategy.current[0, 6 * index : 6 * index + 6],
            values[index],
            atol=1.0e-12,
            rtol=0.0,
        ):
            assert moments is not None
            evaluator.accept(index, candidate, moments, energy_kcal)
        completed_moves = strategy.step - 1
        if completed_moves > 0 and completed_moves % args.waters == 0:
            sweep = completed_moves // args.waters
            if sweep % args.state_audit_every_sweeps == 0:
                audit = evaluator.audit_and_resynchronize(
                    maximum_energy_correction_kcal=(
                        args.maximum_state_energy_correction
                    ),
                    maximum_relative_moment_error=(
                        args.maximum_relative_moment_error
                    ),
                )
                audit["sweep"] = sweep
                state_audits.append(audit)
                current_hartree = evaluator.energy / HARTREE_TO_KCAL_PER_MOL
                strategy.energies[0] = current_hartree
                strategy.physical_energies[0] = current_hartree
            sweep_energy.append(evaluator.energy)
            accepted_now = strategy.accepted
            attempted_now = strategy.attempted
            sweep_acceptance.append(
                (accepted_now - accepted_before)
                / max(1, attempted_now - attempted_before)
            )
            accepted_before = accepted_now
            attempted_before = attempted_now
            if (
                len(replica_temperatures)
                and sweep > total_warmup_sweeps
                and (sweep - total_warmup_sweeps)
                % args.replica_exchange_every_sweeps
                == 0
            ):
                exchange_round = (
                    (sweep - total_warmup_sweeps)
                    // args.replica_exchange_every_sweeps
                    - 1
                )
                replica_temperature_slot, _changed = (
                    _filesystem_replica_label_exchange(
                    Path(args.replica_exchange_directory),
                    round_index=exchange_round,
                    process_index=args.replica_index,
                    temperature_slot=replica_temperature_slot,
                    temperatures_kelvin=replica_temperatures,
                    energy_kcal_per_mol=evaluator.energy,
                    timeout_seconds=args.replica_exchange_timeout,
                    seed=args.seed,
                )
                )
            if (
                sweep > total_warmup_sweeps
                and (sweep - total_warmup_sweeps) % args.sample_every_sweeps == 0
            ):
                frames.append(evaluator.xyz.copy())
                sample_temperature_slots.append(replica_temperature_slot)
            if sweep == 1 or sweep % args.report_every_sweeps == 0:
                sweep_progress = progress_payload("sweep")
                sweep_progress["last_sweep_acceptance"] = sweep_acceptance[-1]
                _atomic_write_json(progress_path, sweep_progress)
                print(json.dumps(sweep_progress, sort_keys=True), flush=True)
        if (
            completed_moves > 0
            and completed_moves % args.checkpoint_every_moves == 0
        ):
            write_checkpoint()
        if completed_moves == 1 or completed_moves % args.report_every_moves == 0:
            progress = progress_payload("progress")
            _atomic_write_json(progress_path, progress)
            print(json.dumps(progress, sort_keys=True), flush=True)
    write_checkpoint()
    _atomic_savez(
        output,
        frames_angstrom=np.asarray(frames),
        sample_temperature_slots=np.asarray(
            sample_temperature_slots,
            dtype=np.int64,
        ),
        sample_temperature_kelvin=(
            np.full(len(frames), args.temperature, dtype=float)
            if not len(replica_temperatures)
            else replica_temperatures[
                np.asarray(sample_temperature_slots, dtype=np.int64)
            ]
        ),
        sweep_energy_kcal_per_mol=np.asarray(sweep_energy),
        sweep_acceptance=np.asarray(sweep_acceptance),
        state_audits_json=np.asarray(
            json.dumps(state_audits, sort_keys=True, separators=(",", ":"))
        ),
        block_scales=np.asarray(strategy.block_scales),
        block_attempted=np.asarray(strategy.block_attempted),
        block_accepted=np.asarray(strategy.block_accepted),
        block_translation_esjd=np.asarray(strategy.block_translation_esjd),
        block_rotation_esjd=np.asarray(strategy.block_rotation_esjd),
        multiple_try_count=args.multiple_try_count,
        force_bias_fraction=args.force_bias_fraction,
        force_drift_limit=args.force_drift_limit,
        collective_fraction=args.collective_fraction,
        collective_scale=args.collective_scale,
        water_electrostatic_backend=evaluator.water_electrostatic_backend,
        water_short_range_backend=evaluator.water_short_range_backend,
        water_acceleration_audit_json=np.asarray(
            json.dumps(
                evaluator.water_acceleration_audit,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        end_to_end_acceleration_audit_json=np.asarray(
            json.dumps(
                evaluator.end_to_end_acceleration_audit,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        axes_angstrom=axes,
        temperature_kelvin=args.temperature,
        replica_temperature_kelvin=(
            args.temperature
            if not len(replica_temperatures)
            else replica_temperatures[replica_temperature_slot]
        ),
        final_replica_temperature_slot=replica_temperature_slot,
        replica_index=args.replica_index,
        anneal_temperatures_kelvin=np.asarray(args.anneal_temperatures),
        anneal_sweeps_per_stage=args.anneal_sweeps_per_stage,
        equilibration_sweeps=args.warmup_sweeps,
        water_count=args.waters,
        seed=args.seed,
        initialization_seed=(
            args.seed if args.initialization_seed is None else args.initialization_seed
        ),
        elapsed_seconds=elapsed_seconds(),
        solute_elements=np.asarray(solute_elements),
        solute_coordinates_angstrom=(
            np.empty((0, 3)) if solute_coordinates is None else solute_coordinates
        ),
        solute_charge_source=(
            ""
            if evaluator.solute_model is None
            else str(evaluator.solute_model["charge_source"])
        ),
        solute_bond_order_source=(
            ""
            if evaluator.solute_model is None
            else str(evaluator.solute_model["bond_order_source"])
        ),
        initialization=(
            "archive" if args.initial_archive is not None else args.initialization
        ),
        initial_archive=(
            "" if args.initial_archive is None else str(args.initial_archive)
        ),
        initial_archive_frame_index=(
            -1 if archive_frame_index is None else archive_frame_index
        ),
        initial_archive_sample_step=(
            -1 if archive_sample_step is None else archive_sample_step
        ),
        initial_dipole_audit_json=np.asarray(
            json.dumps(
                initial_dipole_audit,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        padding_angstrom=args.padding,
        cavity_shape=("" if ice_build is None else ice_build.shape),
        lattice_constant_angstrom=(
            np.nan if ice_build is None else ice_build.lattice_constant_angstrom
        ),
        target_solvent_molecule_count=(
            -1 if ice_build is None else ice_build.target_molecule_count
        ),
        nominal_initial_number_density_angstrom3=(
            np.nan if ice_build is None else ice_build.nominal_number_density_angstrom3
        ),
        parent_lattice_number_density_angstrom3=(
            np.nan
            if ice_build is None
            else ice_build.parent_lattice_number_density_angstrom3
        ),
        density_relative_error=(
            np.nan if ice_build is None else ice_build.density_relative_error
        ),
        density_compensation_iterations=(
            0 if ice_build is None else ice_build.density_compensation_iterations
        ),
        canonical_rotation=(
            np.eye(3) if ice_build is None else ice_build.canonical_rotation
        ),
        canonical_origin_angstrom=(
            np.zeros(3) if ice_build is None else ice_build.canonical_origin_angstrom
        ),
    )
    final_progress = progress_payload("complete")
    final_progress["output"] = str(output)
    _atomic_write_json(progress_path, final_progress)
    print(
        json.dumps(
            {
                "output": str(output),
                "waters": args.waters,
                "solute_atoms": len(solute_elements),
                "frames": len(frames),
                "acceptance": strategy.acceptance_rate,
                "final_energy_kcal_per_mol": evaluator.energy,
                "elapsed_seconds": elapsed_seconds(),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--waters", type=int, default=1112)
    parser.add_argument("--axes", type=float, nargs=3, default=(21.0, 20.0, 19.0))
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument(
        "--initialization",
        choices=("fcc", "ice-ic"),
        default="fcc",
    )
    parser.add_argument(
        "--initial-archive",
        type=Path,
        help="MC/MD archive supplying the initial rigid-water coordinates",
    )
    parser.add_argument(
        "--initial-frame-index",
        type=int,
        default=-1,
        help="frame selected from --initial-archive (negative indices allowed)",
    )
    parser.add_argument(
        "--maximum-initial-dipole-random-walk-ratio",
        type=float,
        default=6.0,
        help=(
            "fail before sampling when the total solvent dipole exceeds this "
            "multiple of the independent-orientation random-walk scale"
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate initialization and evaluators without taking an MC move",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=18.0,
        help="explicit-solvent thickness on each side of a canonical solute",
    )
    parser.add_argument(
        "--number-density",
        type=float,
        default=0.03326082112628835,
    )
    parser.add_argument("--density-tolerance", type=float, default=0.01)
    parser.add_argument("--density-compensation-iterations", type=int, default=6)
    parser.add_argument("--state-audit-every-sweeps", type=int, default=20)
    parser.add_argument(
        "--maximum-state-energy-correction",
        type=float,
        default=0.5,
        help="fail if periodic exact resynchronization exceeds this kcal/mol",
    )
    parser.add_argument(
        "--maximum-relative-moment-error",
        type=float,
        default=1.0e-10,
        help=(
            "trigger exact CPCM modal-moment resynchronization above this scaled "
            "relative error; non-finite or much larger discrepancies remain fatal"
        ),
    )
    parser.add_argument(
        "--anneal-temperatures",
        type=float,
        nargs="*",
        default=(),
    )
    parser.add_argument("--anneal-sweeps-per-stage", type=int, default=25)
    parser.add_argument("--warmup-sweeps", type=int, default=200)
    parser.add_argument("--production-sweeps", type=int, default=800)
    parser.add_argument("--sample-every-sweeps", type=int, default=10)
    parser.add_argument("--move-scale", type=float, default=0.10)
    parser.add_argument("--translation-scale", type=float)
    parser.add_argument("--rotation-scale", type=float)
    parser.add_argument("--coupled-scale", type=float)
    parser.add_argument("--translation-weight", type=float, default=0.40)
    parser.add_argument("--rotation-weight", type=float, default=0.45)
    parser.add_argument("--coupled-weight", type=float, default=0.15)
    parser.add_argument("--multiple-try-count", type=int, default=8)
    parser.add_argument("--force-bias-fraction", type=float, default=0.35)
    parser.add_argument("--force-drift-limit", type=float, default=2.0)
    parser.add_argument("--collective-fraction", type=float, default=0.10)
    parser.add_argument("--collective-scale", type=float, default=0.05)
    parser.add_argument(
        "--replica-exchange-temperatures",
        type=float,
        nargs="*",
        default=(),
    )
    parser.add_argument("--replica-index", type=int, default=0)
    parser.add_argument("--replica-exchange-directory", type=Path)
    parser.add_argument("--replica-exchange-every-sweeps", type=int, default=5)
    parser.add_argument("--replica-exchange-timeout", type=float, default=1800.0)
    parser.add_argument("--maximum-degree", type=int, default=3)
    parser.add_argument("--water-fmm-minimum-molecules", type=int, default=256)
    parser.add_argument("--water-fmm-opening-angle", type=float, default=0.14)
    parser.add_argument("--water-fmm-expansion-order", type=int, default=3)
    parser.add_argument("--water-pair-switch", type=float, default=10.0)
    parser.add_argument("--water-pair-cutoff", type=float, default=12.0)
    parser.add_argument("--water-fmm-delta-tolerance", type=float, default=5.0e-3)
    parser.add_argument("--water-fmm-minimum-speedup", type=float, default=1.10)
    parser.add_argument("--water-fmm-audit-samples", type=int, default=32)
    parser.add_argument("--end-to-end-minimum-speedup", type=float, default=1.25)
    parser.add_argument("--end-to-end-audit-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=61453)
    parser.add_argument(
        "--initialization-seed",
        type=int,
        help="separate reproducible packing seed (defaults to the Monte Carlo seed)",
    )
    parser.add_argument("--report-every-sweeps", type=int, default=25)
    parser.add_argument("--report-every-moves", type=int, default=25)
    parser.add_argument("--checkpoint-every-moves", type=int, default=100)
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help="checkpoint archive (default: OUTPUT with suffix .partial)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume automatically from the default or selected checkpoint if present",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="resume exactly from an explicit checkpoint archive",
    )
    parser.add_argument(
        "--solute-xyz",
        type=Path,
        help="optional fixed solute, centered automatically inside the ellipsoid",
    )
    return parser


if __name__ == "__main__":
    run_replica(build_parser().parse_args())
