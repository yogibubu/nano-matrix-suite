"""Compiled construction kernels for SERAPH.

SERAPH owns geometric construction operations. Physical interaction energies
are delegated to ZAFF so every nano-Matrix consumer uses the same continuous,
asymptotically correct Hamiltonian.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from matrix_zaff import batch_candidate_interactions


@dataclass(frozen=True)
class CandidateScores:
    score: np.ndarray
    electrostatic: np.ndarray
    short_range: np.ndarray
    wall: np.ndarray
    minimum_distance: np.ndarray
    valid: np.ndarray
    execution: dict[str, Any]


@njit(cache=True, parallel=True)
def _candidate_minimum_distances_numba(
    candidates: np.ndarray,
    existing_coordinates: np.ndarray,
) -> np.ndarray:
    """Return diagnostics without defining a discontinuous clash Hamiltonian."""

    result = np.full(len(candidates), np.inf, dtype=np.float64)
    for candidate_index in prange(len(candidates)):
        minimum = np.inf
        for local_atom in range(candidates.shape[1]):
            for existing_atom in range(len(existing_coordinates)):
                dx = (
                    candidates[candidate_index, local_atom, 0]
                    - existing_coordinates[existing_atom, 0]
                )
                dy = (
                    candidates[candidate_index, local_atom, 1]
                    - existing_coordinates[existing_atom, 1]
                )
                dz = (
                    candidates[candidate_index, local_atom, 2]
                    - existing_coordinates[existing_atom, 2]
                )
                minimum = min(minimum, np.sqrt(dx * dx + dy * dy + dz * dz))
        result[candidate_index] = minimum
    return result


@njit(cache=True, parallel=True)
def _candidate_overlap_penalties_numba(
    candidates: np.ndarray,
    existing_coordinates: np.ndarray,
    candidate_radii: np.ndarray,
    existing_radii: np.ndarray,
    clash_scale: float,
) -> np.ndarray:
    """Return a compact C3 construction penalty for deep atomic overlaps.

    The penalty is identically zero at and beyond the scaled vdW contact and
    joins with three continuous derivatives.  It ranks construction proposals
    only; it is not added to the ZAFF production Hamiltonian.
    """

    result = np.zeros(len(candidates), dtype=np.float64)
    strength_kcal_per_mol = 1000.0
    for candidate_index in prange(len(candidates)):
        penalty = 0.0
        for local_atom in range(candidates.shape[1]):
            for existing_atom in range(len(existing_coordinates)):
                dx = (
                    candidates[candidate_index, local_atom, 0]
                    - existing_coordinates[existing_atom, 0]
                )
                dy = (
                    candidates[candidate_index, local_atom, 1]
                    - existing_coordinates[existing_atom, 1]
                )
                dz = (
                    candidates[candidate_index, local_atom, 2]
                    - existing_coordinates[existing_atom, 2]
                )
                contact = clash_scale * (
                    candidate_radii[local_atom] + existing_radii[existing_atom]
                )
                distance2 = dx * dx + dy * dy + dz * dz
                if distance2 < contact * contact:
                    compact = 1.0 - distance2 / (contact * contact)
                    penalty += strength_kcal_per_mol * compact**4
        result[candidate_index] = penalty
    return result


@njit(cache=True, parallel=True)
def _carve_prebuilt_mask_numba(
    molecules: np.ndarray,
    solute: np.ndarray,
    solvent_radii: np.ndarray,
    solute_radii: np.ndarray,
    cavity_scale: float,
    wall_center: np.ndarray,
    wall_rotation: np.ndarray,
    wall_axes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return admissibility, center radius, and minimum distance for bulk molecules."""

    count = molecules.shape[0]
    keep = np.zeros(count, dtype=np.uint8)
    center_distance = np.zeros(count, dtype=np.float64)
    minimum_distance = np.full(count, np.inf, dtype=np.float64)
    for molecule_index in prange(count):
        collision = False
        minimum = np.inf
        cx = 0.0
        cy = 0.0
        cz = 0.0
        for solvent_atom in range(molecules.shape[1]):
            x = molecules[molecule_index, solvent_atom, 0]
            y = molecules[molecule_index, solvent_atom, 1]
            z = molecules[molecule_index, solvent_atom, 2]
            cx += x
            cy += y
            cz += z
            for solute_atom in range(solute.shape[0]):
                dx = x - solute[solute_atom, 0]
                dy = y - solute[solute_atom, 1]
                dz = z - solute[solute_atom, 2]
                distance = np.sqrt(dx * dx + dy * dy + dz * dz)
                minimum = min(minimum, distance)
                exclusion = cavity_scale * (
                    solvent_radii[solvent_atom] + solute_radii[solute_atom]
                )
                if distance < exclusion:
                    collision = True
        atom_count = molecules.shape[1]
        cx /= atom_count
        cy /= atom_count
        cz /= atom_count
        dx = cx - wall_center[0]
        dy = cy - wall_center[1]
        dz = cz - wall_center[2]
        center_distance[molecule_index] = np.sqrt(dx * dx + dy * dy + dz * dz)
        minimum_distance[molecule_index] = minimum
        inside = True
        for solvent_atom in range(molecules.shape[1]):
            dx = molecules[molecule_index, solvent_atom, 0] - wall_center[0]
            dy = molecules[molecule_index, solvent_atom, 1] - wall_center[1]
            dz = molecules[molecule_index, solvent_atom, 2] - wall_center[2]
            local0 = (
                dx * wall_rotation[0, 0]
                + dy * wall_rotation[1, 0]
                + dz * wall_rotation[2, 0]
            ) / wall_axes[0]
            local1 = (
                dx * wall_rotation[0, 1]
                + dy * wall_rotation[1, 1]
                + dz * wall_rotation[2, 1]
            ) / wall_axes[1]
            local2 = (
                dx * wall_rotation[0, 2]
                + dy * wall_rotation[1, 2]
                + dz * wall_rotation[2, 2]
            ) / wall_axes[2]
            radius = np.sqrt(local0 * local0 + local1 * local1 + local2 * local2)
            if radius >= 0.999:
                inside = False
        if not collision and inside:
            keep[molecule_index] = 1
    return keep, center_distance, minimum_distance


def carve_prebuilt_mask(
    molecules: np.ndarray,
    solute: np.ndarray,
    solvent_radii: np.ndarray,
    solute_radii: np.ndarray,
    cavity_scale: float,
    wall_center: np.ndarray,
    wall_rotation: np.ndarray,
    wall_axes: np.ndarray,
    *,
    workers: int = 0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
    """Carve a bulk configuration with a compiled, auditable CPU kernel."""

    requested_workers = _worker_count(workers)
    previous_workers = get_num_threads()
    active_workers = min(requested_workers, previous_workers)
    set_num_threads(active_workers)
    try:
        arrays = _carve_prebuilt_mask_numba(
            np.ascontiguousarray(molecules, dtype=np.float64),
            np.ascontiguousarray(solute, dtype=np.float64),
            np.ascontiguousarray(solvent_radii, dtype=np.float64),
            np.ascontiguousarray(solute_radii, dtype=np.float64),
            float(cavity_scale),
            np.ascontiguousarray(wall_center, dtype=np.float64),
            np.ascontiguousarray(wall_rotation, dtype=np.float64),
            np.ascontiguousarray(wall_axes, dtype=np.float64),
        )
    finally:
        set_num_threads(previous_workers)
    return arrays, {
        "backend": "numba",
        "device": "cpu",
        "precision": "float64",
        "accelerated": True,
        "compiled": True,
        "parallel_workers": active_workers,
        "kernel": "carve_prebuilt_mask",
        "validation_fallback": False,
    }


def score_candidates(
    candidates: np.ndarray,
    existing_coordinates: np.ndarray,
    existing_radii: np.ndarray,
    existing_well_depths: np.ndarray,
    existing_rmin_half: np.ndarray,
    existing_charges: np.ndarray,
    existing_charge_widths: np.ndarray,
    solvent_radii: np.ndarray,
    solvent_well_depths: np.ndarray,
    solvent_rmin_half: np.ndarray,
    solvent_charges: np.ndarray,
    solvent_charge_widths: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    wall_penalties: np.ndarray,
    *,
    clash_scale: float,
    electrostatic_cutoff: float,
    dielectric: float,
    stochastic: bool,
    requested_backend: str = "auto",
    electrostatic_model: str = "gaussian_erf_all_pairs",
    radial_evaluation: str = "analytic",
    workers: int = 0,
    gpu_min_batch: int | None = None,
    allow_mixed_precision: bool = True,
    validate_accelerator: bool | None = None,
) -> CandidateScores:
    """Score candidates using the canonical ZAFF interaction contract."""

    candidate_array = np.ascontiguousarray(candidates, dtype=np.float64)
    existing_xyz = np.ascontiguousarray(existing_coordinates, dtype=np.float64)
    minimum_distance = _candidate_minimum_distances_numba(
        candidate_array, existing_xyz
    )
    overlap_penalty = _candidate_overlap_penalties_numba(
        candidate_array,
        existing_xyz,
        np.asarray(solvent_radii, dtype=float),
        np.asarray(existing_radii, dtype=float),
        float(clash_scale),
    )
    interactions = batch_candidate_interactions(
        candidate_array,
        existing_xyz,
        np.asarray(existing_well_depths, dtype=float),
        np.asarray(existing_rmin_half, dtype=float),
        np.asarray(existing_charges, dtype=float),
        np.asarray(existing_charge_widths, dtype=float),
        np.asarray(solvent_well_depths, dtype=float),
        np.asarray(solvent_rmin_half, dtype=float),
        np.asarray(solvent_charges, dtype=float),
        np.asarray(solvent_charge_widths, dtype=float),
        np.asarray(neighbor_indices, dtype=np.int64),
        np.asarray(neighbor_offsets, dtype=np.int64),
        cutoff_angstrom=np.inf,
        dielectric=float(dielectric),
        electrostatic_model=electrostatic_model,
        radial_evaluation=radial_evaluation,
        requested_backend=requested_backend,
        gpu_min_batch=gpu_min_batch,
        allow_mixed_precision=allow_mixed_precision,
        validate_accelerator=(
            True if validate_accelerator is None else validate_accelerator
        ),
    )
    electrostatic = interactions.electrostatic_kcal_per_mol
    short_range = interactions.short_range_kcal_per_mol
    wall = np.asarray(wall_penalties, dtype=float)
    if wall.shape != (len(candidate_array),):
        raise ValueError("SERAPH wall energies must match the candidate count")
    base = (
        np.where(
            electrostatic < 0.0,
            electrostatic * np.exp(-(minimum_distance**2)),
            minimum_distance,
        )
        if stochastic
        else electrostatic
    )
    score = base + short_range + wall + overlap_penalty
    valid = np.isfinite(score)
    return CandidateScores(
        score=score,
        electrostatic=electrostatic,
        short_range=short_range,
        wall=wall,
        minimum_distance=minimum_distance,
        valid=valid,
        execution={
            **interactions.execution,
            "backend": "matrix-zaff",
            "device": interactions.execution["device"],
            "precision": interactions.execution["precision"],
            "compiled": interactions.execution["short_range_backend"]
            in {"numpy-vectorized", "torch"},
            "compiled_geometry": True,
            "compiled_physics": True,
            "parallel_workers": min(_worker_count(workers), get_num_threads()),
            "requested_backend": requested_backend,
            "accelerator_fallback": interactions.execution[
                "accelerator_fallback"
            ],
            "fallback_reason": interactions.execution["fallback_reason"],
            "physical_pair_scope": (
                "long_range_all_pairs_short_range_neighbor_list"
            ),
            "neighbor_list_role": "short_range_pair_selection",
            "input_neighbor_count": int(len(neighbor_indices)),
            "input_neighbor_rows": int(max(0, len(neighbor_offsets) - 1)),
            "construction_overlap_penalty": "COMPACT_C3_SCALED_VDW",
            "construction_overlap_strength_kcal_per_mol": 1000.0,
        },
    )


def _worker_count(requested: int) -> int:
    if int(requested) > 0:
        return int(requested)
    try:
        configured = int(os.environ.get("MATRIX_SERAPH_WORKERS", "0"))
    except ValueError:
        configured = 0
    return configured if configured > 0 else max(1, os.cpu_count() or 1)
