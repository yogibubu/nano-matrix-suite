#!/usr/bin/env python3
"""Reproduce the published RRA cyclooctane reconstruction benchmark.

The comparison uses the crown reference and the BB/C target points from
Table III of Lema-Saavedra and Fernandez-Ramos, JCP 164, 074109 (2026).
MATRIX solves the same constrained problem directly in Cartesian space:
target Cremer-Pople components and reference bond lengths are enforced while
the total squared change of all ring valence angles is minimized.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_smith import (  # noqa: E402
    cremer_pople_cartesian_components,
    reconstruct_ring_from_cp,
)


RESULTS = HERE / "results"
BOND_LENGTH_ANGSTROM = 1.530
CROWN_AMPLITUDE_ANGSTROM = 0.805
CONSTRAINT_WEIGHT = 1.0e5

PUBLISHED_RRA = {
    "BB": {
        0.6: (14.7, 15.5),
        0.8: (12.8, 14.1),
        1.0: (10.3, 12.0),
        1.2: (7.0, 8.7),
        1.4: (2.9, 3.8),
        1.6: (2.0, 2.7),
    },
    "C": {
        0.4: (13.6, 14.0),
        0.6: (9.5, 10.5),
        0.8: (4.4, 6.2),
        1.0: (5.6, 8.1),
        1.2: (14.2, 20.1),
    },
}


def _crown_reference() -> np.ndarray:
    ring_size = 8
    atom = np.arange(ring_size, dtype=float)
    heights = CROWN_AMPLITUDE_ANGSTROM / np.sqrt(ring_size) * (-1.0) ** atom
    height_steps = np.roll(heights, -1) - heights
    projected_bonds = np.sqrt(BOND_LENGTH_ANGSTROM**2 - height_steps**2)
    if float(np.ptp(projected_bonds)) > 1.0e-12:
        raise RuntimeError("the ideal crown did not yield uniform projected bonds")
    radius = float(projected_bonds[0]) / (2.0 * np.sin(np.pi / ring_size))
    phases = 2.0 * np.pi * atom / ring_size
    return np.column_stack((radius * np.cos(phases), radius * np.sin(phases), heights))


def _cp_normal(coordinates: np.ndarray) -> np.ndarray:
    centered = coordinates - np.mean(coordinates, axis=0)
    phase = 2.0 * np.pi * np.arange(len(coordinates), dtype=float) / len(coordinates)
    sine = np.sum(centered * np.sin(phase)[:, None], axis=0)
    cosine = np.sum(centered * np.cos(phase)[:, None], axis=0)
    normal = np.cross(sine, cosine)
    return normal / np.linalg.norm(normal)


def _cp_components(coordinates: np.ndarray, reference_normal: np.ndarray) -> np.ndarray:
    return cremer_pople_cartesian_components(
        coordinates,
        reference_normal=reference_normal,
    )


def _bond_lengths(coordinates: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(coordinates, -1, axis=0) - coordinates, axis=1)


def _valence_angles(coordinates: np.ndarray) -> np.ndarray:
    left = np.roll(coordinates, 1, axis=0) - coordinates
    right = np.roll(coordinates, -1, axis=0) - coordinates
    cosine = np.sum(left * right, axis=1) / (
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    )
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def _target_components(conformation: str, amplitude: float) -> np.ndarray:
    if conformation == "BB":
        return np.asarray((amplitude, 0.0, 0.0, 0.0, 0.0))
    if conformation == "C":
        phase = np.pi / 8.0
        return np.asarray((0.0, 0.0, amplitude * np.cos(phase), amplitude * np.sin(phase), 0.0))
    raise ValueError(f"unsupported conformation {conformation!r}")


def _cyclohexene_reference() -> np.ndarray:
    path = ROOT / "data" / "lcb25" / "xyz" / "PCS2" / "PCS2" / "cyclohexene.xyz"
    atom_lines = path.read_text(encoding="utf-8").splitlines()[2:]
    coordinates = np.asarray([[float(value) for value in line.split()[1:4]] for line in atom_lines])
    return coordinates[[0, 1, 2, 5, 6, 9]]


def _inverse_cp_initial_guess(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    ring_size = len(reference)
    atom = np.arange(ring_size, dtype=float)
    heights = np.zeros(ring_size, dtype=float)
    offset = 0
    for harmonic in range(2, (ring_size - 1) // 2 + 1):
        phase = 2.0 * np.pi * harmonic * atom / ring_size
        scale = np.sqrt(2.0 / ring_size)
        heights += scale * (target[offset] * np.cos(phase) + target[offset + 1] * np.sin(phase))
        offset += 2
    if ring_size % 2 == 0:
        heights += target[offset] / np.sqrt(ring_size) * (-1.0) ** atom
    guess = reference.copy()
    guess[:, 2] = heights
    return guess


def reconstruct_ring(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    bond_lengths: np.ndarray | None = None,
    angle_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Reconstruct an arbitrary monocycle from Cartesian CP components.

    Per-bond lengths and per-angle stiffness weights make the solver applicable
    without changing its equations to heterocycles and rings containing rigid
    bonds.  The published cyclooctane comparison uses uniform values.
    """
    result = reconstruct_ring_from_cp(
        reference,
        target,
        bond_lengths=bond_lengths,
        angle_weights=angle_weights,
        constraint_weight=CONSTRAINT_WEIGHT,
    )
    metrics: dict[str, float | int | bool] = {
        "converged": result.converged,
        "evaluations": result.evaluations,
        "cp_residual_norm_angstrom": result.cp_residual_norm_angstrom,
        "maximum_bond_error_angstrom": result.maximum_bond_error_angstrom,
        "angle_rms_degrees": result.angle_rms_degrees,
        "angle_max_degrees": result.angle_max_degrees,
    }
    return result.coordinates, metrics


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reference = _crown_reference()
    records: list[dict[str, object]] = []
    geometries: dict[str, list[list[float]]] = {"crown_reference": reference.tolist()}
    for conformation, points in PUBLISHED_RRA.items():
        for amplitude, (rra_rms, rra_maximum) in points.items():
            target = _target_components(conformation, amplitude)
            coordinates, metrics = reconstruct_ring(reference, target)
            key = f"{conformation}_Q{amplitude:.1f}"
            geometries[key] = coordinates.tolist()
            records.append(
                {
                    "conformation": conformation,
                    "amplitude_angstrom": amplitude,
                    "published_rra_angle_rms_degrees": rra_rms,
                    "published_rra_angle_max_degrees": rra_maximum,
                    "matrix_angle_rms_degrees": metrics["angle_rms_degrees"],
                    "matrix_angle_max_degrees": metrics["angle_max_degrees"],
                    "matrix_cp_residual_norm_angstrom": metrics["cp_residual_norm_angstrom"],
                    "matrix_maximum_bond_error_angstrom": metrics["maximum_bond_error_angstrom"],
                    "matrix_evaluations": metrics["evaluations"],
                    "matrix_converged": metrics["converged"],
                }
            )
    with (RESULTS / "cyclooctane_table_iii.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=tuple(records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    (RESULTS / "geometries.json").write_text(json.dumps(geometries, indent=2) + "\n", encoding="utf-8")
    summary = {
        "source": "Lema-Saavedra and Fernandez-Ramos, JCP 164, 074109 (2026), Table III",
        "doi": "10.1063/5.0315467",
        "points": len(records),
        "matrix_converged": sum(bool(record["matrix_converged"]) for record in records),
        "maximum_cp_residual_norm_angstrom": max(
            float(record["matrix_cp_residual_norm_angstrom"]) for record in records
        ),
        "maximum_bond_error_angstrom": max(
            float(record["matrix_maximum_bond_error_angstrom"]) for record in records
        ),
        "rms_better_or_equal_points": sum(
            float(record["matrix_angle_rms_degrees"])
            <= float(record["published_rra_angle_rms_degrees"]) + 0.05
            for record in records
        ),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    cyclohexene = _cyclohexene_reference()
    cyclohexene_normal = _cp_normal(cyclohexene)
    cyclohexene_cp = _cp_components(cyclohexene, cyclohexene_normal)
    cyclohexene_bonds = _bond_lengths(cyclohexene)
    rigid_angle_weights = np.asarray((1.0, 25.0, 25.0, 1.0, 1.0, 1.0))
    rigid_records: list[dict[str, object]] = []
    for scale in (0.70, 0.85, 1.00, 1.15, 1.30):
        coordinates, metrics = reconstruct_ring(
            cyclohexene,
            scale * cyclohexene_cp,
            bond_lengths=cyclohexene_bonds,
            angle_weights=rigid_angle_weights,
        )
        rigid_records.append(
            {
                "cp_scale": scale,
                "double_bond_length_angstrom": _bond_lengths(coordinates)[4],
                "maximum_bond_error_angstrom": metrics["maximum_bond_error_angstrom"],
                "cp_residual_norm_angstrom": metrics["cp_residual_norm_angstrom"],
                "converged": metrics["converged"],
            }
        )
    with (RESULTS / "cyclohexene_rigid_bond.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=tuple(rigid_records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rigid_records)
    summary["cyclohexene_targets"] = len(rigid_records)
    summary["cyclohexene_converged"] = sum(bool(record["converged"]) for record in rigid_records)
    summary["cyclohexene_maximum_bond_error_angstrom"] = max(
        float(record["maximum_bond_error_angstrom"]) for record in rigid_records
    )
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
