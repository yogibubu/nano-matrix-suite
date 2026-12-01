#!/usr/bin/env python3
"""Reproducible conditioning audit for reduced monocyclic ring coordinates.

The script compares the SMITH balanced triangular-flap chart with Cartesian
Cremer--Pople components, Cyclic Height-Averaged Ring Modes (CHARM), the
compatibility local-U Fourier chart, and the legacy endocyclic-dihedral
Fourier chart.  It writes machine-readable samples and a compact summary used
by the standalone ring-coordinate manuscript.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_smith.runtime.gicforge_python import (
    _cyclic_coordinates,
    _cyclic_charm_coordinates,
    _cyclic_out_of_plane_coordinates,
    _triangular_flap_stencil,
)
from matrix_smith.survibfit.pipeline import b_matrix_analytic
from matrix_smith.survibfit.primitives import Primitive


PROTOCOL = json.loads(
    (ROOT / "benchmarks" / "smith" / "ring_validation" / "protocol.json").read_text(
        encoding="utf-8"
    )
)
SETTINGS = PROTOCOL["conditioning"]


def _geometry(ring_size: int, amplitude: float, phase: float, mixture: float) -> np.ndarray:
    index = np.arange(ring_size, dtype=float)
    angle = 2.0 * np.pi * index / float(ring_size)
    radius = 1.35 * (1.0 + 0.025 * np.cos(angle - 0.4))
    z = amplitude * (
        np.cos(2.0 * angle + phase)
        + mixture * np.sin(min(3, ring_size // 2) * angle - 0.37)
    )
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def _cp_normal(coords: np.ndarray) -> np.ndarray:
    centered = coords - np.mean(coords, axis=0)
    angle = 2.0 * np.pi * np.arange(len(coords), dtype=float) / float(len(coords))
    first = np.sum(centered * np.sin(angle)[:, None], axis=0)
    second = np.sum(centered * np.cos(angle)[:, None], axis=0)
    normal = np.cross(first, second)
    return normal / np.linalg.norm(normal)


def _cp_components(coords: np.ndarray, reference_normal: np.ndarray) -> np.ndarray:
    normal = _cp_normal(coords)
    if float(np.dot(normal, reference_normal)) < 0.0:
        normal = -normal
    heights = (coords - np.mean(coords, axis=0)) @ normal
    ncyc = len(coords)
    index = np.arange(ncyc, dtype=float)
    values: list[float] = []
    for harmonic in range(2, (ncyc - 1) // 2 + 1):
        angle = 2.0 * np.pi * harmonic * index / float(ncyc)
        scale = np.sqrt(2.0 / float(ncyc))
        values.extend((scale * float(np.dot(heights, np.cos(angle))),
                       scale * float(np.dot(heights, np.sin(angle)))))
    if ncyc % 2 == 0:
        values.append(float(np.dot(heights, (-1.0) ** index)) / np.sqrt(float(ncyc)))
    return np.asarray(values, dtype=float)


def _finite_b(function, coords: np.ndarray, step: float = 2.0e-6) -> np.ndarray:
    rows = len(function(coords))
    matrix = np.zeros((rows, coords.size), dtype=float)
    for column in range(coords.size):
        plus = coords.copy().reshape(-1)
        minus = coords.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        matrix[:, column] = (
            function(plus.reshape(coords.shape)) - function(minus.reshape(coords.shape))
        ) / (2.0 * step)
    return matrix


def _coordinate_b(model: str, coords: np.ndarray) -> np.ndarray:
    ring = tuple(range(len(coords)))
    if model == "triangular_flap":
        primitives = tuple(Primitive("dihedral", atoms) for atoms in _triangular_flap_stencil(ring))
        return b_matrix_analytic(primitives, coords)
    if model == "local_u_fourier":
        coordinates = _cyclic_out_of_plane_coordinates(
            ring, coords=coords, prefix="RPck", start=1
        )
    elif model == "charm":
        coordinates = _cyclic_charm_coordinates(
            ring, coords=coords, prefix="RPck", start=1
        )
    elif model == "legacy_dihedral_fourier":
        coordinates = _cyclic_coordinates(
            ring,
            valence_angle=False,
            prefix="RPck",
            start=1,
            coords=coords,
        )
    elif model == "cremer_pople_cartesian":
        normal = _cp_normal(coords)
        return _finite_b(lambda value: _cp_components(value, normal), coords)
    else:
        raise ValueError(model)
    primitives = tuple(dict.fromkeys(primitive for item in coordinates for _, primitive in item.terms))
    primitive_index = {primitive: index for index, primitive in enumerate(primitives)}
    primitive_b = b_matrix_analytic(primitives, coords)
    rows = []
    for coordinate in coordinates:
        row = np.zeros(coords.size, dtype=float)
        for coefficient, primitive in coordinate.terms:
            row += float(coefficient) * primitive_b[primitive_index[primitive]]
        rows.append(row)
    return np.vstack(rows)


def _valence_b(coords: np.ndarray) -> np.ndarray:
    ncyc = len(coords)
    primitives = []
    for index in range(ncyc):
        primitives.append(Primitive("bond", (index, (index + 1) % ncyc)))
        primitives.append(
            Primitive("angle", ((index - 1) % ncyc, index, (index + 1) % ncyc))
        )
    return b_matrix_analytic(tuple(primitives), coords)


def _row_basis(matrix: np.ndarray) -> np.ndarray:
    _u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular > max(matrix.shape) * singular[0] * np.finfo(float).eps))
    return vh[:rank]


def _metrics(model: str, coords: np.ndarray) -> dict[str, float | int | str]:
    matrix = _coordinate_b(model, coords)
    singular = np.linalg.svd(matrix, compute_uv=False)
    nonzero_singular = singular[singular > 1.0e-9]
    valence = _valence_b(coords)
    row_norms = np.linalg.norm(matrix, axis=1)
    normalized = np.divide(
        matrix,
        row_norms[:, None],
        out=np.zeros_like(matrix),
        where=row_norms[:, None] > 1.0e-10,
    )
    normalized_valence = valence / np.linalg.norm(valence, axis=1)[:, None]
    cross = normalized @ normalized_valence.T
    coupling = float(np.linalg.norm(cross, ord="fro") / np.sqrt(cross.size))
    atom_support = []
    for row in matrix:
        per_atom = np.linalg.norm(row.reshape(-1, 3), axis=1)
        atom_support.append(int(np.sum(per_atom > 1.0e-10)))
    return {
        "model": model,
        "rank": int(np.linalg.matrix_rank(matrix, tol=1.0e-9)),
        "condition": float(nonzero_singular[0] / nonzero_singular[-1]),
        "valence_coupling": coupling,
        "mean_atom_support": float(np.mean(atom_support)),
        "cartesian_density": float(np.count_nonzero(np.abs(matrix) > 1.0e-10) / matrix.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/papers/supporting/ring-coordinate-audit",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    models = (
        "triangular_flap",
        "cremer_pople_cartesian",
        "charm",
        "local_u_fourier",
        "legacy_dihedral_fourier",
    )
    samples: list[dict[str, float | int | str]] = []
    ring_sizes = tuple(int(value) for value in SETTINGS["ring_sizes"])
    amplitudes = tuple(float(value) for value in SETTINGS["amplitudes_angstrom"])
    phase_count = int(SETTINGS["samples_per_size"]) // len(amplitudes)
    if phase_count * len(amplitudes) != int(SETTINGS["samples_per_size"]):
        raise ValueError("samples_per_size must be divisible by the amplitude count")
    for ring_size in ring_sizes:
        sample_index = 0
        for amplitude in amplitudes:
            for phase in np.linspace(0.0, 2.0 * np.pi, phase_count, endpoint=False):
                sample_index += 1
                coords = _geometry(ring_size, amplitude, float(phase), mixture=0.18)
                for model in models:
                    record = _metrics(model, coords)
                    record.update(
                        ring_size=ring_size,
                        sample=sample_index,
                        amplitude=amplitude,
                        phase=float(phase),
                    )
                    samples.append(record)
    sample_path = args.output / "samples.csv"
    with sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(samples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)

    summary: list[dict[str, float | int | str]] = []
    for ring_size in ring_sizes:
        for model in models:
            selected = [item for item in samples if item["ring_size"] == ring_size and item["model"] == model]
            summary.append(
                {
                    "ring_size": ring_size,
                    "model": model,
                    "samples": len(selected),
                    "rank_min": min(int(item["rank"]) for item in selected),
                    "condition_median": float(np.median([item["condition"] for item in selected])),
                    "condition_max": max(float(item["condition"]) for item in selected),
                    "coupling_median": float(np.median([item["valence_coupling"] for item in selected])),
                    "atom_support_mean": float(np.mean([item["mean_atom_support"] for item in selected])),
                    "density_mean": float(np.mean([item["cartesian_density"] for item in selected])),
                }
            )
    summary_path = args.output / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    mandatory_families = set(str(value) for value in SETTINGS["mandatory_families"])
    failed = [
        item
        for item in summary
        if item["model"] in mandatory_families
        and (
            int(item["samples"]) != int(SETTINGS["samples_per_size"])
            or int(item["rank_min"]) != int(item["ring_size"]) - 3
        )
    ]
    control_findings = [
        item
        for item in summary
        if item["model"] not in mandatory_families
        and int(item["rank_min"]) != int(item["ring_size"]) - 3
    ]
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "schema": "matrix.smith.ring_conditioning_validation.v1",
                "ring_sizes": list(ring_sizes),
                "families": list(models),
                "samples_per_size": int(SETTINGS["samples_per_size"]),
                "case_count": len(samples),
                "mandatory_passed": not failed,
                "failed": failed,
                "control_findings": control_findings,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
