#!/usr/bin/env python3
"""Measured full-matrix versus symmetry-blocked MATRIX-GFN2 benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from importlib import metadata

import numpy as np

from matrix_gfn2 import GFN2Calculator, symmetry_benchmark
from matrix_oracle import freeze_matrix_gfn2_symmetry


def _runtime_metadata(backend: str | None) -> dict[str, object]:
    versions: dict[str, str | None] = {}
    for package in ("numpy", "torch", "cupy-cuda12x", "cupy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    device: dict[str, object] = {}
    try:
        import torch

        device["mps_available"] = bool(
            torch.backends.mps.is_built() and torch.backends.mps.is_available()
        )
        device["cuda_available"] = bool(torch.cuda.is_available())
        if device["cuda_available"]:
            device["cuda_name"] = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError):
        device["torch_probe"] = "unavailable"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "git_commit": commit,
        "python": sys.version,
        "package_versions": versions,
        "device": device,
        "backend": "auto" if backend is None else backend,
    }


def _cases() -> tuple[tuple[str, tuple[str, ...], np.ndarray], ...]:
    water = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    angle = np.arange(6) * np.pi / 3.0
    benzene = np.vstack(
        (
            np.column_stack((1.397 * np.cos(angle), 1.397 * np.sin(angle), np.zeros(6))),
            np.column_stack((2.480 * np.cos(angle), 2.480 * np.sin(angle), np.zeros(6))),
        )
    )
    tetrahedral = 1.50 / np.sqrt(3.0) * np.asarray(
        ((0, 0, 0), (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)),
        dtype=float,
    )
    octahedral = 1.56 * np.asarray(
        ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0),
         (0, -1, 0), (0, 0, 1), (0, 0, -1)),
        dtype=float,
    )
    axes = 1.60 * np.asarray(
        ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
        dtype=float,
    )
    cube = 2.10 / np.sqrt(3.0) * np.asarray(
        [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float
    )
    edges = []
    for zero_axis in range(3):
        for first in (-1, 1):
            for second in (-1, 1):
                point = [first, second]
                edges.append(tuple(0 if axis == zero_axis else point.pop(0) for axis in range(3)))
    edge_centres = 2.60 / np.sqrt(2.0) * np.asarray(edges, dtype=float)

    def ferrocene(label: str, lower_shift: float):
        ring_angles = np.arange(5) * 2.0 * np.pi / 5.0
        upper_carbon = np.column_stack(
            (1.67 * np.cos(ring_angles), 1.67 * np.sin(ring_angles), np.full(5, 1.65))
        )
        lower_carbon = np.column_stack(
            (
                1.67 * np.cos(ring_angles + lower_shift),
                1.67 * np.sin(ring_angles + lower_shift),
                np.full(5, -1.65),
            )
        )
        upper_hydrogen = np.column_stack(
            (2.75 * np.cos(ring_angles), 2.75 * np.sin(ring_angles), np.full(5, 1.65))
        )
        lower_hydrogen = np.column_stack(
            (
                2.75 * np.cos(ring_angles + lower_shift),
                2.75 * np.sin(ring_angles + lower_shift),
                np.full(5, -1.65),
            )
        )
        coordinates = np.vstack(
            (np.zeros((1, 3)), upper_carbon, lower_carbon, upper_hydrogen, lower_hydrogen)
        )
        return label, ("Fe",) + ("C",) * 10 + ("H",) * 10, coordinates

    def growing(label: str, shells: tuple[np.ndarray, ...]):
        coordinates = np.vstack((np.zeros((1, 3)), *shells))
        return label, ("Fe",) + ("H",) * (len(coordinates) - 1), coordinates

    return (
        ("H2O", ("O", "H", "H"), water),
        ("C6H6", ("C",) * 6 + ("H",) * 6, benzene),
        ("FeH4", ("Fe",) + ("H",) * 4, tetrahedral),
        ("SF6", ("S",) + ("F",) * 6, octahedral),
        ferrocene("FeCp2-D5h", 0.0),
        ferrocene("FeCp2-D5d", np.pi / 5.0),
        growing("Oh-7", (axes,)),
        growing("Oh-15", (axes, cube)),
        growing("Oh-27", (axes, cube, edge_centres)),
    )


def _run_case(
    label: str,
    atoms: tuple[str, ...],
    coordinates: np.ndarray,
    repeats: int,
    backend: str | None,
    maximum_scf_iterations: int,
) -> dict[str, object]:
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    full = GFN2Calculator(
        atoms,
        density_solver="diagonalization",
        diagonalizer_backend=backend,
        maximum_scf_iterations=maximum_scf_iterations,
    )
    blocked = GFN2Calculator(
        atoms,
        density_solver="diagonalization",
        diagonalizer_backend=backend,
        symmetry_contract=contract,
        maximum_scf_iterations=maximum_scf_iterations,
    )
    full.evaluate(coordinates)
    blocked.evaluate(coordinates)
    full_results = [full.evaluate(coordinates) for _ in range(repeats)]
    blocked_results = [blocked.evaluate(coordinates) for _ in range(repeats)]
    reference = full_results[-1]
    reduced = blocked_results[-1]
    assert reference.telemetry is not None and reduced.telemetry is not None
    energy_error = abs(reduced.energy_hartree - reference.energy_hartree)
    gradient_error = float(
        np.max(np.abs(reduced.gradient_hartree_per_bohr - reference.gradient_hartree_per_bohr))
    )
    # MPS currently diagonalizes in float32 (the platform does not expose a
    # stable float64 eigh kernel).  Keep the strict CPU/CUDA criterion while
    # recording the platform precision explicitly for reproducible reports.
    mps_backend = backend in {"mps", "torch-mps"}
    energy_tolerance = 2.0e-5 if mps_backend else 5.0e-10
    gradient_tolerance = 5.0e-7 if mps_backend else 5.0e-7
    if energy_error > energy_tolerance or gradient_error > gradient_tolerance:
        raise RuntimeError(f"{label} failed full/block parity")
    model = blocked._model(coordinates / 0.529177210903)
    adapter = model[-2]
    if adapter is None:
        raise RuntimeError(f"{label} produced no active symmetry adapter")
    algebra = symmetry_benchmark(adapter)
    full_time = median(result.telemetry.iscf_wall_seconds for result in full_results)
    blocked_time = median(result.telemetry.iscf_wall_seconds for result in blocked_results)
    return {
        "system": label,
        "point_group": contract.point_group,
        "atoms": len(atoms),
        "ao_dimension": algebra.ao_dimension,
        "block_labels": algebra.block_labels,
        "block_dimensions": algebra.block_dimensions,
        "full_matrix_bytes": algebra.dense_elements * 8,
        "blocked_matrix_bytes": algebra.blocked_elements * 8,
        "memory_reduction": algebra.storage_reduction,
        "full_iscf_seconds": full_time,
        "blocked_iscf_seconds": blocked_time,
        "iscf_speedup": full_time / blocked_time,
        "full_iterations": reference.iterations,
        "blocked_iterations": reduced.iterations,
        "energy_error_hartree": energy_error,
        "gradient_error_hartree_per_bohr": gradient_error,
        "backend": "auto" if backend is None else backend,
        "parity_tolerances": {
            "energy_hartree": energy_tolerance,
            "gradient_hartree_per_bohr": gradient_tolerance,
            "precision_note": "float32-mps" if mps_backend else "float64",
        },
        "full_total_seconds": median(result.telemetry.total_wall_seconds for result in full_results),
        "blocked_total_seconds": median(result.telemetry.total_wall_seconds for result in blocked_results),
        "blocked_device_transfers": max(
            result.telemetry.solver.device_transfers for result in blocked_results
        ),
        "blocked_peak_device_bytes": max(
            result.telemetry.solver.peak_device_bytes for result in blocked_results
        ),
        "blocked_peak_rss_bytes": max(
            result.telemetry.peak_rss_bytes for result in blocked_results
        ),
    }


def _latex(records: list[dict[str, object]]) -> str:
    rows = []
    for item in records:
        dimensions = ",".join(str(value) for value in item["block_dimensions"])
        rows.append(
            f'{item["system"]} & {item["point_group"]} & {item["ao_dimension"]} & '
            f'${dimensions}$ & {item["full_matrix_bytes"] / 1024:.2f} & '
            f'{item["blocked_matrix_bytes"] / 1024:.2f} & '
            f'{item["full_iscf_seconds"]:.4f} & {item["blocked_iscf_seconds"]:.4f} & '
            f'{item["iscf_speedup"]:.2f} \\\\'
        )
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latex-output", type=Path, required=True)
    parser.add_argument("--hardware-label", default=platform.machine())
    parser.add_argument("--backend", default=None)
    parser.add_argument(
        "--maximum-scf-iterations",
        type=int,
        default=600,
        help="ISCF iteration budget for difficult large benchmark systems",
    )
    parser.add_argument("--case", action="append", dest="cases")
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("benchmark repeat count must be positive")
    selected = _cases()
    if args.cases:
        requested = set(args.cases)
        selected = tuple(case for case in selected if case[0] in requested)
        missing = requested - {case[0] for case in selected}
        if missing:
            raise ValueError(f"unknown benchmark cases: {sorted(missing)}")
    if args.maximum_scf_iterations < 1:
        raise ValueError("maximum SCF iterations must be positive")
    records = [
        _run_case(*case, args.repeats, args.backend, args.maximum_scf_iterations)
        for case in selected
    ]
    payload = {
        "schema": "matrix.gfn2.symmetry-benchmark.v1",
        "repeats": args.repeats,
        "host": platform.node(),
        "platform": platform.platform(),
        "hardware": args.hardware_label,
        "backend": "auto" if args.backend is None else args.backend,
        "maximum_scf_iterations": args.maximum_scf_iterations,
        "runtime": _runtime_metadata(args.backend),
        "thread_limits": {
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.latex_output.parent.mkdir(parents=True, exist_ok=True)
    args.latex_output.write_text(_latex(records), encoding="utf-8")


if __name__ == "__main__":
    main()
