#!/usr/bin/env python3
"""Qualify matrix-free two-photon TDA response and its locality scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np


SCHEMA = "matrix.tda.two_photon_qualification.v1"


def _problem(size: int):
    from matrix_gfn2 import PairPackedSTDAOperator, SparseConfigurationDipole

    diagonal = np.ones(size)
    rows = np.arange(1, size, dtype=np.int64)
    columns = rows - 1
    couplings = np.full(size - 1, 0.05)
    operator = PairPackedSTDAOperator(diagonal, rows, columns, couplings, 0.0)
    index = np.arange(1, size + 1, dtype=float)
    target = np.sin(size * np.pi * index / (size + 1.0))
    target /= np.linalg.norm(target)
    energy = 1.0 + 0.1 * np.cos(size * np.pi / (size + 1.0))
    ground = np.vstack(
        (
            np.sin(0.31 * index),
            np.cos(0.23 * index),
            np.sin(0.17 * index + 0.4),
        )
    )
    ground /= np.linalg.norm(ground, axis=1)[:, None]
    values = np.column_stack(
        (
            0.2 + 0.01 * np.sin(index),
            -0.1 + 0.02 * np.cos(index),
            0.15 + 0.01 * np.sin(0.5 * index),
        )
    )
    dipole = SparseConfigurationDipole(
        np.arange(size, dtype=np.int64),
        np.arange(size, dtype=np.int64) + size,
        ground,
        np.arange(size, dtype=np.int64),
        np.arange(size, dtype=np.int64),
        values,
    )
    return operator, dipole, target, float(energy)


def _dense_parity() -> dict[str, float]:
    from matrix_gfn2 import tda_two_photon_response

    operator, dipole, target, energy = _problem(12)
    result = tda_two_photon_response(
        operator.apply,
        dipole,
        target,
        energy,
        hamiltonian_diagonal_hartree=operator.diagonal_hartree,
    )
    matrix = np.diag(operator.diagonal_hartree)
    matrix[operator.rows, operator.columns] = operator.values_hartree
    matrix[operator.columns, operator.rows] = operator.values_hartree
    inverse = np.linalg.inv(matrix - result.photon_energy_hartree * np.eye(12))
    reference = np.empty((3, 3))
    for first in range(3):
        for second in range(3):
            reference[first, second] = target @ (
                dipole.apply(first, inverse @ dipole.ground_vectors[second])
                + dipole.apply(second, inverse @ dipole.ground_vectors[first])
            )
    return {
        "dimension": 12,
        "tensor_max_residual_au": float(
            np.max(np.abs(result.transition_tensor_au - reference))
        ),
        "response_max_residual": float(np.max(result.response_residual_norms)),
    }


def _damped_dense_parity() -> dict[str, float]:
    from matrix_gfn2 import tda_two_photon_response

    operator, dipole, target, energy = _problem(12)
    photon = float(operator.diagonal_hartree[0])
    damping = 0.01
    result = tda_two_photon_response(
        operator.apply,
        dipole,
        target,
        energy,
        photon_energy_hartree=photon,
        hamiltonian_diagonal_hartree=operator.diagonal_hartree,
        damping_hartree=damping,
    )
    matrix = np.diag(operator.diagonal_hartree)
    matrix[operator.rows, operator.columns] = operator.values_hartree
    matrix[operator.columns, operator.rows] = operator.values_hartree
    inverse = np.linalg.inv(
        matrix - (photon + 1j * damping) * np.eye(len(matrix))
    )
    reference = np.empty((3, 3), dtype=complex)
    for first in range(3):
        for second in range(3):
            reference[first, second] = target @ (
                dipole.apply(first, inverse @ dipole.ground_vectors[second])
                + dipole.apply(second, inverse @ dipole.ground_vectors[first])
            )
    return {
        "dimension": 12,
        "photon_energy_hartree": photon,
        "damping_hartree_hwhm": damping,
        "linewidth_hartree_fwhm": result.linewidth_fwhm_hartree,
        "tensor_max_residual_au": float(
            np.max(np.abs(result.transition_tensor_au - reference))
        ),
        "response_max_residual": float(np.max(result.response_residual_norms)),
    }


def _timing_record(
    size: int, repeats: int, *, damped_resonant: bool
) -> dict[str, float | int]:
    from matrix_gfn2 import tda_two_photon_response

    operator, dipole, target, energy = _problem(size)
    timings = []
    result = None
    for _ in range(repeats + 1):
        started = time.perf_counter()
        result = tda_two_photon_response(
            operator.apply,
            dipole,
            target,
            energy,
            photon_energy_hartree=(
                float(operator.diagonal_hartree[0]) if damped_resonant else None
            ),
            hamiltonian_diagonal_hartree=operator.diagonal_hartree,
            damping_hartree=0.01 if damped_resonant else 0.0,
            tolerance=1.0e-9,
            maximum_iterations=200,
        )
        timings.append(time.perf_counter() - started)
    assert result is not None
    return {
        "configurations": int(size),
        "hamiltonian_nonzeros": int(operator.nonzero_count),
        "dipole_nonzeros": int(dipole.nonzero_count),
        "median_seconds": float(np.median(timings[1:])),
        "maximum_iterations": int(np.max(result.response_iterations)),
        "maximum_residual": float(np.max(result.response_residual_norms)),
        "damping_hartree_hwhm": float(result.damping_hartree),
        "estimated_peak_working_set_bytes": int(
            operator.diagonal_hartree.nbytes
            + operator.rows.nbytes
            + operator.columns.nbytes
            + operator.values_hartree.nbytes
            + dipole.occupied_orbitals.nbytes
            + dipole.virtual_orbitals.nbytes
            + dipole.ground_vectors.nbytes
            + dipole.rows.nbytes
            + dipole.columns.nbytes
            + dipole.values.nbytes
            + target.nbytes
            + (int(np.max(result.response_iterations)) + 2)
            * size
            * (16 if damped_resonant else 8)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/science/data/tda-two-photon-qualification-v1.json"),
    )
    parser.add_argument("--repeats", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        raise SystemExit("repeats must be positive")
    sizes_to_run = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
    records = [
        _timing_record(size, arguments.repeats, damped_resonant=False)
        for size in sizes_to_run
    ]
    damped_records = [
        _timing_record(size, arguments.repeats, damped_resonant=True)
        for size in sizes_to_run[:-1]
    ]
    sizes = np.asarray([item["configurations"] for item in records], dtype=float)
    timings = np.asarray([item["median_seconds"] for item in records], dtype=float)
    exponent = float(np.polyfit(np.log(sizes[-5:]), np.log(timings[-5:]), 1)[0])
    damped_sizes = np.asarray(
        [item["configurations"] for item in damped_records], dtype=float
    )
    damped_timings = np.asarray(
        [item["median_seconds"] for item in damped_records], dtype=float
    )
    damped_exponent = float(
        np.polyfit(np.log(damped_sizes[-5:]), np.log(damped_timings[-5:]), 1)[0]
    )
    document = {
        "schema": SCHEMA,
        "method": "matrix-free degenerate TDA two-photon response",
        "dense_parity": _dense_parity(),
        "damped_dense_parity": _damped_dense_parity(),
        "scaling": records,
        "fitted_time_exponent": exponent,
        "damped_resonant_scaling": damped_records,
        "damped_resonant_fitted_time_exponent": damped_exponent,
        "storage_policy": "pair-packed Hamiltonian and sparse one-body dipole adjacency",
        "response_policy": "three shifted GMRES solves; fixed tolerance and locality",
        "resonance_policy": (
            "causal omega+i*gamma resolvent; gamma is Lorentzian HWHM and FWHM=2*gamma"
        ),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
