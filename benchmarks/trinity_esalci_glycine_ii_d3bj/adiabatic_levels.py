"""Adiabatic torsional levels for both glycine conformers from saved points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import (
    _torsion_definition,
)


def _name(index: int, *, conformer: str) -> str:
    return (f"point_{index // 2:02d}" if index % 2 == 0
            else f"point_{index:02d}_n64")


def bath_zpe_at_point(root: Path, *, index: int, conformer: str) -> float:
    root = Path(root)
    name = _name(index, conformer=conformer)
    xyz = np.asarray(json.loads((root / "torsion_relaxed" /
                                 f"{name}.json").read_text())["xyz_bohr"])
    hessian_name = (f"point_{index:02d}" if conformer == "I" else name)
    with np.load(root / "torsion_bath_curvatures" /
                 f"{hessian_name}.npz") as record:
        hessian = np.asarray(record["hessian"])
        gradient = np.asarray(record["gradient"])
    definition = _torsion_definition(xyz * BOHR_TO_ANGSTROM)
    b = np.asarray(build_gic_b_matrix(
        definition, coordinates_angstrom=xyz * BOHR_TO_ANGSTROM,
    ).rows).reshape(-1) * BOHR_TO_ANGSTROM
    derivative = build_sparse_gic_b_matrix_derivative(
        definition, coordinates_angstrom=xyz * BOHR_TO_ANGSTROM,
    )
    if derivative.numerical_fallback_primitives:
        raise ValueError("analytic torsional B-prime is required")
    bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
    lagrangian = hessian - (gradient @ b / (b @ b)) * bprime
    frame = constrained_bath_frame(xyz, MASSES, b)
    cartesian = frame.basis / np.repeat(np.sqrt(MASSES), 3)[:, None]
    eigenvalues = np.linalg.eigvalsh(cartesian.T @ lagrangian @ cartesian)
    if np.any(eigenvalues <= 0):
        raise ValueError(f"unstable constrained bath at scan point {index}")
    return float(0.5 * np.sum(
        np.sqrt(eigenvalues) * HESSIAN_EIGENVALUE_TO_CM
    ))


def adiabatic_levels(root: Path, *, conformer: str,
                     level_count: int = 24) -> dict:
    """Use the same constrained-Hessian bath correction as glycine I."""
    root = Path(root)
    if conformer not in {"I", "II"}:
        raise ValueError("conformer must be I or II")
    scan = json.loads((root / "torsion_dvr_relaxed.json").read_text())
    potential = np.asarray(scan["potential_cm"], dtype=float)
    inertia = np.asarray(scan["inertia_amu_bohr2"], dtype=float)
    if len(potential) != 64:
        raise ValueError("the adiabatic comparison requires the 64-point scan")
    bath = np.empty(64)
    count = 33 if conformer == "I" else 64
    for index in range(count):
        bath[index] = bath_zpe_at_point(
            root, index=index, conformer=conformer,
        )
    if conformer == "I":
        for index in range(1, 32):
            bath[-index] = bath[index]
    adiabatic = potential + bath - bath[0]
    dvr = solve_periodic_torsion_dvr(
        adiabatic, inertia, level_count=level_count,
    )
    coarse = solve_periodic_torsion_dvr(
        adiabatic[::2], inertia[::2], level_count=min(level_count, 16),
    )
    levels = dvr.energies_cm - dvr.energies_cm[0]
    return {
        "conformer": conformer,
        "bath_zpe_at_reference_cm": float(bath[0]),
        "adiabatic_zpe_cm": float(bath[0] + dvr.energies_cm[0]),
        "adiabatic_levels_relative_cm": levels.tolist(),
        "grid32_minus_grid64_first_gap_cm": float(
            (coarse.energies_cm[1] - coarse.energies_cm[0]) - levels[1]
        ),
        "bath_zpe_range_cm": [float(bath.min()), float(bath.max())],
        "adiabatic_potential_cm": adiabatic.tolist(),
    }
