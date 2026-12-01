"""Cache-only adiabatic estimates for the 23 glycine torsional-bath bands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import (
    _torsion_definition,
)


def run(*, data_root: Path = ROOT, output: Path | None = None) -> dict:
    """Follow constrained-bath channels and solve each adiabatic rotor sector.

    The sector frequencies include torsion averaging of harmonic transverse
    frequencies. The equilibrium full-field PT2D results are retained only
    as a separate comparison, not combined with the sector frequencies.
    """
    data_root = Path(data_root)
    reference_path = (data_root / "reference.fchk" if
                      (data_root / "reference.fchk").exists() else
                      data_root / "reference/reference.fchk")
    hessians = data_root / ("hessians" if (data_root / "hessians").exists()
                            else "torsion_bath_curvatures")
    reference = read_gaussian_fchk(reference_path)
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    parent_frequency, parent_mode = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz0, MASSES, 3,
    )
    parent_weighted = parent_mode * np.repeat(np.sqrt(MASSES), 3)[:, None]
    roots = np.repeat(np.sqrt(MASSES), 3)
    curves = np.empty((33, 23))
    zpe = np.empty(33)
    previous = None
    reference_overlap = None
    reference_order = None
    minimum_tracking_overlap = np.ones(23)
    points_dir = data_root / ("points" if (data_root / "points").exists()
                              else "torsion_relaxed")
    for index in range(33):
        name = (f"point_{index // 2:02d}.json" if index % 2 == 0 else
                f"point_{index:02d}_n64.json")
        xyz = np.asarray(json.loads((points_dir / name).read_text())["xyz_bohr"])
        with np.load(hessians / f"point_{index:02d}.npz") as record:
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
            raise ValueError("analytical torsion B-prime is required")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        lagrangian = hessian - (gradient @ b / (b @ b)) * bprime
        frame = constrained_bath_frame(xyz, MASSES, b)
        cartesian = frame.basis / roots[:, None]
        eigenvalue, eigenvector = np.linalg.eigh(
            cartesian.T @ lagrangian @ cartesian,
        )
        if np.any(eigenvalue <= 0):
            raise ValueError(f"unstable constrained bath at scan point {index}")
        frequencies = np.sqrt(eigenvalue) * HESSIAN_EIGENVALUE_TO_CM
        weighted = frame.basis @ eigenvector
        zpe[index] = 0.5 * frequencies.sum()
        if previous is None:
            overlap = np.abs(parent_weighted[:, 1:].T @ weighted)
            parent_index, bath_index = linear_sum_assignment(-overlap)
            order = bath_index[np.argsort(parent_index)]
            reference_order = order.copy()
            reference_overlap = overlap[np.arange(23), order]
        else:
            overlap = np.abs(previous.T @ weighted)
            old_index, new_index = linear_sum_assignment(-overlap)
            order = new_index[np.argsort(old_index)]
            minimum_tracking_overlap = np.minimum(
                minimum_tracking_overlap, overlap[np.arange(23), order],
            )
        curves[index] = frequencies[order]
        previous = weighted[:, order]

    assert reference_overlap is not None and reference_order is not None
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    potential = np.asarray(scan["potential_cm"], dtype=float)
    inertia = np.asarray(scan["inertia_amu_bohr2"], dtype=float)
    if len(potential) != 64 or len(inertia) != 64:
        raise ValueError("expected the saved 64-point torsional scan")
    zpe_grid = np.empty(64)
    frequency_grid = np.empty((64, 23))
    zpe_grid[:33] = zpe - zpe[0]
    frequency_grid[:33] = curves
    for index in range(1, 32):
        zpe_grid[-index] = zpe_grid[index]
        frequency_grid[-index] = curves[index]
    ground = solve_periodic_torsion_dvr(
        potential + zpe_grid, inertia, level_count=2,
    )
    ground32 = solve_periodic_torsion_dvr(
        potential[::2] + zpe_grid[::2], inertia[::2], level_count=2,
    )
    zero = float(ground.energies_cm[0])
    zero32 = float(ground32.energies_cm[0])
    torsion_gap = float(ground.energies_cm[1] - zero)
    comparison_path = data_root / "comparison.json"
    comparison = json.loads(comparison_path.read_text()) if comparison_path.exists() else None
    rows = []
    for index in range(23):
        excited = solve_periodic_torsion_dvr(
            potential + zpe_grid + frequency_grid[:, index], inertia,
            level_count=1,
        )
        frequency = float(excited.energies_cm[0] - zero)
        excited32 = solve_periodic_torsion_dvr(
            potential[::2] + zpe_grid[::2] + frequency_grid[::2, index],
            inertia[::2], level_count=1,
        )
        frequency32 = float(excited32.energies_cm[0] - zero32)
        row = {
            "parent_mode_one_based": index + 2,
            "constrained_mode_one_based": int(reference_order[index] + 1),
            "parent_harmonic_cm": float(parent_frequency[index + 1]),
            "constrained_harmonic_cm": float(curves[0, index]),
            "parent_to_constrained_overlap": float(reference_overlap[index]),
            "minimum_adjacent_tracking_overlap": float(minimum_tracking_overlap[index]),
            "adiabatic_sector_cm": frequency,
            "grid32_minus_grid64_cm": frequency32 - frequency,
            "torsion_averaging_shift_cm": frequency - float(curves[0, index]),
        }
        row["parent_assignment_reliable"] = bool(reference_overlap[index] >= 0.95)
        if comparison is not None:
            row["full_field_pt2d_i_cm"] = float(
                comparison["esalci"]["fundamentals_cm"][index + 1],
            )
        rows.append(row)
    result = {
        "schema": "trinity.glycine_adiabatic_bath_fundamentals.v1",
        "method": "B3LYP-D3BJ/6-31G*",
        "backend": "G16.C02; saved electronic points only",
        "torsion_adiabatic_gap_cm": torsion_gap,
        "torsion_grid32_minus_grid64_cm": float(
            (ground32.energies_cm[1] - zero32) - torsion_gap,
        ),
        "bath_zpe_reference_cm": float(zpe[0]),
        "sector_definition": "E0[Vrel + transverse ZPE + omega_a(phi)] - E0[Vrel + transverse ZPE]",
        "limitations": (
            "Independent adiabatic one-quantum sectors omit off-diagonal "
            "excited-bath, kinetic derivative, and anharmonic torsion-bath "
            "couplings. Parent-mode assignments with reference overlap below "
            "0.95 are ambiguous. Adiabatic sector and PT2D frequencies "
            "belong to different Hamiltonian approximations."
        ),
        "bands": rows,
    }
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = run(data_root=args.data_root, output=args.output)
    for band in summary["bands"]:
        print(band)
