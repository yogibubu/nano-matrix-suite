"""Cache-only harmonic channel-count screen for the glycine-I torsion.

This screens how many equilibrium bath directions must be retained before a
local harmonic projection reproduces the full transverse zero-point potential.
It is not a kinetic-coupling calculation or a mixed DVR/PT2D spectrum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import _scan_arrays


def run(*, data_root: Path = ROOT, output: Path | None = None) -> dict:
    data_root = Path(data_root)
    xyz, gradient, hessian, _, _ = _scan_arrays(data_root)
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    frames = []
    fields = []
    for index in range(64):
        definition = _torsion_definition(xyz[index] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        )
        if derivative.numerical_fallback_primitives:
            raise ValueError("channel screen requires analytic SMITH B-prime")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        multiplier = gradient[index] @ b / (b @ b)
        frame = constrained_bath_frame(xyz[index], MASSES, b)
        cartesian = frame.basis / mass_root[:, None]
        field = cartesian.T @ (hessian[index] - multiplier * bprime) @ cartesian
        if np.linalg.eigvalsh(field)[0] <= 0:
            raise ValueError(f"transverse field unstable at {index}")
        frames.append(frame)
        fields.append(field)
    reference_eigenvalues, reference_eigenvectors = np.linalg.eigh(fields[0])
    reference_channels = frames[0].basis @ reference_eigenvectors
    # First two directions have the largest equilibrium mixed kinetic terms;
    # larger sets test whether the conclusion survives adding low modes.
    groups = ((0,), (2,), (0, 2), (0, 2, 4, 6),
              tuple(range(8)), tuple(range(16)), tuple(range(23)))
    full_zpe = np.array([
        0.5 * np.sqrt(np.linalg.eigvalsh(field)).sum() * HESSIAN_EIGENVALUE_TO_CM
        for field in fields
    ])
    potential = np.asarray(scan["potential_cm"], dtype=float)
    inertia = np.asarray(scan["inertia_amu_bohr2"], dtype=float)
    baseline = solve_periodic_torsion_dvr(potential + full_zpe - full_zpe[0],
                                           inertia, level_count=2)
    baseline_gap = float(baseline.energies_cm[1] - baseline.energies_cm[0])
    entries = []
    for group in groups:
        projected_zpe = np.empty(64)
        smallest_projection_singular = 1.0
        for index, (frame, field) in enumerate(zip(frames, fields, strict=True)):
            coefficients = frame.basis.T @ reference_channels[:, group]
            singular = np.linalg.svd(coefficients, compute_uv=False)
            smallest_projection_singular = min(smallest_projection_singular,
                                               float(min(singular)))
            selected, _ = np.linalg.qr(coefficients)
            remaining = null_space(selected.T)
            selected_field = selected.T @ field @ selected
            value = np.sqrt(np.linalg.eigvalsh(selected_field)).sum()
            if len(group) < 23:
                remaining_field = remaining.T @ field @ remaining
                value += np.sqrt(np.linalg.eigvalsh(remaining_field)).sum()
            projected_zpe[index] = 0.5 * value * HESSIAN_EIGENVALUE_TO_CM
        projected = solve_periodic_torsion_dvr(
            potential + projected_zpe - projected_zpe[0], inertia, level_count=2,
        )
        gap = float(projected.energies_cm[1] - projected.energies_cm[0])
        entries.append({
            "reference_modes_zero_based": list(group),
            "channel_count": len(group),
            "minimum_projected_subspace_singular_value": smallest_projection_singular,
            "maximum_absolute_zpe_error_cm": float(max(abs(projected_zpe - full_zpe))),
            "first_gap_cm": gap,
            "first_gap_error_cm": gap - baseline_gap,
        })
    result = {
        "schema": "trinity.glycine_torsion_channel_screen.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "reference_constrained_bath_frequencies_cm": (
            np.sqrt(reference_eigenvalues) * HESSIAN_EIGENVALUE_TO_CM).tolist(),
        "full_bath_adiabatic_first_gap_cm": baseline_gap,
        "entries": entries,
        "model_limit": ("harmonic ZPE projection only; no derivative couplings or "
                        "mixed torsion-bath kinetic diagonalization"),
    }
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output), indent=2))
