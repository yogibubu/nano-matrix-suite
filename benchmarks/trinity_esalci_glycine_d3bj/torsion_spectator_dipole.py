"""Cached linear dipole response of glycine's 19 high-frequency bath modes.

The local harmonic equations eliminate the spectator displacement at a
specified torsional transition frequency.  This is the kinetic, linear-dipole
part of the projected transition operator, not a complete dipole surface.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import _scan_arrays


def run(*, data_root: Path = ROOT, transition_cm: float,
        output: Path | None = None) -> dict:
    if transition_cm <= 0:
        raise ValueError("transition frequency must be positive")
    data_root = Path(data_root)
    xyz, gradient, hessian, dipole, dipole_jacobian = _scan_arrays(data_root)
    bath = json.loads((data_root / "torsion_moving_bath.json").read_text())
    entries = bath["entries"]
    if len(entries) != 33:
        raise ValueError("expected the 33 independent constrained scan points")
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    local_derivative = np.empty((64, 3))
    coupling = np.empty((64, 19))
    dipole_gradient = np.empty((64, 19, 3))
    spectator_frequency = np.empty((64, 19))
    path_inertia = np.empty(64)
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    path_tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0),
        axis=0).real.reshape(64, 30) * mass_root
    for j in range(64):
        definition = _torsion_definition(xyz[j] * BOHR_TO_ANGSTROM)
        row = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM)
        if derivative.numerical_fallback_primitives:
            raise ValueError("analytic torsion B-prime is required")
        row_prime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        lagrangian = (hessian[j]
                      - (gradient[j] @ row / (row @ row)) * row_prime)
        frame = constrained_bath_frame(xyz[j], MASSES, row)
        cartesian = frame.basis / mass_root[:, None]
        eigenvalues, eigenvectors = np.linalg.eigh(cartesian.T @ lagrangian @ cartesian)
        frequencies = np.sqrt(eigenvalues) * HESSIAN_EIGENVALUE_TO_CM
        saved = entries[j if j <= 32 else 64 - j]
        if np.max(np.abs(frequencies - saved["transverse_frequencies_cm"])) > 1e-5:
            raise ValueError(f"cached bath frequency mismatch at {j}")
        if np.any(frequencies[4:] <= transition_cm):
            raise ValueError("spectator pole: promote the resonant mode to the explicit block")
        # Recompute c in this eigenvector gauge: its product with D is invariant
        # under sign changes and orthogonal rotations of a degenerate block.
        tangent = path_tangent[j]
        c = eigenvectors.T @ frame.basis.T @ tangent
        d = dipole_jacobian[j] @ cartesian @ eigenvectors
        response = transition_cm**2 * c[4:] / (frequencies[4:]**2 - transition_cm**2)
        local_derivative[j] = d[:, 4:] @ response
        coupling[j] = c[4:]
        dipole_gradient[j] = d[:, 4:].T
        spectator_frequency[j] = frequencies[4:]
        path_inertia[j] = tangent @ tangent
    dipole_prime = np.fft.ifft(
        (1j * np.fft.fftfreq(64, d=1 / 64))[:, None] * np.fft.fft(dipole, axis=0),
        axis=0).real
    result = {
        "schema": "trinity.glycine_torsion_spectator_dipole.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "transition_cm": float(transition_cm),
        "spectator_indices_zero_based": list(range(4, 23)),
        "formula": "delta_mu_prime=sum_{a=4}^{22} D_a*nu^2*c_a/(omega_a^2-nu^2)",
        "derivative_correction_au_per_radian": local_derivative.tolist(),
        "mixed_metric_c_amu_sqrt_bohr": coupling.tolist(),
        "dipole_gradient_au_per_sqrt_amu_bohr": dipole_gradient.tolist(),
        "spectator_frequencies_cm": spectator_frequency.tolist(),
        "path_inertia_amu_bohr2": path_inertia.tolist(),
        "mean_local_derivative_au_per_radian": np.mean(local_derivative, axis=0).tolist(),
        "maximum_local_derivative_ratio": float(np.max(
            np.linalg.norm(local_derivative, axis=1)
            / np.linalg.norm(dipole_prime, axis=1))),
        "limit": "The local derivative is not integrated into a periodic dipole; use the transition-frequency kinetic operator. No bath dipole curvature, potential or higher-order response.",
    }
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--transition-cm", type=float, required=True)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root,
                         transition_cm=options.transition_cm,
                         output=options.output), indent=2))
