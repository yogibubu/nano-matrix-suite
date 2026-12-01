"""Periodic one-dimensional control for the isolated HOOH torsion.

The scan is rigid and uses G16.C02; the saved ESALC fields use PySCF.
The DVR therefore diagnoses the large-amplitude coordinate and is not
substituted for a matched-surface molecular PT2D result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.constants import angstrom, atomic_mass, c, h, hbar
from scipy.linalg import eigh


ROOT = Path(__file__).resolve().parent
SCAN = ROOT.parents[1] / "tests/fixtures/trinity_h2o2_torsion_scan_g16.json"
MASSES = np.array((15.99491461957, 15.99491461957,
                   1.00782503223, 1.00782503223))
CM_PER_HARTREE = 219474.63137


def _torsion_inertia(xyz: np.ndarray, reference_angle: float,
                     angle: float) -> float:
    axis = xyz[1] - xyz[0]
    axis /= np.linalg.norm(axis)
    oh = xyz[3] - xyz[1]
    delta = angle - reference_angle
    rotated = (oh * np.cos(delta) + np.cross(axis, oh) * np.sin(delta)
               + axis * np.dot(axis, oh) * (1 - np.cos(delta)))
    positions = xyz.copy()
    positions[3] = xyz[1] + rotated
    tangent = np.zeros((4, 3))
    tangent[3] = np.cross(axis, rotated)
    centered = positions - np.average(positions, axis=0, weights=MASSES)
    tangent -= np.average(tangent, axis=0, weights=MASSES)
    rotations = np.column_stack([
        np.cross(unit, centered).ravel() for unit in np.eye(3)
    ])
    weights = np.repeat(MASSES, 3)
    rigid_coefficients = np.linalg.lstsq(
        rotations * np.sqrt(weights[:, None]),
        tangent.ravel() * np.sqrt(weights), rcond=None,
    )[0]
    internal_tangent = tangent.ravel() - rotations @ rigid_coefficients
    return float(np.dot(weights, internal_tangent**2))


def _dvr_levels(coefficients: np.ndarray, xyz: np.ndarray,
                reference_angle: float, grid_size: int) -> tuple[np.ndarray, float, float]:
    grid = np.arange(grid_size) * (2 * np.pi / grid_size)
    potential = sum(
        coefficient * np.cos(index * grid)
        for index, coefficient in enumerate(coefficients)
    )
    inertia = np.array([
        _torsion_inertia(xyz, reference_angle, angle) for angle in grid
    ])
    kinetic_coefficient = (
        hbar**2 / (2 * inertia * atomic_mass * angstrom**2) / (h * c * 100)
    )
    fourier = np.fft.fft(np.eye(grid_size), axis=0, norm="ortho")
    wave_number = np.fft.fftfreq(grid_size, d=1 / grid_size)
    derivative = fourier.conj().T @ (1j * wave_number[:, None] * fourier)
    hamiltonian = (
        derivative.conj().T @ (kinetic_coefficient[:, None] * derivative)
        + np.diag(potential)
    )
    if np.max(np.abs(hamiltonian - hamiltonian.conj().T)) > 1e-8:
        raise ValueError("torsional DVR Hamiltonian is not Hermitian")
    levels = eigh(hamiltonian, eigvals_only=True)[:6]
    return levels - levels[0], float(inertia.min()), float(inertia.max())


def run() -> dict:
    scan = json.loads(SCAN.read_text())
    angles = np.asarray(scan["angles_rad"], dtype=float)
    energies = np.asarray(scan["energies_hartree"], dtype=float)
    xyz = np.asarray(scan["reference_geometry_angstrom"], dtype=float)
    if (angles.shape != (13,) or energies.shape != (13,)
            or not np.allclose(angles, np.linspace(0, np.pi, 13))
            or xyz.shape != (4, 3)):
        raise ValueError("the 13-point half-period torsion scan is incomplete")
    relative = (energies - energies.min()) * CM_PER_HARTREE
    fits = {}
    for order in (4, 6, 8):
        matrix = np.column_stack([
            np.cos(index * angles) for index in range(order + 1)
        ])
        coefficients = np.linalg.lstsq(matrix, relative, rcond=None)[0]
        fit_error = float(np.max(np.abs(matrix @ coefficients - relative)))
        levels_128, _, _ = _dvr_levels(
            coefficients, xyz, scan["reference_dihedral_rad"], 128
        )
        levels_256, inertia_min, inertia_max = _dvr_levels(
            coefficients, xyz, scan["reference_dihedral_rad"], 256
        )
        fits[str(order)] = {
            "scan_fit_max_abs_cm": fit_error,
            "transition_levels_256_cm": levels_256.tolist(),
            "grid_128_to_256_max_abs_cm": float(
                np.max(np.abs(levels_128 - levels_256))
            ),
        }
    comparison = json.loads((ROOT / "comparison.json").read_text())
    i = comparison["esalci"]
    c_chart = comparison["esalcc"]
    bath_frequency_gap = np.abs(
        np.asarray(i["fundamentals_cm"][1:])
        - np.asarray(c_chart["fundamentals_cm"][1:])
    )
    bath_ir_gap = np.abs(
        np.asarray(i["fundamental_ir_km_mol"][1:])
        - np.asarray(c_chart["fundamental_ir_km_mol"][1:])
    )
    report = {
        "schema": "matrix.trinity.h2o2_torsion_bath_diagnostic.v1",
        "scan_type": "rigid one-dimensional G16.C02 B3LYP/6-31G(d)",
        "dvr_kinetic_operator": "-d/dphi B(phi) d/dphi with Eckart-projected inertia",
        "scan_minimum_angle_rad": float(angles[np.argmin(energies)]),
        "scan_trans_barrier_cm": float(relative[-1]),
        "scan_cis_barrier_cm": float(relative[0]),
        "inertia_range_amu_angstrom2": [inertia_min, inertia_max],
        "fourier_fits": fits,
        "matched_pyscf_pt2d": {
            "torsion_harmonic_i_c_cm": [
                i["harmonic_cm"][0], c_chart["harmonic_cm"][0]
            ],
            "torsion_fundamental_i_c_cm": [
                i["fundamentals_cm"][0], c_chart["fundamentals_cm"][0]
            ],
            "five_mode_bath_max_i_c_fundamental_gap_cm": float(
                bath_frequency_gap.max()
            ),
            "five_mode_bath_max_i_c_ir_gap_km_mol": float(bath_ir_gap.max()),
        },
        "comparison_limit": (
            "The rigid G16 torsional DVR and the PySCF full-dimensional "
            "PT2D fields are not on the same electronic surface; the DVR "
            "levels are a large-amplitude diagnostic, not replacement "
            "molecular fundamentals."
        ),
    }
    (ROOT / "torsion_dvr_control.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
