"""Audit every omitted glycine torsional bath channel from saved tensors.

The covariant kinetic metric at the constrained path has the block form
[[a, c.T], [c, I]].  Its complete-bath Schur complement is a - sum(c**2).
This exact path-level identity diagnoses channel omission; it does not
substitute for a quantum coupled-channel torsional spectrum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import _projected_tangent
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import (
    _torsion_definition,
)
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import (
    _scan_arrays,
)


def run(*, data_root: Path = ROOT, output: Path | None = None) -> dict:
    source = Path(data_root) / "torsion_moving_bath.json"
    saved = json.loads(source.read_text())
    entries = saved["entries"]
    a = np.asarray([entry["path_inertia_amu_bohr2"] for entry in entries])
    c = np.asarray([entry["mixed_local_channels_amu_sqrt_bohr"] for entry in entries])
    normal = np.asarray([entry["normal_inertia_amu_bohr2"] for entry in entries])
    if c.shape != (len(entries), 23) or np.any(a <= 0) or np.any(normal <= 0):
        raise ValueError("the saved bath metric is incomplete or nonpositive")
    schur = a - np.sum(c * c, axis=1)
    error = float(np.max(np.abs(schur - normal)))
    if error > 1e-9:
        raise ValueError(f"full-bath Schur identity fails: {error}")
    selected = (0, 2, 3)
    omitted = tuple(index for index in range(23) if index not in selected)

    def fraction(indices: tuple[int, ...]) -> np.ndarray:
        return np.sum(c[:, indices] ** 2, axis=1) / a

    individual = [
        {
            "index_zero_based": index,
            "maximum_fraction_of_path_metric": float(np.max(c[:, index] ** 2 / a)),
            "mean_fraction_of_path_metric": float(np.mean(c[:, index] ** 2 / a)),
        }
        for index in omitted
    ]
    individual.sort(key=lambda row: row["maximum_fraction_of_path_metric"],
                    reverse=True)
    other_nineteen = tuple(index for index in omitted if index != 1)
    selected_schur = a - np.sum(c[:, selected] ** 2, axis=1)
    frequencies = np.asarray([entry["transverse_frequencies_cm"] for entry in entries])
    transition_cm = 75.0
    kinetic_response = (transition_cm**2 * c**2
                        / (frequencies**2 - transition_cm**2) / a[:, None])
    if np.any(frequencies <= transition_cm):
        raise ValueError("kinetic-only response has a local bath pole")

    # At the minimum, all 23 Cartesian vibrational directions are spanned.
    # The generalized Hessian problem therefore provides an independent,
    # exact harmonic check on the omitted-channel approximation.
    xyz, gradient, hessian, dipole, dipole_jacobian = _scan_arrays(Path(data_root))
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real[0]
    weighted_tangent = -_projected_tangent(xyz[0], tangent)
    definition = _torsion_definition(xyz[0] * BOHR_TO_ANGSTROM)
    b = np.asarray(build_gic_b_matrix(
        definition, coordinates_angstrom=xyz[0] * BOHR_TO_ANGSTROM,
    ).rows).reshape(-1) * BOHR_TO_ANGSTROM
    frame = constrained_bath_frame(xyz[0], MASSES, b)
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    bath_cartesian = frame.basis / mass_root[:, None]
    _, local_modes = np.linalg.eigh(bath_cartesian.T @ hessian[0] @ bath_cartesian)
    directions = np.column_stack((weighted_tangent, frame.basis @ local_modes))
    if abs(directions[:, 0] @ directions[:, 0] - a[0]) > 1e-9:
        raise ValueError("harmonic tangent and saved kinetic metric disagree")

    def harmonic(indices: tuple[int, ...]) -> dict:
        chosen = (0,) + tuple(index + 1 for index in indices)
        cartesian = directions[:, chosen] / mass_root[:, None]
        weighted = directions[:, chosen]
        eigenvalues, eigenvectors = eigh(
            cartesian.T @ hessian[0] @ cartesian,
            weighted.T @ weighted,
        )
        transition_derivative = dipole_jacobian[0] @ cartesian @ eigenvectors[:, 0]
        return {
            "frequency_cm": float(np.sqrt(eigenvalues[0])
                                  * HESSIAN_EIGENVALUE_TO_CM),
            "squared_transition_dipole_derivative_au": float(
                transition_derivative @ transition_derivative),
        }

    harmonic_selected = harmonic(selected)
    harmonic_full = harmonic(tuple(range(23)))
    reference_harmonic = json.loads(
        (Path(data_root) / "torsion_dvr_relaxed.json").read_text()
    )["harmonic_mode_cm"]
    if abs(harmonic_full["frequency_cm"] - reference_harmonic) > 1e-6:
        raise ValueError("complete generalized Hessian does not reproduce the harmonic mode")
    dipole_path_derivative = np.fft.ifft(
        (1j * wave_numbers)[:, None] * np.fft.fft(dipole, axis=0), axis=0,
    ).real
    mode_1_dipole_ratios = []
    other_19_dipole_ratios = []
    omitted_20_dipole_ratios = []
    for index in range(len(entries)):
        definition = _torsion_definition(xyz[index] * BOHR_TO_ANGSTROM)
        row = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        )
        if derivative.numerical_fallback_primitives:
            raise ValueError("analytic torsion B-prime required")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        frame = constrained_bath_frame(xyz[index], MASSES, row)
        cartesian = frame.basis / mass_root[:, None]
        lagrangian = (hessian[index]
                      - (gradient[index] @ row / (row @ row)) * bprime)
        eigenvalues, eigenvectors = np.linalg.eigh(
            cartesian.T @ lagrangian @ cartesian)
        local_frequencies = np.sqrt(eigenvalues) * HESSIAN_EIGENVALUE_TO_CM
        if np.max(np.abs(local_frequencies - frequencies[index])) > 1e-6:
            raise ValueError("local mode order differs from saved metric channels")
        dipole_gradient = dipole_jacobian[index] @ cartesian @ eigenvectors
        response = (transition_cm**2 * c[index]
                    / (frequencies[index]**2 - transition_cm**2))
        path_norm = float(np.linalg.norm(dipole_path_derivative[index]))
        if path_norm <= 1e-10:
            raise ValueError("vanishing path dipole derivative prevents ratio audit")
        mode_1_dipole_ratios.append(float(np.linalg.norm(
            dipole_gradient[:, 1] * response[1]) / path_norm))
        other_19_dipole_ratios.append(float(np.linalg.norm(
            dipole_gradient[:, other_nineteen] @ response[list(other_nineteen)])
            / path_norm))
        omitted_20_dipole_ratios.append(float(np.linalg.norm(
            dipole_gradient[:, omitted] @ response[list(omitted)]) / path_norm))
    report = {
        "schema": "trinity.glycine_torsion_omitted_channel_audit.v1",
        "source": "torsion_moving_bath.json",
        "scan_point_count": len(entries),
        "selected_indices_zero_based": list(selected),
        "omitted_indices_zero_based": list(omitted),
        "maximum_schur_identity_error_amu_bohr2": error,
        "maximum_omitted_fraction_of_path_metric": float(max(fraction(omitted))),
        "maximum_mode_1_fraction_of_path_metric": float(max(fraction((1,)))),
        "maximum_other_19_fraction_of_path_metric": float(max(fraction(other_nineteen))),
        "selected_only_to_full_schur_inertia_ratio_range": [
            float(min(selected_schur / normal)), float(max(selected_schur / normal))],
        "harmonic_equilibrium": {
            "selected_three": harmonic_selected,
            "all_twenty_three": harmonic_full,
            "frequency_shift_all_minus_selected_cm": (
                harmonic_full["frequency_cm"] - harmonic_selected["frequency_cm"]),
            "transition_strength_ratio_all_over_selected": (
                harmonic_full["squared_transition_dipole_derivative_au"]
                / harmonic_selected["squared_transition_dipole_derivative_au"]),
        },
        "kinetic_only_response_at_75_cm": {
            "formula": "nu^2*c_k^2/[a*(omega_k^2-nu^2)]",
            "maximum_mode_1_fraction": float(np.max(kinetic_response[:, 1])),
            "maximum_other_19_fraction": float(np.max(
                np.sum(kinetic_response[:, other_nineteen], axis=1))),
            "maximum_omitted_20_fraction": float(np.max(
                np.sum(kinetic_response[:, omitted], axis=1))),
            "maximum_mode_1_local_dipole_derivative_ratio": max(mode_1_dipole_ratios),
            "maximum_other_19_local_dipole_derivative_ratio": max(other_19_dipole_ratios),
            "maximum_omitted_20_local_dipole_derivative_ratio": max(omitted_20_dipole_ratios),
        },
        "omitted_channel_ranking": individual,
        "conclusion": ("The complete harmonic calculation finds only a small "
                       "frequency shift from the 20 omitted modes at equilibrium. "
                       "Mode 1 has appreciable kinetic coupling away from the "
                       "minimum, so the three-channel anharmonic result cannot "
                       "yet be certified. The remaining 19 have a much smaller "
                       "kinetic-only response at 75 cm^-1, but their derivative "
                       "couplings and dipole response require a separate check."),
        "interpretation_limit": ("This is an exact metric decomposition at the stored "
                                 "constrained path and an exact harmonic calculation "
                                 "at equilibrium. The 75 cm^-1 response includes "
                                 "only mixed kinetic terms and is not a bound on "
                                 "the anharmonic band or intensity."),
    }
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output), indent=2))
