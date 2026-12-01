"""Fixed ESALC-I quartic with a torsion-only higher-order cosine correction.

The potential is one Taylor field at the archived reference geometry.  Its
torsional coordinate is z = cos(phi) - cos(phi0).  Only pure z powers above
degree four are fitted to the matched G16 rigid torsion scan.  The periodic
phi grid retains both sheets of z, and therefore both tunnelling parities.
"""

import bootstrap  # noqa: F401

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path
import json

import numpy as np
from numpy.polynomial.polynomial import polymul

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr

from benchmarks.trinity_esalci_h2o2_b3lyp.torsion_dvr_control import _torsion_inertia


ROOT = Path(__file__).resolve().parents[3]
FIELD = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp/full_analytic_dipole_field.npz"
FIELD_REPORT = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp/full_field_control.json"
REFERENCE_REPORT = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp/analytic_dipole_control.json"
SCAN = ROOT / "tests/fixtures/pdvci_h2o2_torsion_scan_g16.npz"
SCAN_REPORT = ROOT / "tests/fixtures/trinity_h2o2_torsion_scan_g16.json"


def _inverse_cosine_jet(phi0: float) -> np.ndarray:
    """Taylor coefficients of phi(z)-phi0 through degree four on one sheet."""
    cosine, sine = np.cos(phi0), np.sin(phi0)
    if abs(sine) < 0.2:
        raise ValueError("the quartic cosine chart is singular near a planar reference")
    return np.array((0.0, -1 / sine, -cosine / (2 * sine**3),
                     -(1 + 2 * cosine**2) / (6 * sine**5),
                     -cosine * (3 + 2 * cosine**2) / (8 * sine**7)))


def _raw_internal_force_tensors() -> tuple[np.ndarray, ...]:
    """Undo the archived normal-mode transformation, including its phase gauge."""
    with np.load(FIELD) as saved:
        tensors = tuple(np.asarray(saved[f"esalci_{name}_sonic"], dtype=float)
                        for name in ("harmonic", "cubic", "quartic"))
    report = json.loads(FIELD_REPORT.read_text())
    displacement = np.asarray(
        report["esalci_acquisition"]["sonic_displacements_per_dimensionless_mode"])
    frequencies = np.sqrt(np.diag(tensors[0])) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    inverse = np.linalg.inv(displacement @ np.diag(gamma))
    # The saved arrays are force constants in mass-weighted normal coordinates.
    f2 = np.einsum("ab,ai,bj->ij", tensors[0], inverse, inverse, optimize=True)
    f3 = np.einsum("abc,ai,bj,ck->ijk", tensors[1], inverse, inverse,
                   inverse, optimize=True)
    f4 = np.einsum("abcd,ai,bj,ck,dl->ijkl", tensors[2], inverse, inverse,
                   inverse, inverse, optimize=True)
    return f2, f3, f4


def _quartic_cosine_coefficients(phi0: float) -> dict[tuple[int, ...], float]:
    """Substitute the local inverse cosine series and retain total degree <=4."""
    inverse_jet = _inverse_cosine_jet(phi0)
    powers = [np.array([1.0])]
    for _ in range(4):
        powers.append(polymul(powers[-1], inverse_jet)[:5])
    coefficients = defaultdict(float)
    for order, tensor in zip((2, 3, 4), _raw_internal_force_tensors()):
        for indices in combinations_with_replacement(range(6), order):
            counts = Counter(indices)
            prefactor = float(tensor[indices])
            for count in counts.values():
                prefactor /= factorial(count)
            bath = tuple(counts.get(axis, 0) for axis in range(5))
            for z_power, factor in enumerate(powers[counts.get(5, 0)]):
                if sum(bath) + z_power <= 4 and factor:
                    coefficients[bath + (z_power,)] += prefactor * factor
    return {key: value for key, value in coefficients.items() if abs(value) > 1e-15}


@dataclass(frozen=True)
class FixedInternalQuartic:
    phi0: float
    coefficients_hartree: dict[tuple[int, ...], float]
    high_torsion_cm: np.ndarray
    scan_max_residual_cm: float
    scan_rms_residual_cm: float
    reference_energy_hartree: float

    def potential_cm(self, bath: np.ndarray, phi: np.ndarray | float) -> np.ndarray:
        """Evaluate the six-coordinate potential; phi labels both cosine sheets."""
        coordinates = np.asarray(bath, dtype=float)
        if coordinates.shape != (5,):
            raise ValueError("bath must contain the five fixed ESALC-I coordinates")
        z = np.cos(phi) - np.cos(self.phi0)
        result = np.zeros_like(z, dtype=float)
        for powers, coefficient in self.coefficients_hartree.items():
            monomial = coefficient * z**powers[5]
            for coordinate, power in zip(coordinates, powers[:5]):
                monomial *= coordinate**power
            result = result + CM_PER_HARTREE * monomial
        for offset, coefficient in enumerate(self.high_torsion_cm, start=5):
            result = result + coefficient * z**offset
        return result

    def pure_torsion_coefficients_cm(self) -> np.ndarray:
        highest = 4 + len(self.high_torsion_cm)
        result = np.zeros(highest + 1)
        for powers, coefficient in self.coefficients_hartree.items():
            if not any(powers[:5]):
                result[powers[5]] += coefficient * CM_PER_HARTREE
        result[5:] = self.high_torsion_cm
        return result


def build_model(*, correction_terms: int = 6) -> FixedInternalQuartic:
    if not 1 <= correction_terms <= 8:
        raise ValueError("use one to eight high-order torsional coefficients")
    scan_report = json.loads(SCAN_REPORT.read_text())
    phi0 = float(scan_report["reference_dihedral_rad"])
    coefficients = _quartic_cosine_coefficients(phi0)
    with np.load(SCAN) as saved:
        angles = np.asarray(saved["angles_rad"])
        energies = np.asarray(saved["energy_hartree"])
    if not np.allclose(angles, np.arange(24) * 2 * np.pi / 24, atol=1e-12):
        raise ValueError("the saved scan must cover the complete periodic cycle")
    if np.max(abs(energies - energies[(-np.arange(24)) % 24])) > 1e-7:
        raise ValueError("the two torsional sheets are not equivalent")
    reference = json.loads(REFERENCE_REPORT.read_text())["reference"]
    energy0 = float(reference["g16_energy_hartree"])
    z = np.cos(angles) - np.cos(phi0)
    quartic = sum(value * CM_PER_HARTREE * z**powers[5]
                  for powers, value in coefficients.items() if not any(powers[:5]))
    target = (energies - energy0) * CM_PER_HARTREE
    # These terms have zero value and zero derivatives through order four at z=0.
    # Scale the columns to avoid an ill-conditioned raw high-power Vandermonde fit.
    scale = max(abs(z))
    design = np.column_stack([(z / scale)**(5 + order)
                              for order in range(correction_terms)])
    scaled = np.linalg.lstsq(design, target - quartic, rcond=1e-10)[0]
    high = scaled / scale**np.arange(5, 5 + correction_terms)
    residual = quartic + design @ scaled - target
    return FixedInternalQuartic(
        phi0, coefficients, high, float(np.max(abs(residual))),
        float(np.sqrt(np.mean(residual**2))), energy0)


def scanned_torsion_profile_cm(model: FixedInternalQuartic, angles: np.ndarray) -> np.ndarray:
    """Periodic DVR profile through every saved electronic scan energy.

    The cosine Fourier interpolant is used only between saved angles.  Its
    values at the original 24-point grid are returned directly, avoiding an
    avoidable interpolation roundoff in the DVR diagonal.
    """
    with np.load(SCAN) as saved:
        scan_angles = np.asarray(saved["angles_rad"])
        energies = np.asarray(saved["energy_hartree"])
    target = (energies - model.reference_energy_hartree) * CM_PER_HARTREE
    angles = np.asarray(angles, dtype=float)
    if angles.shape == scan_angles.shape and np.allclose(angles, scan_angles, atol=1e-13):
        return target
    coefficients = np.fft.rfft(target) / len(target)
    profile = np.full_like(angles, coefficients[0].real)
    for harmonic in range(1, len(coefficients) - 1):
        profile += 2 * np.real(coefficients[harmonic]
                               * np.exp(1j * harmonic * angles))
    profile += np.real(coefficients[-1] * np.exp(1j * (len(target) // 2) * angles))
    return profile


def run(*, correction_terms: int = 6, grid_count: int = 256) -> dict:
    """Check the local jet, two wells, and 1D tunnelling on the fixed field."""
    model = build_model(correction_terms=correction_terms)
    scan_report = json.loads(SCAN_REPORT.read_text())
    xyz = np.asarray(scan_report["reference_geometry_angstrom"])
    phi = 2 * np.pi * np.arange(grid_count) / grid_count
    potential = model.potential_cm(np.zeros(5), phi)
    # The path helper returns amu*angstrom^2; the DVR takes amu*bohr^2.
    inertia = np.array([_torsion_inertia(xyz, model.phi0, angle)
                        for angle in phi]) / 0.529177210903**2
    result = solve_periodic_torsion_dvr(
        potential, inertia, level_count=8)
    gaps = result.energies_cm - result.energies_cm[0]
    report = {
        "schema": "matrix.pdvci.h2o2_fixed_internal_quartic.v1",
        "electronic_method": "G16.C02 B3LYP/6-31G(d)",
        "potential": "one ESALC-I quartic at the reference plus pure cos(phi) powers >=5",
        "kinetic_control": "periodic two-sheet torsional DVR with geometric path inertia",
        "phi0_rad": model.phi0,
        "correction_terms": correction_terms,
        "quartic_monomials": len(model.coefficients_hartree),
        "torsion_coefficients_cm": model.pure_torsion_coefficients_cm().tolist(),
        "scan_max_residual_cm": model.scan_max_residual_cm,
        "scan_rms_residual_cm": model.scan_rms_residual_cm,
        "gaps_cm": gaps.tolist(),
        "tunnel_splitting_cm": float(gaps[1]),
        "two_sheet_potential_residual_cm": float(np.max(abs(
            potential - potential[(-np.arange(grid_count)) % grid_count]))),
        "reference_energy_hartree": model.reference_energy_hartree,
    }
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
