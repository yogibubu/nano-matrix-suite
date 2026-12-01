"""Convergence of one Cartesian normal-mode Hessian stencil, on Oracle."""

from __future__ import annotations

import argparse
import json

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints

from .compare import ATOMS, MASSES, ROOT


def scan(name: str, mode: int, steps: tuple[float, ...]) -> dict:
    folder = ROOT / name
    data = read_gaussian_fchk(folder / "reference/reference.fchk")
    xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(-1, 3)
    atomic_numbers = np.asarray(data.atomic_numbers, dtype=int)
    masses = np.array([MASSES[int(z)] for z in atomic_numbers])
    atoms = tuple(ATOMS[int(z)] for z in atomic_numbers)
    frequencies, vectors = _eckart_projected_cartesian_modes(
        lower_to_symmetric(data.cartesian_hessian_lower), xyz, masses, 3,
    )
    n = len(frequencies)
    k = mode - 1
    if k < 0 or k >= n:
        raise ValueError("normal-mode index is out of range")
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    backend = ElectronicPoints(folder, xyz, atoms)
    reference_point = backend.point(xyz * BOHR_TO_ANGSTROM)
    zero = reference_point["hessian"]

    def projected(hessian: np.ndarray) -> np.ndarray:
        return (CM_PER_HARTREE
                * (vectors.T @ hessian @ vectors)
                / gamma[:, None] / gamma[None, :])

    h0 = projected(zero)
    reference_h0 = projected(lower_to_symmetric(data.cartesian_hessian_lower))
    rows = []
    for step in steps:
        if not np.isfinite(step) or step <= 0:
            raise ValueError("steps must be positive and finite")
        delta = (step / gamma[k] * vectors[:, k]).reshape(-1, 3)
        plus = backend.point((xyz + delta) * BOHR_TO_ANGSTROM)
        minus = backend.point((xyz - delta) * BOHR_TO_ANGSTROM)
        hp, hm = projected(plus["hessian"]), projected(minus["hessian"])
        quartic = (hp - 2 * h0 + hm) / step**2
        cubic = (hp - hm) / (2 * step)
        gp = CM_PER_HARTREE * np.dot(vectors[:, k], np.asarray(plus["gradient"]).ravel()) / gamma[k]
        gm = CM_PER_HARTREE * np.dot(vectors[:, k], np.asarray(minus["gradient"]).ravel()) / gamma[k]
        gradient_slope = (gp - gm) / (2 * step)
        energy_curvature = CM_PER_HARTREE * (
            plus["energy"] + minus["energy"] - 2 * reference_point["energy"]
        ) / step**2
        rows.append({
            "step_dimensionless": float(step),
            "step_mass_weighted_angstrom": float(step * BOHR_TO_ANGSTROM / gamma[k]),
            "f3_kkk_cm": float(cubic[k, k]),
            "f4_kkkk_cm": float(quartic[k, k]),
            "f3_ijk_cm": cubic.tolist(),
            "f4_ijkk_cm": quartic.tolist(),
            "f4_iikk_cm": quartic.diagonal().tolist(),
            "gradient_even_slope_cm": float(gradient_slope),
            "energy_even_curvature_cm": float(energy_curvature),
            "energy_gradient_f4_kkkk_cm": float(
                12 * (gradient_slope - energy_curvature) / step**2
            ),
        })
    for i, row in enumerate(rows):
        row["gradient_pair_f4_kkkk_cm"] = {
            str(rows[j]["step_dimensionless"]): float(
                6 * (row["gradient_even_slope_cm"] - rows[j]["gradient_even_slope_cm"])
                / (row["step_dimensionless"] ** 2 - rows[j]["step_dimensionless"] ** 2)
            ) for j in range(i + 1, len(rows))
        }
    return {
        "molecule": name, "mode": mode,
        "harmonic_cm": float(frequencies[k]),
        "reference_minus_standalone_hessian_kk_cm": float(reference_h0[k, k] - h0[k, k]),
        "new_electronic_points": backend.new,
        "reused_electronic_points": backend.reused,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("acetic_acid", "uracil"))
    parser.add_argument("mode", type=int, help="one-based, ascending-frequency mode")
    parser.add_argument("steps", nargs="+", type=float)
    args = parser.parse_args()
    print(json.dumps(scan(args.name, args.mode, tuple(args.steps)), indent=2))
