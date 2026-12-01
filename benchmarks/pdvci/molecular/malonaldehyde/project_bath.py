"""Project constrained malonaldehyde Hessians onto the 19 bath modes.

The constrained stationary-point Hessian is the Hessian of the Lagrangian.
The constraint B and B' rows come from SMITH's analytic distance primitives.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_gaussian.fchk import BOHR_TO_ANGSTROM, lower_to_symmetric, read_gaussian_fchk
from matrix_smith.models import GICPrimitive
from matrix_smith.numerics import _analytic_b_row
from matrix_smith.second_derivatives import analytic_primitive_hessian


HERE = Path(__file__).resolve().parent
CM_PER_SQRT_HARTREE_PER_BOHR2_AMU = 5140.487143715055
HARTREE_TO_KJ_MOL = 2625.49962
PRIMITIVES = (
    GICPrimitive("HO8", "HO8", "BOND", "R", (7, 8)),
    GICPrimitive("HO9", "HO9", "BOND", "R", (7, 9)),
)


def projected_bath(fchk_path: Path) -> dict:
    data = read_gaussian_fchk(fchk_path)
    xyz_bohr = data.cartesian_coordinates_bohr
    xyz_angstrom = xyz_bohr * BOHR_TO_ANGSTROM
    masses = np.repeat(data.masses_amu, 3)
    sqrt_mass = np.sqrt(masses)
    b_angstrom = np.array([_analytic_b_row(p, xyz_angstrom) for p in PRIMITIVES])
    # Both the distance and Cartesian coordinates change units together, so B
    # is dimensionless. B' gains one factor of bohr-to-angstrom.
    b_bohr = b_angstrom
    gradient = data.cartesian_gradient_hartree_per_bohr
    if gradient.size != xyz_bohr.size:
        raise ValueError(f"missing Cartesian gradient: {fchk_path}")
    multipliers = np.linalg.lstsq(b_bohr.T, gradient, rcond=None)[0]
    projected_gradient = gradient - multipliers @ b_bohr
    hessian = lower_to_symmetric(data.cartesian_hessian_lower)
    for multiplier, primitive in zip(multipliers, PRIMITIVES):
        b_prime_angstrom = analytic_primitive_hessian(primitive, xyz_angstrom)
        hessian -= multiplier * b_prime_angstrom * BOHR_TO_ANGSTROM
    hessian = (hessian + hessian.T) / 2.0

    weights = data.masses_amu
    centered = xyz_bohr - np.average(xyz_bohr, axis=0, weights=weights)
    tangent = []
    for axis in np.eye(3):
        tangent.append(np.tile(axis, (len(weights), 1)).reshape(-1) * sqrt_mass)
        tangent.append(np.cross(np.tile(axis, (len(weights), 1)), centered).reshape(-1) * sqrt_mass)
    tangent.extend(row / sqrt_mass for row in b_bohr)
    constrained = np.stack(tangent, axis=1)
    rank = np.linalg.matrix_rank(constrained)
    if rank != 8:
        raise ValueError(f"expected 8 independent excluded directions, found {rank}")
    bath_basis = null_space(constrained.T)
    if bath_basis.shape != (xyz_bohr.size, 19):
        raise ValueError(f"unexpected bath dimension: {bath_basis.shape}")
    mass_weighted_hessian = hessian / sqrt_mass[:, None] / sqrt_mass[None, :]
    eigenvalues = np.linalg.eigvalsh(bath_basis.T @ mass_weighted_hessian @ bath_basis)
    if eigenvalues.min() <= 0:
        raise ValueError(f"nonpositive projected bath eigenvalue at {fchk_path}: {eigenvalues.min()}")
    frequencies = CM_PER_SQRT_HARTREE_PER_BOHR2_AMU * np.sqrt(eigenvalues)
    distances = np.array([np.linalg.norm(xyz_angstrom[a] - xyz_angstrom[b])
                          for a, b in ((6, 7), (6, 8))])
    return {
        "energy_hartree": data.total_energy_hartree,
        "q_angstrom": float(abs(distances[1] - distances[0]) / 2),
        "s_angstrom": float(distances.sum() / 2),
        "bath_zpe_cm": float(frequencies.sum() / 2),
        "bath_frequencies_cm": frequencies.tolist(),
        "constraint_multipliers_hartree_per_bohr": multipliers.tolist(),
        "constraint_gradient_residual_hartree_per_bohr": float(np.linalg.norm(projected_gradient)),
    }


def main() -> None:
    results = {}
    for path in [
        HERE / "results/minimum.fchk",
        HERE / "results/transfer_ts.fchk",
        *sorted((HERE / "results/bath_hessians").glob("*.fchk")),
        *sorted((HERE / "results/bath_refinement").glob("*.fchk")),
        *sorted((HERE / "results/bath_2d").glob("*.fchk")),
    ]:
        results[path.stem] = projected_bath(path)
    minimum = results["minimum"]
    ts = results["transfer_ts"]
    electronic_barrier = (ts["energy_hartree"] - minimum["energy_hartree"]) * HARTREE_TO_KJ_MOL
    bath_zpe_change = (ts["bath_zpe_cm"] - minimum["bath_zpe_cm"]) * 0.01196265656
    output = {
        "method": "B3LYP-D3BJ/6-31+G*",
        "bath_mode_count": 19,
        "electronic_barrier_kj_mol": electronic_barrier,
        "bath_zpe_change_kj_mol": bath_zpe_change,
        "adiabatic_barrier_kj_mol": electronic_barrier + bath_zpe_change,
        "reference_electronic_barrier_kj_mol": 16.5,
        "reference_minus_raw_electronic_barrier_kj_mol": 16.5 - electronic_barrier,
        "points": results,
    }
    destination = HERE / "results/projected_bath.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "points"}, indent=2))
    for name, point in results.items():
        print(name, "bath ZPE cm-1", round(point["bath_zpe_cm"], 3),
              "residual Eh/bohr", f'{point["constraint_gradient_residual_hartree_per_bohr"]:.3g}')


if __name__ == "__main__":
    main()
