"""Project the TS transfer mode onto the minimum's normal-mode basis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk

from ts_normal_modes import ANGSTROM_PER_BOHR, TSNormalModes


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FREQUENCY_FACTOR = 5140.487143715055
BONDS = {"OH_donor": (6, 7), "OH_acceptor": (6, 8), "OO": (7, 8),
         "CO_donor": (0, 7), "CO_acceptor": (4, 8),
         "CC_left": (0, 2), "CC_right": (2, 4)}


def normal_modes_of_minimum(ts: TSNormalModes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = read_gaussian_fchk(RESULTS / "minimum.fchk")
    if not np.allclose(data.masses_amu, ts.masses_amu):
        raise ValueError("minimum and TS isotope masses differ")
    xyz, rotation = ts.aligned(data.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR)
    masses = np.repeat(data.masses_amu, 3)
    sqrt_mass = np.sqrt(masses)
    hessian = lower_to_symmetric(data.cartesian_hessian_lower).reshape(len(data.masses_amu), 3,
                                                               len(data.masses_amu), 3)
    hessian = np.einsum("ai,bj,paqb->piqj", rotation, rotation, hessian).reshape(len(masses), len(masses))
    tangent = []
    for axis in np.eye(3):
        tangent.append(np.tile(axis, (len(data.masses_amu), 1)).reshape(-1) * sqrt_mass)
        tangent.append(np.cross(np.tile(axis, (len(data.masses_amu), 1)), xyz).reshape(-1) * sqrt_mass)
    internal = null_space(np.stack(tangent, axis=1).T)
    eigenvalues, vectors = np.linalg.eigh(internal.T @ (hessian / sqrt_mass[:, None]
                                                       / sqrt_mass[None, :]) @ internal)
    if np.any(eigenvalues <= 0):
        raise ValueError("minimum has a nonpositive vibrational eigenvalue")
    return FREQUENCY_FACTOR * np.sqrt(eigenvalues), internal @ vectors, xyz


def bond_derivatives(xyz: np.ndarray, displacement: np.ndarray) -> dict[str, float]:
    derivatives = {}
    for name, (a, b) in BONDS.items():
        direction = (xyz[a] - xyz[b]) / np.linalg.norm(xyz[a] - xyz[b])
        derivatives[name] = float(direction @ (displacement[a] - displacement[b]))
    return derivatives


def main() -> None:
    ts = TSNormalModes.from_fchk(RESULTS / "transfer_ts.fchk")
    frequencies, minimum_modes, xyz = normal_modes_of_minimum(ts)
    overlaps = minimum_modes.T @ ts.vectors[:, 0]
    weights = overlaps**2
    mass = np.sqrt(ts.masses_amu)[:, None]
    entries = []
    for index, (frequency, overlap, weight) in enumerate(zip(frequencies, overlaps, weights,
                                                              strict=True)):
        displacement = (minimum_modes[:, index].reshape(-1, 3) / mass)
        entries.append({"minimum_mode": index + 1,
                        "frequency_cm": float(frequency),
                        "signed_overlap": float(overlap),
                        "weight": float(weight),
                        "bond_derivatives_angstrom_per_sqrt_amu_angstrom": bond_derivatives(xyz, displacement)})
    entries.sort(key=lambda entry: entry["weight"], reverse=True)
    output = {"definition": "mass-weighted overlap of TS imaginary mode with Eckart-aligned minimum modes",
              "ts_imaginary_frequency_cm": float(-FREQUENCY_FACTOR
                                                  * np.sqrt(-ts.force_eigenvalues[0])),
              "weight_sum": float(weights.sum()),
              "modes_by_weight": entries}
    (RESULTS / "ts_min_mode_coupling.json").write_text(json.dumps(output, indent=2) + "\n")
    print("TS imaginary frequency", output["ts_imaginary_frequency_cm"])
    print("sum of projected weights", output["weight_sum"])
    for item in entries[:10]:
        print(item["minimum_mode"], round(item["frequency_cm"], 1),
              round(item["weight"] * 100, 2), "%", item["bond_derivatives_angstrom_per_sqrt_amu_angstrom"])


if __name__ == "__main__":
    main()
