"""Reconstruct the GDV normal-mode stencil from high-precision PES.out points.

The electronic energy, Cartesian gradient and Hessian of the central and each
displaced geometry are read directly from L716's numeric punch (IOp(7/32=5)).
Neither the Gaussian log nor printed normal-mode force constants are inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

from .compare import MASSES


_HEADER = re.compile(r"(?m)^[ \t]*\d+[ \t]+-?\d+\.\d+D[+-]\d+")


def read_punch(path: Path, atom_count: int) -> list[dict]:
    """Read E/G/H records, retaining every decimal exported by L716."""
    source = path.read_text()
    starts = [match.start() for match in _HEADER.finditer(source)]
    if not starts:
        raise ValueError("PES.out has no numeric point records")
    ncart = 3 * atom_count
    hessian_size = ncart * (ncart + 1) // 2
    records = []
    for first, last in zip(starts, starts[1:] + [len(source)]):
        words = source[first:last].replace("D", "E").split()
        if int(words[0]) != atom_count:
            raise ValueError("PES.out atom count changed")
        if len(words) < 2 + 2 * ncart + hessian_size:
            raise ValueError("PES.out contains an incomplete E/G/H point")
        values = np.asarray([float(word) for word in words[2:2 + 2 * ncart + hessian_size]])
        lower = values[2 * ncart:]
        hessian = np.zeros((ncart, ncart))
        indices = np.tril_indices(ncart)
        hessian[indices] = lower
        hessian[(indices[1], indices[0])] = lower
        records.append({
            "energy": float(words[1]),
            "coordinates": values[:ncart].reshape(-1, 3),
            "gradient": values[ncart:2 * ncart].reshape(-1, 3),
            "hessian": hessian,
        })
    return records


def _transport_center(center: dict, midpoint: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Properly rotate the central tensors into one pair's standard frame."""
    xyz = center["coordinates"]
    left = xyz - xyz.mean(axis=0)
    right = midpoint - midpoint.mean(axis=0)
    u, _, vt = np.linalg.svd(left.T @ right)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    residual = float(np.max(np.abs(left @ rotation - right)))
    h = center["hessian"].reshape(len(xyz), 3, len(xyz), 3)
    rotated_h = np.einsum("ki,akbl,lj->aibj", rotation, h, rotation).reshape(
        3 * len(xyz), 3 * len(xyz)
    )
    return center["gradient"] @ rotation, rotated_h, residual


def _pair_rotation(center: dict, midpoint: np.ndarray) -> np.ndarray:
    left = center["coordinates"] - center["coordinates"].mean(axis=0)
    right = midpoint - midpoint.mean(axis=0)
    u, _, vt = np.linalg.svd(left.T @ right)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def _rotate_hessian(hessian: np.ndarray, rotation: np.ndarray, *, atom_count: int) -> np.ndarray:
    blocks = hessian.reshape(atom_count, 3, atom_count, 3)
    return np.einsum("ki,akbl,lj->aibj", rotation, blocks, rotation).reshape(
        3 * atom_count, 3 * atom_count
    )


def _average_distinct_cubic_directions(raw: np.ndarray) -> np.ndarray:
    """Average one Hessian-difference estimate per distinct displaced mode."""
    nmode = raw.shape[0]
    cubic = np.zeros((nmode,) * 3)
    from itertools import permutations
    for i in range(nmode):
        for j in range(i + 1):
            for k in range(j + 1):
                indices = (i, j, k)
                estimates = []
                for displaced_mode in set(indices):
                    remaining = list(indices)
                    remaining.remove(displaced_mode)
                    estimates.append(raw[remaining[0], remaining[1], displaced_mode])
                value = float(np.mean(estimates))
                for ordered in set(permutations(indices)):
                    cubic[ordered] = value
    return cubic


def modal_force_constants(records: list[dict], masses: np.ndarray,
                          step_mass_weighted_angstrom: float = 0.01,
                          force_constant_cutoff_au: float = 0.0,
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct F3 and semidiagonal F4 solely from the punched Hessians."""
    nmode = 3 * len(masses) - 6
    if len(records) != 1 + 2 * nmode:
        raise ValueError("incomplete single-mode Hessian stencil")
    center = records[0]
    h0 = center["hessian"]
    mass_step = step_mass_weighted_angstrom / BOHR_TO_ANGSTROM
    vectors = np.zeros((3 * len(masses), nmode))
    frequencies = np.zeros(nmode)
    differences = []
    for mode in range(nmode):
        plus, minus = records[1 + 2 * mode:3 + 2 * mode]
        midpoint = (plus["coordinates"] + minus["coordinates"]) / 2
        rotation = _pair_rotation(center, midpoint)
        deviation = np.max(np.abs(
            (center["coordinates"] - center["coordinates"].mean(axis=0)) @ rotation
            - (midpoint - midpoint.mean(axis=0))
        ))
        if deviation > 1e-8:
            raise ValueError(f"mode {mode + 1}: incompatible Cartesian frames")
        vector = (((plus["coordinates"] - minus["coordinates"]) @ rotation.T)
                  / (2 * mass_step)).ravel()
        frequency = np.sqrt(vector @ h0 @ vector) * HESSIAN_EIGENVALUE_TO_CM
        gamma = np.sqrt(frequency * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
        vectors[:, mode] = vector / gamma
        frequencies[mode] = frequency
        hp = _rotate_hessian(plus["hessian"], rotation.T, atom_count=len(masses))
        hm = _rotate_hessian(minus["hessian"], rotation.T, atom_count=len(masses))
        differences.append((hp - hm, hp + hm - 2 * h0, gamma * mass_step))
    raw3 = np.zeros((nmode, nmode, nmode))
    raw4 = np.zeros((nmode, nmode, nmode))
    for mode, (first, second, step) in enumerate(differences):
        raw3[:, :, mode] = (CM_PER_HARTREE * vectors.T @ first @ vectors
                            / (2 * step))
        raw4[:, :, mode] = (CM_PER_HARTREE * vectors.T @ second @ vectors
                            / step**2)
    if force_constant_cutoff_au:
        gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
        cubic_scale = np.einsum("i,j,k->ijk", gamma, gamma, gamma) / CM_PER_HARTREE
        quartic_scale = np.einsum("i,j,k->ijk", gamma, gamma, gamma**2) / CM_PER_HARTREE
        raw3[np.abs(raw3 * cubic_scale) < force_constant_cutoff_au] = 0
        raw4[np.abs(raw4 * quartic_scale) < force_constant_cutoff_au] = 0
    cubic = _average_distinct_cubic_directions(raw3)
    from itertools import permutations
    quartic = np.zeros((nmode,) * 4)
    for i in range(nmode):
        for j in range(i, nmode):
            value = raw4[i, i, i] if i == j else (raw4[i, i, j] + raw4[j, j, i]) / 2
            for ordered in set(permutations((i, i, j, j))):
                quartic[ordered] = value
    return frequencies, cubic, quartic


def reconstruct(path: Path, reference_fchk: Path, *, step_mass_weighted_angstrom: float = 0.01) -> dict:
    reference = read_gaussian_fchk(reference_fchk)
    masses = np.asarray([MASSES[int(z)] for z in reference.atomic_numbers])
    nmode = 3 * len(masses) - 6
    records = read_punch(path, len(masses))
    if len(records) == 2 + 2 * nmode:
        repeated = records[-1]
        if not all(np.array_equal(np.asarray(repeated[key]), np.asarray(records[0][key]))
                   for key in ("energy", "coordinates", "gradient", "hessian")):
            raise ValueError("trailing PES.out point is not an exact central repeat")
        records.pop()
    if len(records) != 1 + 2 * nmode:
        raise ValueError(f"expected {1 + 2 * nmode} E/G/H points, found {len(records)}")
    center = records[0]
    mass_step_bohr = step_mass_weighted_angstrom / BOHR_TO_ANGSTROM
    rows = []
    for index in range(nmode):
        plus, minus = records[1 + 2 * index:3 + 2 * index]
        midpoint = (plus["coordinates"] + minus["coordinates"]) / 2
        gradient0, hessian0, residual = _transport_center(center, midpoint)
        if residual > 1e-8:
            raise ValueError(f"mode {index + 1}: central geometry cannot be aligned")
        w = ((plus["coordinates"] - minus["coordinates"]) /
             (2 * mass_step_bohr)).ravel()
        mass_norm = float(np.dot(np.repeat(masses, 3) * w, w))
        if abs(mass_norm - 1) > 1e-4:
            raise ValueError(f"mode {index + 1}: wrong mass-weighted displacement")
        curvature = float(w @ hessian0 @ w)
        if curvature <= 0:
            raise ValueError(f"mode {index + 1}: non-positive harmonic curvature")
        frequency = float(np.sqrt(curvature) * HESSIAN_EIGENVALUE_TO_CM)
        gamma = np.sqrt(frequency * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
        displacement = w / gamma
        dimensionless_step = gamma * mass_step_bohr
        hplus, hminus = plus["hessian"], minus["hessian"]
        eplus, eminus, e0 = plus["energy"], minus["energy"], center["energy"]
        gp = CM_PER_HARTREE * float(plus["gradient"].ravel() @ displacement)
        gm = CM_PER_HARTREE * float(minus["gradient"].ravel() @ displacement)
        g0 = CM_PER_HARTREE * float(gradient0.ravel() @ displacement)
        f2 = CM_PER_HARTREE * float(displacement @ hessian0 @ displacement)
        quartic = (CM_PER_HARTREE * float(displacement @
                    (hplus + hminus - 2 * hessian0) @ displacement)
                    / dimensionless_step**2)
        gradient_slope = (gp - gm) / (2 * dimensionless_step)
        energy_curvature = CM_PER_HARTREE * (eplus + eminus - 2 * e0) / dimensionless_step**2
        rows.append({
            "mode": index + 1,
            "harmonic_cm": frequency,
            "step_dimensionless": float(dimensionless_step),
            "mass_norm": mass_norm,
            "orientation_residual_bohr": residual,
            "energy_hartree": [e0, eplus, eminus],
            "projected_gradient_cm": [g0, gp, gm],
            "f2_hessian_cm": f2,
            "f2_energy_cm": float(energy_curvature),
            "f2_gradient_cm": float(gradient_slope),
            "f4_three_hessians_cm": float(quartic),
            "f4_energy_gradient_cm": float(
                12 * (gradient_slope - energy_curvature) / dimensionless_step**2
            ),
        })
    return {
        "source": str(path),
        "electronic_data": "L716 numeric PES.out E/G/H; no Gaussian log",
        "point_count": len(records),
        "step_mass_weighted_angstrom": step_mass_weighted_angstrom,
        "modes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("punch", type=Path)
    parser.add_argument("reference_fchk", type=Path)
    parser.add_argument("--step", type=float, default=0.01)
    arguments = parser.parse_args()
    print(json.dumps(reconstruct(arguments.punch, arguments.reference_fchk,
                                 step_mass_weighted_angstrom=arguments.step), indent=2))
