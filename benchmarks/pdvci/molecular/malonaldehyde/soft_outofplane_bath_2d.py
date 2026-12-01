"""Numerical soft out-of-plane level above each relaxed two-mode PES point.

The remaining inactive modes retain their planar-geometry harmonic ZPE. This
is a diagnostic adiabatic contraction, not a full three-coordinate kinetic
Hamiltonian: derivative couplings and bath relaxation at nonzero soft-mode
displacement are omitted.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal, null_space

from decompose_high_level_bath_zpe import (BOHR_ANGSTROM, FREQUENCY_FACTOR,
                                            ORDER, PES_ORDER, SQRT_MASS, geometry)
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soft-width", type=float, default=1.6)
    parser.add_argument("--soft-step", type=float, default=.1)
    args = parser.parse_args()
    source = json.loads(args.surface.read_text())
    saddle = geometry(args.surface.parent / "transfer_ts.xyz")
    minimum = geometry(args.surface.parent / "minimum.xyz")
    fn = ctypes.CDLL(str(args.library)).pes_eval_c
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]

    def evaluate(coords: np.ndarray, hessian: bool = False) -> tuple[float, np.ndarray | None]:
        pes_coords = np.asfortranarray(coords[np.argsort(ORDER)].T / BOHR_ANGSTROM)
        energy = ctypes.c_double()
        gradient = np.zeros(27)
        packed = np.zeros(378)
        fn(pes_coords, 0, ctypes.byref(energy), gradient, packed)
        if not hessian:
            return energy.value, None
        fn(pes_coords, 2, ctypes.byref(energy), gradient, packed)
        matrix = np.zeros((27, 27))
        index = 0
        for i in range(27):
            for j in range(i + 1):
                matrix[i, j] = matrix[j, i] = packed[index]
                index += 1
        return energy.value, matrix[np.ix_(PES_ORDER, PES_ORDER)]

    generators = []
    for axis in np.eye(3):
        generators.extend((np.tile(axis, (9, 1)).ravel() * SQRT_MASS,
                           np.cross(np.tile(axis, (9, 1)), saddle).ravel() * SQRT_MASS))
    vibration = null_space(np.stack(generators, axis=1).T)
    weighted = evaluate(saddle, True)[1] / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    _, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    modes = vibration @ rotation
    if modes[:, 0] @ ((minimum - saddle).ravel() * SQRT_MASS) < 0:
        modes[:, 0] *= -1
    perpendicular = [i for i in range(1, 21)
                     if np.linalg.norm(modes.reshape(9, 3, 21)[:, 2, i]) > 1 - 1e-7]
    active = int(source["active_ts_mode"]) - 1
    planar = [i for i in range(1, 21) if i not in perpendicular and i != active]
    out_basis = modes[:, perpendicular]
    planar_basis = modes[:, planar]
    positive = np.arange(0, args.soft_width + args.soft_step / 2, args.soft_step)
    soft_grid = np.r_[-positive[:0:-1], positive]
    interior = np.linspace(-args.soft_width, args.soft_width, 802)[1:-1]
    step = interior[1] - interior[0]
    coefficient = KINETIC_CM / step**2
    rows = []
    for index, record in enumerate(source["records"]):
        z = np.asarray(record["bath_coordinates"])
        coords = saddle + ((modes[:, 0] * record["q"]
                            + modes[:, 1:] @ z) / SQRT_MASS).reshape(9, 3)
        electronic, hessian = evaluate(coords, True)
        if abs(electronic - record["energy_hartree"]) > 1e-8:
            raise ValueError("reconstructed geometry does not match acquired energy")
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        planar_eigenvalues = np.linalg.eigvalsh(planar_basis.T @ weighted @ planar_basis)
        out_eigenvalues, out_vectors = np.linalg.eigh(out_basis.T @ weighted @ out_basis)
        if planar_eigenvalues[0] <= 0 or out_eigenvalues[1] <= 0:
            raise ValueError(f"more than one unstable inactive mode at point {index}")
        direction = out_basis @ out_vectors[:, 0]
        pair = []
        for value in positive:
            displacement = (direction * value / SQRT_MASS).reshape(9, 3)
            plus = evaluate(coords + displacement)[0]
            minus = evaluate(coords - displacement)[0]
            pair.append(.5 * (plus + minus))
        pair = np.asarray(pair)
        potential = np.r_[pair[:0:-1], pair]
        sampled = (CubicSpline(soft_grid, potential)(interior)
                   - electronic) * HARTREE_TO_CM
        soft_ground = float(eigh_tridiagonal(
            2 * coefficient + sampled,
            np.full(len(interior) - 1, -coefficient),
            select="i", select_range=(0, 0),
            check_finite=False)[0][0])
        other_zpe = float(.5 * FREQUENCY_FACTOR * (
            np.sqrt(planar_eigenvalues).sum() + np.sqrt(out_eigenvalues[1:]).sum()))
        rows.append({
            "q": record["q"], "u": record["u"],
            "soft_curvature_frequency_cm": float(
                np.sign(out_eigenvalues[0]) * FREQUENCY_FACTOR
                * np.sqrt(abs(out_eigenvalues[0]))),
            "soft_ground_cm": soft_ground,
            "other_harmonic_zpe_cm": other_zpe,
            "effective_bath_zpe_cm": soft_ground + other_zpe,
            "soft_edge_potential_cm": float((pair[-1] - electronic) * HARTREE_TO_CM),
        })
        if (index + 1) % len(source["u"]) == 0:
            print(f"q={record['q']:.2f} completed", flush=True)
    output = {"source": str(args.surface), "q": source["q"], "u": source["u"],
              "active_ts_mode": source["active_ts_mode"],
              "soft_ts_mode_subspace": [i + 1 for i in perpendicular],
              "soft_width": args.soft_width, "soft_step": args.soft_step,
              "method": "numerical soft out-of-plane ground energy plus harmonic ZPE of other inactive modes",
              "records": rows}
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
