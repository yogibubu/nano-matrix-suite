"""Replace one harmonic out-of-plane ZPE by a numerical 1D ground level.

The softest out-of-plane Hessian eigenvector is followed independently at each
point of the relaxed transfer path. This is a diagnostic Born--Huang reduction:
derivative couplings of the changing eigenvector are not included.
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
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM, solve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-out-of-plane", action="store_true",
                        help="Replace all six uncoupled out-of-plane harmonic levels")
    args = parser.parse_args()
    path = json.loads((args.reference / "relaxed_qim_1d.json").read_text())["records"]
    vags = json.loads((args.reference / "relaxed_qim_1d_vags.json").read_text())
    qgrid = np.array([row["q"] for row in path])
    zpe = np.array(vags["zpe_cm"])
    if not np.array_equal(qgrid[:len(zpe)], np.array(vags["q"])):
        raise ValueError("relaxed path and harmonic ZPE use different grids")
    saddle = geometry(args.reference / "transfer_ts.xyz")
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
    _, ts_modes = np.linalg.eigh(
        vibration.T @ (evaluate(saddle, True)[1] / SQRT_MASS[:, None]
                       / SQRT_MASS[None, :]) @ vibration)
    modes = vibration @ ts_modes
    perpendicular = [i for i in range(1, 21)
                     if np.linalg.norm(modes.reshape(9, 3, 21)[:, 2, i]) > 1 - 1e-7]
    basis = modes[:, perpendicular]
    rows = []
    for j, q in enumerate(qgrid[:len(zpe)]):
        coords = np.array(path[j]["xyz_angstrom"])
        electronic, hessian = evaluate(coords, True)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(basis.T @ weighted @ basis)
        if eigenvalues[0] <= 0:
            raise ValueError(f"soft out-of-plane mode unstable on path at q={q}")
        mode_rows = []
        for mode in range(6 if args.all_out_of_plane else 1):
            direction = basis @ eigenvectors[:, mode]
            harmonic = .5 * FREQUENCY_FACTOR * np.sqrt(eigenvalues[mode])
            # Paired points enforce the exact reflection symmetry of the PES.
            positive = np.arange(0, 1.6001, .05)
            pair = []
            for value in positive:
                delta = (direction * value / SQRT_MASS).reshape(9, 3)
                plus = evaluate(coords + delta)[0]
                minus = evaluate(coords - delta)[0]
                pair.append(.5 * (plus + minus))
            pair = np.array(pair)
            t = np.r_[-positive[:0:-1], positive]
            potential = np.r_[pair[:0:-1], pair]
            interior = np.linspace(-1.6, 1.6, 1202)[1:-1]
            step = interior[1] - interior[0]
            sampled = (CubicSpline(t, potential)(interior) - electronic) * HARTREE_TO_CM
            coefficient = KINETIC_CM / step**2
            ground = float(eigh_tridiagonal(
                2 * coefficient + sampled,
                np.full(len(interior) - 1, -coefficient),
                select="i", select_range=(0, 0),
                check_finite=False)[0][0])
            mode_rows.append({"frequency_cm": float(2 * harmonic),
                              "harmonic_zpe_cm": float(harmonic),
                              "numerical_ground_cm": ground,
                              "correction_cm": ground - harmonic,
                              "boundary_potential_cm": float((pair[-1] - electronic)
                                                              * HARTREE_TO_CM)})
        total_correction = sum(row["correction_cm"] for row in mode_rows)
        rows.append({"q": float(q), "modes": mode_rows,
                     "correction_cm": total_correction})
        print(f"q={q:.2f} soft_delta={mode_rows[0]['correction_cm']:.3f} "
              f"total_delta={total_correction:.3f}", flush=True)
    correction = np.array([r["correction_cm"] for r in rows])
    effective = ((np.array([r["energy_hartree"] for r in path[:len(zpe)]])
                  - min(r["energy_hartree"] for r in path)) * HARTREE_TO_CM
                 + zpe + correction)
    results = [solve(qgrid[:len(zpe)], effective, 1.0, points)
               for points in (600, 1200)]
    output = {"method": ("1D transfer with uncoupled numerical out-of-plane modes; other modes harmonic"
                          if args.all_out_of_plane else
                          "1D transfer with one numerical soft out-of-plane mode; other 19 modes harmonic"),
              "soft_ts_mode_subspace": [i + 1 for i in perpendicular],
              "rows": rows, "dvr": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("splitting", results[-1]["splitting_cm"])


if __name__ == "__main__":
    main()
