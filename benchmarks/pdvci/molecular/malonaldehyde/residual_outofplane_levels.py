"""Numerical 1D corrections for the three residual out-of-plane TS modes.

Modes 2, 3, and 12 are already represented in the coupled 3D local DVR.
This script corrects only the complementary out-of-plane subspace (TS modes
6, 8, and 10), preserving the planar harmonic bath and avoiding double count.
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
    parser.add_argument("--contracted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contracted = json.loads(args.contracted.read_text())
    if contracted["active_ts_modes"] != [2, 3, 12]:
        raise ValueError("expected contracted TS modes 2, 3, 12")
    path = json.loads((args.reference / "relaxed_qim_1d.json").read_text())["records"]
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
    weighted = evaluate(saddle, True)[1] / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    _, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    modes = vibration @ rotation
    residual = modes[:, (5, 7, 9)]  # TS modes 6, 8, 10
    positive = np.arange(0, 1.6001, .05)
    coord = np.r_[-positive[:0:-1], positive]
    interior = np.linspace(-1.6, 1.6, 1202)[1:-1]
    step = interior[1] - interior[0]
    kinetic = KINETIC_CM / step**2
    rows = []
    for i, contracted_row in enumerate(contracted["rows"]):
        q = contracted_row["q"]
        if abs(q - path[i]["q"]) > 1e-12:
            raise ValueError("contracted and relaxed paths have different grids")
        coords = np.array(path[i]["xyz_angstrom"])
        electronic, hessian = evaluate(coords, True)
        if abs(electronic - contracted_row["electronic_hartree"]) > 1e-8:
            raise ValueError("different electronic PES energies")
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(residual.T @ weighted @ residual)
        if eigenvalues[0] <= 0:
            raise ValueError(f"residual out-of-plane subspace unstable at q={q}")
        levels = []
        for mode in range(3):
            direction = residual @ eigenvectors[:, mode]
            pair = []
            for value in positive:
                displacement = (direction * value / SQRT_MASS).reshape(9, 3)
                pair.append(.5 * (evaluate(coords + displacement)[0]
                                  + evaluate(coords - displacement)[0]))
            pair = np.asarray(pair)
            potential = np.r_[pair[:0:-1], pair]
            sampled = ((CubicSpline(coord, potential)(interior) - electronic)
                       * HARTREE_TO_CM)
            ground = float(eigh_tridiagonal(
                2 * kinetic + sampled,
                np.full(len(interior) - 1, -kinetic),
                select="i", select_range=(0, 0),
                check_finite=False)[0][0])
            harmonic = float(.5 * FREQUENCY_FACTOR * np.sqrt(eigenvalues[mode]))
            levels.append({"frequency_cm": 2 * harmonic,
                           "harmonic_zpe_cm": harmonic,
                           "numerical_ground_cm": ground,
                           "correction_cm": ground - harmonic})
        rows.append({"q": q, "modes": levels,
                     "correction_cm": sum(m["correction_cm"] for m in levels)})
        print(f"q={q:.2f} correction={rows[-1]['correction_cm']:.3f}", flush=True)
    q = np.array([row["q"] for row in rows])
    offset = min(row["electronic_hartree"] for row in contracted["rows"])
    base = np.array([
        (row["electronic_hartree"] - offset) * HARTREE_TO_CM
        + row["three_mode_ground_cm"] + row["residual_harmonic_zpe_cm"]
        for row in contracted["rows"]])
    correction = np.array([row["correction_cm"] for row in rows])
    metric = KINETIC_CM * np.asarray(contracted["diagonal_quantum_metric"])
    adiabatic = solve(q, base + correction, 1.0, 1200)
    transported = solve(q, base + correction + metric, 1.0, 1200)
    output = {"method": "three-mode out-of-plane DVR plus numerical 1D corrections of complementary TS modes 6, 8, 10",
              "source_contraction": str(args.contracted),
              "rows": rows, "adiabatic_transfer_dvr": adiabatic,
              "transported_transfer_dvr": transported}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("adiabatic", adiabatic["splitting_cm"],
          "transported", transported["splitting_cm"])


if __name__ == "__main__":
    main()
