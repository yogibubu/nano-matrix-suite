"""Couple the two soft out-of-plane modes along the relaxed transfer path.

The resulting local 2D ground energy replaces the sum of their independent
1D levels in a transfer-coordinate adiabatic diagnostic. Variation of the
out-of-plane basis and its kinetic derivative coupling are still omitted.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (BOHR_ANGSTROM, ORDER, PES_ORDER,
                                            SQRT_MASS, geometry)
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM, solve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--halfwidth", type=float, default=1.6)
    parser.add_argument("--intervals", type=int, default=64)
    args = parser.parse_args()
    independent = json.loads(args.independent.read_text())
    path = json.loads((args.reference / "relaxed_qim_1d.json").read_text())["records"]
    vags = json.loads((args.reference / "relaxed_qim_1d_vags.json").read_text())
    npath = len(independent["rows"])
    qgrid = np.array([r["q"] for r in path[:npath]])
    if not np.array_equal(qgrid, np.array(vags["q"])):
        raise ValueError("independent levels and relaxed path have different grids")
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
    perpendicular = [i for i in range(1, 21)
                     if np.linalg.norm(modes.reshape(9, 3, 21)[:, 2, i]) > 1 - 1e-7]
    basis = modes[:, perpendicular]
    grid = np.linspace(-args.halfwidth, args.halfwidth, args.intervals + 1)[1:-1]
    step = grid[1] - grid[0]
    kinetic = KINETIC_CM / step**2
    one = diags((-kinetic * np.ones(len(grid) - 1),
                 2 * kinetic * np.ones(len(grid)),
                 -kinetic * np.ones(len(grid) - 1)), (-1, 0, 1), format="csr")
    two = kron(one, eye(len(grid), format="csr"), format="csr") + kron(
        eye(len(grid), format="csr"), one, format="csr")
    rows = []
    for j, q in enumerate(qgrid):
        coords = np.array(path[j]["xyz_angstrom"])
        electronic, hessian = evaluate(coords, True)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(basis.T @ weighted @ basis)
        if eigenvalues[0] <= 0:
            raise ValueError(f"out-of-plane valley unstable at q={q}")
        vectors = basis @ eigenvectors[:, :2]
        potential = np.empty((len(grid), len(grid)))
        for i, first in enumerate(grid):
            for k, second in enumerate(grid):
                displacement = ((first * vectors[:, 0] + second * vectors[:, 1])
                                / SQRT_MASS).reshape(9, 3)
                potential[i, k] = ((evaluate(coords + displacement)[0] - electronic)
                                   * HARTREE_TO_CM)
        hamiltonian = two + diags(potential.ravel(), format="csr")
        level = float(eigsh(hamiltonian, k=1, sigma=float(potential.min()) - 1000,
                            which="LM", tol=1e-9,
                            return_eigenvectors=False)[0])
        separate = sum(x["numerical_ground_cm"]
                       for x in independent["rows"][j]["modes"][:2])
        rows.append({"q": float(q), "coupled_ground_cm": level,
                     "independent_ground_sum_cm": separate,
                     "coupling_correction_cm": level - separate,
                     "minimum_potential_cm": float(potential.min()),
                     "edge_minimum_cm": float(min(potential[0].min(),
                                                  potential[-1].min(),
                                                  potential[:, 0].min(),
                                                  potential[:, -1].min()))})
        print(f"q={q:.2f} coupled={level:.3f} separate={separate:.3f} "
              f"delta={level-separate:.3f}", flush=True)
    correction = np.array([r["coupling_correction_cm"] for r in rows])
    effective = ((np.array([r["energy_hartree"] for r in path[:npath]])
                  - min(r["energy_hartree"] for r in path)) * HARTREE_TO_CM
                 + np.array(vags["zpe_cm"])
                 + np.array([r["correction_cm"] for r in independent["rows"]])
                 + correction)
    dvr = [solve(qgrid, effective, 1.0, points) for points in (600, 1200)]
    output = {"method": "2D coupled soft out-of-plane ground level plus four independent out-of-plane levels, on relaxed Qim path",
              "halfwidth": args.halfwidth, "intervals": args.intervals,
              "rows": rows, "transfer_dvr": dvr}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("splitting", dvr[-1]["splitting_cm"])


if __name__ == "__main__":
    main()
