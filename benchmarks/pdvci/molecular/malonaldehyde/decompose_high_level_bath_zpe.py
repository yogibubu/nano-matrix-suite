"""Separate planar and out-of-plane bath curvatures on an acquired PES grid."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

BOHR_ANGSTROM = 0.529177210903
FREQUENCY_FACTOR = 5140.487143715055
ORDER = [3, 7, 0, 5, 1, 8, 6, 4, 2]
PES_ORDER = np.array([3 * atom + axis for atom in ORDER for axis in range(3)])
MASSES = np.array([12, 1.007825, 12, 1.007825, 12, 1.007825,
                   1.007825, 15.9949, 15.9949])
SQRT_MASS = np.sqrt(np.repeat(MASSES, 3))


def geometry(path: Path) -> np.ndarray:
    return np.array([[float(value) for value in line.split()[1:]]
                     for line in path.read_text().splitlines()[2:]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.surface.read_text())
    reference = args.surface.parent
    minimum, saddle = geometry(reference / "minimum.xyz"), geometry(reference / "transfer_ts.xyz")
    fn = ctypes.CDLL(str(args.library)).pes_eval_c
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]

    def hessian(coords: np.ndarray) -> np.ndarray:
        pes_coords = np.asfortranarray(coords[np.argsort(ORDER)].T / BOHR_ANGSTROM)
        energy = ctypes.c_double()
        gradient = np.zeros(27)
        packed = np.zeros(378)
        fn(pes_coords, 0, ctypes.byref(energy), gradient, packed)
        fn(pes_coords, 2, ctypes.byref(energy), gradient, packed)
        matrix = np.zeros((27, 27))
        index = 0
        for i in range(27):
            for j in range(i + 1):
                matrix[i, j] = matrix[j, i] = packed[index]
                index += 1
        return matrix[np.ix_(PES_ORDER, PES_ORDER)]

    generators = []
    for axis in np.eye(3):
        generators.extend((np.tile(axis, (9, 1)).ravel() * SQRT_MASS,
                           np.cross(np.tile(axis, (9, 1)), saddle).ravel() * SQRT_MASS))
    vibration = null_space(np.stack(generators, axis=1).T)
    weighted = hessian(saddle) / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    _, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    modes = vibration @ rotation
    if modes[:, 0] @ ((minimum - saddle).ravel() * SQRT_MASS) < 0:
        modes[:, 0] *= -1
    planar = [i for i in range(1, 21)
              if np.linalg.norm(modes.reshape(9, 3, 21)[:, 2, i]) < 1e-7]
    perpendicular = [i for i in range(1, 21) if i not in planar]
    active = source["active_ts_mode"] - 1
    if active not in planar:
        raise ValueError("active mode is not planar")
    planar.remove(active)
    decomposed = []
    for row in source["records"]:
        q = row["q"]
        z = np.array(row["bath_coordinates"])
        coords = saddle + ((modes[:, 0] * q + modes[:, 1:] @ z) / SQRT_MASS).reshape(9, 3)
        weighted = hessian(coords) / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        entry = {"q": q, "u": row["u"]}
        for name, indices in (("planar", planar), ("out_of_plane", perpendicular)):
            eigenvalues = np.linalg.eigvalsh(modes[:, indices].T @ weighted @ modes[:, indices])
            entry[f"{name}_negative_modes"] = int(np.count_nonzero(eigenvalues < -1e-6))
            entry[f"{name}_zpe_cm"] = (None if entry[f"{name}_negative_modes"] else
                                      float(.5 * FREQUENCY_FACTOR
                                            * np.sqrt(np.maximum(eigenvalues, 0)).sum()))
            entry[f"{name}_lowest_frequency_cm"] = float(
                np.sign(eigenvalues[0]) * FREQUENCY_FACTOR * np.sqrt(abs(eigenvalues[0])))
        decomposed.append(entry)
    output = {
        "source": str(args.surface), "planar_ts_modes": [i + 1 for i in planar],
        "out_of_plane_ts_modes": [i + 1 for i in perpendicular],
        "active_ts_mode": active + 1, "q": source["q"], "u": source["u"],
        "records": decomposed,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("planar unstable points", sum(r["planar_negative_modes"] for r in decomposed))
    print("out-of-plane unstable points", sum(r["out_of_plane_negative_modes"] for r in decomposed))


if __name__ == "__main__":
    main()
