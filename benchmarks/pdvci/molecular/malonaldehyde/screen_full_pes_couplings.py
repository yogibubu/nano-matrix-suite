"""Screen omitted cubic couplings on the published malonaldehyde PES.

The PES Hessian is differentiated along each saddle normal coordinate. This
requires only two analytic-Hessian evaluations per direction and retains the
same molecular frame, mode order, and electronic surface as the tunneling
benchmark. Rankings are diagnostics for choosing a larger *variational*
space; they are not tunneling-energy corrections.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from decompose_high_level_bath_zpe import (
    BOHR_ANGSTROM, FREQUENCY_FACTOR, ORDER, PES_ORDER, SQRT_MASS, geometry,
)
from explicit_transverse_2d import HARTREE_TO_CM, KINETIC_CM
from six_mode_pair_vci import MODE_INDICES


def pes_hessian(fn, coords: np.ndarray) -> np.ndarray:
    pes_coords = np.asfortranarray(coords[np.argsort(ORDER)].T / BOHR_ANGSTROM)
    energy = ctypes.c_double()
    gradient = np.zeros(27)
    packed = np.zeros(378)
    fn(pes_coords, 2, ctypes.byref(energy), gradient, packed)
    matrix = np.zeros((27, 27))
    index = 0
    for i in range(27):
        for j in range(i + 1):
            matrix[i, j] = matrix[j, i] = packed[index]
            index += 1
    return matrix[np.ix_(PES_ORDER, PES_ORDER)]


def ts_modes(fn, saddle: np.ndarray, minimum: np.ndarray) -> np.ndarray:
    generators = []
    for axis in np.eye(3):
        generators.extend((
            np.tile(axis, (9, 1)).ravel() * SQRT_MASS,
            np.cross(np.tile(axis, (9, 1)), saddle).ravel() * SQRT_MASS,
        ))
    vibration = null_space(np.stack(generators, axis=1).T)
    weighted = pes_hessian(fn, saddle) / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    _, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    modes = vibration @ rotation
    if modes[:, 0] @ ((minimum - saddle).ravel() * SQRT_MASS) < 0:
        modes[:, 0] *= -1
    return modes


def cubic_tensor(fn, center: np.ndarray, modes: np.ndarray, step: float) -> np.ndarray:
    """Return the symmetrized cubic tensor in cm-1/(sqrt(amu) Angstrom)^3."""
    number = modes.shape[1]
    raw = np.empty((number, number, number))
    for a in range(number):
        displacement = (step * modes[:, a] / SQRT_MASS).reshape(9, 3)
        plus = pes_hessian(fn, center + displacement)
        minus = pes_hessian(fn, center - displacement)
        derivative = (plus - minus) / (2 * step)
        weighted = derivative / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        raw[a] = modes.T @ weighted @ modes * HARTREE_TO_CM
    return (raw + raw.transpose(1, 0, 2) + raw.transpose(2, 1, 0)) / 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, default=0.02)
    args = parser.parse_args()
    if args.step <= 0:
        raise ValueError("finite-difference step must be positive")

    source = json.loads(args.surface.read_text())
    q = np.asarray(source["q"])
    u = np.asarray(source["u"])
    records = np.asarray(source["records"], dtype=object).reshape(len(q), len(u))
    if not np.any(np.isclose(u, 0)):
        raise ValueError("surface must contain the planar valley u=0")
    saddle = geometry(args.surface.parent / "transfer_ts.xyz")
    minimum = geometry(args.surface.parent / "minimum.xyz")
    fn = ctypes.CDLL(str(args.library)).pes_eval_c
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]
    modes = ts_modes(fn, saddle, minimum)
    outofplane = set(MODE_INDICES)
    explicit = {0, int(source["active_ts_mode"]) - 1}
    planar = set(range(21)) - outofplane - explicit
    selections = (0.0, 0.4, 0.8)
    rows = []
    for target in selections:
        qi = int(np.argmin(abs(q - target)))
        uj = int(np.argmin(abs(u)))
        record = records[qi, uj]
        bath = np.asarray(record["bath_coordinates"])
        center = saddle + ((modes[:, 0] * q[qi] + modes[:, 1:] @ bath)
                           / SQRT_MASS).reshape(9, 3)
        hessian = pes_hessian(fn, center)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        projected = modes.T @ weighted @ modes
        omega = FREQUENCY_FACTOR * np.sqrt(np.maximum(np.diag(projected), 0))
        width = np.sqrt(KINETIC_CM / np.maximum(omega, 1.0))
        f3 = cubic_tensor(fn, center, modes, args.step)
        candidates = []
        for a in range(1, 21):
            for b in range(a + 1, 21):
                for c in range(b + 1, 21):
                    triple = {a, b, c}
                    if not triple.intersection(planar) or not triple.intersection(outofplane):
                        continue
                    coupling = abs(f3[a, b, c]) * width[a] * width[b] * width[c]
                    candidates.append((coupling, (a, b, c), f3[a, b, c]))
        candidates.sort(reverse=True)
        rows.append({
            "q": float(q[qi]), "u": float(u[uj]),
            "projected_frequencies_cm": omega.tolist(),
            "largest_outofplane_planar_cubic_matrix_elements_cm": [
                {"ts_modes": [i + 1 for i in triple],
                 "matrix_element_cm": float(value),
                 "signed_force_constant_cm": float(force)}
                for value, triple, force in candidates[:30]
            ],
            "cubic_tensor_cm": f3.tolist(),
        })
        print(f"q={q[qi]:.2f}: strongest mixed cubic {candidates[0][0]:.3f} cm-1", flush=True)
    output = {
        "method": "analytic PES Hessian finite difference in fixed TS normal modes",
        "step_sqrt_amu_angstrom": args.step,
        "outofplane_ts_modes": [i + 1 for i in sorted(outofplane)],
        "planar_bath_ts_modes": [i + 1 for i in sorted(planar)],
        "interpretation": "screening only: no perturbative correction or variational splitting is inferred",
        "rows": rows,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
