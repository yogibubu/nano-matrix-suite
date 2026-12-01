"""Contract three out-of-plane modes across the transfer/planar-mode surface.

The fixed TS-mode basis makes neighboring local wavefunctions directly
comparable. Their overlaps give diagonal Born--Huang kinetic corrections in
both active directions. The residual bath is harmonic, optionally corrected
by numerical one-mode levels along the transfer path or at every surface point.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline, RegularGridInterpolator
from scipy.linalg import eigh_tridiagonal, null_space
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (BOHR_ANGSTROM, FREQUENCY_FACTOR,
                                            ORDER, PES_ORDER, SQRT_MASS, geometry)
from explicit_transverse_2d import HARTREE_TO_CM, KINETIC_CM, solve_2d
from sine_dvr_kinetic import three_dimensional_sine_hamiltonian


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=12)
    parser.add_argument("--qmax", type=float, default=1.0)
    parser.add_argument("--residual-correction", type=Path)
    parser.add_argument("--residual-correction-surface", action="store_true")
    parser.add_argument("--sine-kinetic", action="store_true")
    args = parser.parse_args()
    if args.residual_correction and args.residual_correction_surface:
        raise ValueError("choose either path or surface residual corrections")
    source = json.loads(args.surface.read_text())
    qall = np.array(source["q"])
    q = qall[qall <= args.qmax + 1e-12]
    u = np.array(source["u"])
    records = np.array(source["records"], dtype=object).reshape(len(qall), len(u))[:len(q)]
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
    active = (1, 2, 11)  # TS modes 2, 3, 12
    planar_active = int(source["active_ts_mode"]) - 1
    inactive = [i for i in range(1, 21)
                if i not in active and i != planar_active]
    active_basis = modes[:, active]
    inactive_basis = modes[:, inactive]
    residual_basis = modes[:, (5, 7, 9)]  # TS modes 6, 8, 10
    widths = (1.6, 1.6, 1.2)
    grids = [np.linspace(-width, width, args.intervals + 1)[1:-1]
             for width in widths]
    count = args.intervals - 1
    kinetic = None
    if not args.sine_kinetic:
        identities = [eye(count, format="csr") for _ in range(3)]
        for axis, grid in enumerate(grids):
            coefficient = KINETIC_CM / (grid[1] - grid[0])**2
            one = diags((-coefficient * np.ones(count - 1),
                         2 * coefficient * np.ones(count),
                         -coefficient * np.ones(count - 1)),
                        (-1, 0, 1), format="csr")
            factors = [one if i == axis else identities[i] for i in range(3)]
            contribution = kron(kron(factors[0], factors[1], format="csr"),
                                factors[2], format="csr")
            kinetic = contribution if kinetic is None else kinetic + contribution
    points = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    displacements = (active_basis @ points.T) / SQRT_MASS[:, None]
    levels = np.empty((len(q), len(u)))
    residual_zpe = np.empty_like(levels)
    residual_surface_correction = np.zeros_like(levels)
    vectors = np.empty((len(q), len(u), len(points)))
    electronic = np.empty_like(levels)
    for i, qvalue in enumerate(q):
        for j, uvalue in enumerate(u):
            row = records[i, j]
            z = np.asarray(row["bath_coordinates"])
            coords = saddle + ((modes[:, 0] * qvalue
                                + modes[:, 1:] @ z) / SQRT_MASS).reshape(9, 3)
            e, hessian = evaluate(coords, True)
            if abs(e - row["energy_hartree"]) > 1e-8:
                raise ValueError("reconstructed geometry does not match acquired PES energy")
            electronic[i, j] = e
            weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
            residual_eigenvalues = np.linalg.eigvalsh(
                inactive_basis.T @ weighted @ inactive_basis)
            if residual_eigenvalues[0] <= 0:
                raise ValueError(f"residual bath unstable at q={qvalue}, u={uvalue}")
            residual_zpe[i, j] = (.5 * FREQUENCY_FACTOR
                                  * np.sqrt(residual_eigenvalues).sum())
            if args.residual_correction_surface:
                eigenvalues, eigenvectors = np.linalg.eigh(
                    residual_basis.T @ weighted @ residual_basis)
                if eigenvalues[0] <= 0:
                    raise ValueError(f"residual correction unstable at q={qvalue}, u={uvalue}")
                positive = np.arange(0, 1.6001, .05)
                samples = np.r_[-positive[:0:-1], positive]
                interior = np.linspace(-1.6, 1.6, 602)[1:-1]
                coefficient = KINETIC_CM / (interior[1] - interior[0])**2
                for mode in range(3):
                    direction = residual_basis @ eigenvectors[:, mode]
                    pair = np.empty(len(positive))
                    for k, value in enumerate(positive):
                        displacement = (direction * value / SQRT_MASS).reshape(9, 3)
                        pair[k] = .5 * (evaluate(coords + displacement)[0]
                                         + evaluate(coords - displacement)[0])
                    sampled = ((CubicSpline(samples, np.r_[pair[:0:-1], pair])
                                (interior) - e) * HARTREE_TO_CM)
                    ground = eigh_tridiagonal(
                        2 * coefficient + sampled,
                        np.full(len(interior) - 1, -coefficient),
                        select="i", select_range=(0, 0),
                        check_finite=False)[0][0]
                    residual_surface_correction[i, j] += (
                        ground - .5 * FREQUENCY_FACTOR * np.sqrt(eigenvalues[mode]))
            potential = np.empty(len(points))
            for k in range(len(points)):
                displaced = coords + displacements[:, k].reshape(9, 3)
                potential[k] = (evaluate(displaced)[0] - e) * HARTREE_TO_CM
            if args.sine_kinetic:
                hamiltonian = three_dimensional_sine_hamiltonian(grids, widths, potential)
                seed = vectors[i, j - 1] if j else (vectors[i - 1, j] if i else None)
                eigval, eigvec = eigsh(hamiltonian, k=1, which="SA",
                                       v0=seed, tol=2e-8)
            else:
                hamiltonian = kinetic + diags(potential, format="csr")
                eigval, eigvec = eigsh(hamiltonian, k=1,
                                       sigma=float(potential.min()) - 1000,
                                       which="LM", tol=2e-8)
            levels[i, j] = eigval[0]
            vector = eigvec[:, 0]
            if vector.sum() < 0:
                vector *= -1
            vectors[i, j] = vector
        print(f"q={qvalue:.2f} completed", flush=True)
    dq, du = q[1] - q[0], u[1] - u[0]
    overlap_q = np.sum(vectors[:-1] * vectors[1:], axis=2)
    overlap_u = np.sum(vectors[:, :-1] * vectors[:, 1:], axis=2)
    metric_q_middle = 2 * (1 - overlap_q) / dq**2
    metric_u_middle = 2 * (1 - overlap_u) / du**2
    metric_q = np.concatenate((metric_q_middle[:1],
                               .5 * (metric_q_middle[:-1] + metric_q_middle[1:]),
                               metric_q_middle[-1:]), axis=0)
    metric_u = np.concatenate((metric_u_middle[:, :1],
                               .5 * (metric_u_middle[:, :-1] + metric_u_middle[:, 1:]),
                               metric_u_middle[:, -1:]), axis=1)
    if min(metric_q.min(), metric_u.min()) < -1e-8:
        raise ValueError("negative local quantum metric")
    correction = np.zeros(len(q))
    if args.residual_correction:
        residual = json.loads(args.residual_correction.read_text())["rows"]
        if len(residual) != len(q) or any(abs(item["q"] - value) > 1e-12
                                         for item, value in zip(residual, q)):
            raise ValueError("residual corrections use a different transfer grid")
        correction = np.array([item["correction_cm"] for item in residual])
    bath = levels + residual_zpe + correction[:, None] + residual_surface_correction
    qfull = np.r_[-q[:0:-1], q]
    efull = np.concatenate((electronic[:0:-1], electronic), axis=0)
    energy_spline = RectBivariateSpline(qfull, u, efull)

    def electron_surface(qvalues: np.ndarray, uvalues: np.ndarray) -> np.ndarray:
        x, y = np.meshgrid(qvalues, uvalues, indexing="ij")
        return ((energy_spline.ev(x.ravel(), y.ravel()).reshape(x.shape)
                 - electronic.min()) * HARTREE_TO_CM)

    def interpolate(array: np.ndarray):
        interpolator = RegularGridInterpolator((q, u), array, bounds_error=True)
        def surface(qvalues: np.ndarray, uvalues: np.ndarray) -> np.ndarray:
            x, y = np.meshgrid(qvalues, uvalues, indexing="ij")
            return interpolator(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
        return surface

    zeros = np.zeros(len(q))
    ones = np.ones_like(zeros)
    calculations = []
    for nq, nu in ((180, 48), (240, 64)):
        for name, bath_data in (("adiabatic", bath),
                                ("born_huang", bath + KINETIC_CM * (metric_q + metric_u))):
            result = solve_2d(
                q, zeros, zeros, ones, zeros,
                qmax=args.qmax, transverse_halfwidth=float(max(abs(u))),
                nq=nq, nt=nu, include_path_metric=False,
                electronic_surface=electron_surface,
                bath_zpe_surface=interpolate(bath_data),
            )
            result["model"] = name
            calculations.append(result)
            print(nq, nu, name, result["splitting_cm"], flush=True)
    output = {
        "source": str(args.surface), "active_outofplane_ts_modes": [2, 3, 12],
        "active_planar_ts_mode": planar_active + 1,
        "intervals_per_outofplane_axis": args.intervals,
        "local_kinetic": "sine DVR" if args.sine_kinetic else "second-order finite difference",
        "residual_correction": str(args.residual_correction)
        if args.residual_correction else None,
        "residual_correction_surface": args.residual_correction_surface,
        "q": q.tolist(), "u": u.tolist(),
        "three_mode_ground_cm": levels.tolist(),
        "residual_harmonic_zpe_cm": residual_zpe.tolist(),
        "residual_surface_correction_cm": residual_surface_correction.tolist(),
        "neighbor_ground_overlap_q": overlap_q.tolist(),
        "neighbor_ground_overlap_u": overlap_u.tolist(),
        "diagonal_quantum_metric_q": metric_q.tolist(),
        "diagonal_quantum_metric_u": metric_u.tolist(),
        "calculations": calculations,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
