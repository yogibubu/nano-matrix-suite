"""Minimum-centred quartic LAM/SAM field with the saved transfer DVR scan.

The published PES supplies one local field at the positive minimum.  Its
well-exchange image supplies the negative well without a second fit.  The
relaxed 1D scan enters as sampled energies, with the local polynomial
contribution on that same path removed before the transverse coordinate is
introduced.  No Hessian is evaluated along the transfer path.
"""

from __future__ import annotations

import argparse
import ctypes
from itertools import permutations
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import null_space
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (
    BOHR_ANGSTROM, ORDER, PES_ORDER, SQRT_MASS, geometry,
)
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM


HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "high_level_reference"


class PublishedPES:
    def __init__(self, library: Path):
        function = ctypes.CDLL(str(library.resolve())).pes_eval_c
        function.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ]
        self.function = function

    def evaluate(self, xyz_angstrom: np.ndarray, *, hessian: bool = False,
                 with_gradient: bool = False):
        xyz = np.asfortranarray(xyz_angstrom[np.argsort(ORDER)].T / BOHR_ANGSTROM)
        energy = ctypes.c_double()
        gradient = np.zeros(27)
        packed = np.zeros(378)
        # The published wrapper fills the energy only for iopt=0.  Its
        # gradient and Hessian branches leave that output at zero.
        self.function(xyz, 0, ctypes.byref(energy), gradient, packed)
        if with_gradient:
            ignored_energy = ctypes.c_double()
            self.function(xyz, 1, ctypes.byref(ignored_energy), gradient, packed)
        if hessian:
            ignored_energy = ctypes.c_double()
            self.function(xyz, 2, ctypes.byref(ignored_energy), gradient, packed)
        if not hessian:
            if with_gradient:
                return energy.value, gradient[PES_ORDER]
            return energy.value
        matrix = np.zeros((27, 27))
        lower = np.tril_indices(27)
        matrix[lower] = packed
        matrix += np.tril(matrix, -1).T
        matrix = matrix[np.ix_(PES_ORDER, PES_ORDER)]
        if with_gradient:
            return energy.value, gradient[PES_ORDER], matrix
        return energy.value, matrix


def saddle_modes(pes: PublishedPES):
    saddle = geometry(DATA / "transfer_ts.xyz")
    _, hessian = pes.evaluate(saddle, hessian=True)
    rigid = []
    for axis in np.eye(3):
        rigid.extend((np.tile(axis, (9, 1)).ravel() * SQRT_MASS,
                      np.cross(np.tile(axis, (9, 1)), saddle).ravel() * SQRT_MASS))
    vibration = null_space(np.stack(rigid, axis=1).T)
    values, rotation = np.linalg.eigh(
        vibration.T @ (hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :])
        @ vibration)
    if values[0] >= 0 or np.any(values[1:] <= 0):
        raise ValueError("the saved structure is not a first-order saddle")
    modes = vibration @ rotation
    minimum = geometry(DATA / "minimum.xyz")
    projection = modes.T @ ((minimum - saddle).ravel() * SQRT_MASS)
    if projection[0] < 0:
        modes[:, 0] *= -1
        projection[0] *= -1
    if projection[4] < 0:
        modes[:, 4] *= -1
        projection[4] *= -1
    return saddle, minimum, modes, projection


def local_force_field(pes: PublishedPES, minimum: np.ndarray,
                      directions: np.ndarray, step: float = 0.035):
    """Full symmetric two-mode F2, F3, F4 from analytic PES Hessians."""
    cartesian = (directions / SQRT_MASS[:, None]).T.reshape(2, 9, 3)

    def projected_hessian(offset):
        xyz = minimum + np.einsum("i,ijk->jk", offset, cartesian)
        _, hessian = pes.evaluate(xyz, hessian=True)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        return directions.T @ weighted @ directions / BOHR_ANGSTROM**2

    zero = np.zeros(2)
    f2 = projected_hessian(zero)
    plus = [projected_hessian(step * axis) for axis in np.eye(2)]
    minus = [projected_hessian(-step * axis) for axis in np.eye(2)]
    f3 = np.empty((2,) * 3)
    f4 = np.empty((2,) * 4)
    for k in range(2):
        f3[:, :, k] = (plus[k] - minus[k]) / (2 * step)
        f4[:, :, k, k] = (plus[k] + minus[k] - 2 * f2) / step**2
    mixed = (projected_hessian(np.array((step, step)))
             - projected_hessian(np.array((step, -step)))
             - projected_hessian(np.array((-step, step)))
             + projected_hessian(np.array((-step, -step)))) / (4 * step**2)
    f4[:, :, 0, 1] = f4[:, :, 1, 0] = mixed

    def symmetrize(tensor):
        return sum(np.transpose(tensor, p)
                   for p in permutations(range(tensor.ndim))) / factorial(tensor.ndim)

    return tuple(symmetrize(tensor) for tensor in (f2, f3, f4))


def polynomial(field, dq, du):
    coordinates = np.array(np.broadcast_arrays(dq, du))
    return sum(np.einsum("".join("ijkl"[:tensor.ndim]) + "," +
                         ",".join("ijkl"[i] + "..." for i in range(tensor.ndim)) +
                         "->...", tensor, *([coordinates] * tensor.ndim),
                         optimize=True) * HARTREE_TO_CM / factorial(tensor.ndim)
               for tensor in field)


def sampled_potential(field, q, u, q_min, u_min, records):
    """Exact scan diagonal and a symmetry-paired fixed minimum quartic."""
    positive = np.asarray([entry["q"] for entry in records])
    energy = np.asarray([entry["energy_hartree"] for entry in records])
    path_u = np.asarray([entry["bath_coordinates"][3] for entry in records])
    scan = PchipInterpolator(positive, (energy - energy.min()) * HARTREE_TO_CM)
    transverse = PchipInterpolator(positive, path_u)
    absolute_q = np.abs(q)
    path = transverse(absolute_q)
    local = polynomial(field, absolute_q - q_min, u - u_min)
    baseline = polynomial(field, absolute_q - q_min, path - u_min)
    return scan(absolute_q) + local - baseline


def published_potential_on_grid(pes, q, u, modes, records):
    """Independent PES values on the identical DVR grid and coordinate path."""
    positive = np.asarray([entry["q"] for entry in records])
    geometries = np.asarray([entry["xyz_angstrom"] for entry in records])
    path_u = np.asarray([entry["bath_coordinates"][3] for entry in records])
    geometry = PchipInterpolator(positive, geometries, axis=0)
    transverse = PchipInterpolator(positive, path_u)
    direction = (modes[:, 4] / SQRT_MASS).reshape(9, 3)
    base_energy = min(entry["energy_hartree"] for entry in records)
    potential = np.empty((len(q), len(u)))
    for i, coordinate in enumerate(q):
        absolute = abs(coordinate)
        base = geometry(absolute)
        center = transverse(absolute)
        for j, transverse_coordinate in enumerate(u):
            potential[i, j] = (pes.evaluate(base + (transverse_coordinate - center) * direction)
                               - base_energy) * HARTREE_TO_CM
    return potential


def transverse_field_error(pes, field, modes, projected_minimum, records):
    """Compare the local quartic with the published PES within one well."""
    direction = (modes[:, 4] / SQRT_MASS).reshape(9, 3)
    deviations = []
    for target_q in (0.0, 0.2, 0.4, 0.6):
        record = min(records, key=lambda item: abs(item["q"] - target_q))
        base = np.asarray(record["xyz_angstrom"])
        u0 = float(record["bath_coordinates"][3])
        for displacement in (-0.2, 0.2):
            actual = (pes.evaluate(base + displacement * direction)
                      - record["energy_hartree"]) * HARTREE_TO_CM
            predicted = (
                sampled_potential(field, target_q, u0 + displacement,
                                  projected_minimum[0], projected_minimum[4], records)
                - sampled_potential(field, target_q, u0,
                                    projected_minimum[0], projected_minimum[4], records)
            )
            deviations.append(float(predicted - actual))
    return float(max(abs(value) for value in deviations))


def _sine_kinetic(n: int, bound: float):
    step = 2 * bound / (n + 1)
    return diags((-KINETIC_CM / step**2 * np.ones(n - 1),
                  2 * KINETIC_CM / step**2 * np.ones(n),
                  -KINETIC_CM / step**2 * np.ones(n - 1)),
                 (-1, 0, 1), format="csr")


def run(library: Path, *, q_points=96, u_points=44, q_bound=0.9,
        u_lower=-1.5, u_upper=2.5, step=0.035, compare_published=False):
    pes = PublishedPES(library)
    _, minimum, modes, projected_minimum = saddle_modes(pes)
    field = local_force_field(pes, minimum, modes[:, [0, 4]], step)
    records = json.loads((DATA / "relaxed_qim_1d.json").read_text())["records"]
    q = np.linspace(-q_bound, q_bound, q_points + 2)[1:-1]
    u = np.linspace(u_lower, u_upper, u_points + 2)[1:-1]
    if not np.allclose(np.diff(u), np.diff(u)[0]):
        raise ValueError("the transverse grid must be uniform")
    potential = sampled_potential(field, q[:, None], u[None, :],
                                  projected_minimum[0], projected_minimum[4], records)
    q_kinetic = _sine_kinetic(q_points, q_bound)
    u_step = u[1] - u[0]
    u_kinetic = diags((-KINETIC_CM / u_step**2 * np.ones(u_points - 1),
                       2 * KINETIC_CM / u_step**2 * np.ones(u_points),
                       -KINETIC_CM / u_step**2 * np.ones(u_points - 1)),
                      (-1, 0, 1), format="csr")
    hamiltonian = (kron(q_kinetic, eye(u_points, format="csr"))
                   + kron(eye(q_points, format="csr"), u_kinetic)
                   + diags(potential.ravel(), format="csr"))
    levels, vectors = eigsh(hamiltonian, k=4, which="SA", tol=1e-9)
    order = np.argsort(levels)
    levels, vectors = levels[order], vectors[:, order]
    parity = [float(vectors[:, i] @ vectors[:, i].reshape(q_points, u_points)[::-1].ravel())
              for i in range(4)]
    field_error = transverse_field_error(pes, field, modes, projected_minimum, records)
    published_splitting = None
    if compare_published:
        published = published_potential_on_grid(pes, q, u, modes, records)
        reference_hamiltonian = (kron(q_kinetic, eye(u_points, format="csr"))
                                 + kron(eye(q_points, format="csr"), u_kinetic)
                                 + diags(published.ravel(), format="csr"))
        reference_levels = np.sort(eigsh(reference_hamiltonian, k=2, which="SA",
                                         return_eigenvectors=False, tol=1e-9))
        published_splitting = float(reference_levels[1] - reference_levels[0])
    return dict(schema="matrix.pdvci.malonaldehyde.minimum_quartic_dvr.v1",
                status=("local_transverse_control_passed" if field_error < 10 else
                        "diagnostic_only_local_quartic_fails_off_minimum_control"),
                field_order=4, mixed_field_dimensions=2,
                field_reference="positive high-level-PES minimum",
                transfer_coordinate="published-surface saddle imaginary mode",
                q_min=float(projected_minimum[0]),
                u_min=float(projected_minimum[4]),
                q_points=q_points, u_points=u_points,
                q_bound=q_bound, u_bounds=[u_lower, u_upper],
                field_step=step, harmonic=field[0].tolist(),
                cubic=field[1].tolist(), quartic=field[2].tolist(),
                scan_profile_error_cm=float(max(abs(
                    sampled_potential(field, np.asarray([r["q"] for r in records]),
                                      np.asarray([r["bath_coordinates"][3] for r in records]),
                                      projected_minimum[0], projected_minimum[4], records)
                    - (np.asarray([r["energy_hartree"] for r in records])
                       - min(r["energy_hartree"] for r in records)) * HARTREE_TO_CM))),
                maximum_transverse_field_error_cm=field_error,
                published_pes_same_grid_splitting_cm=published_splitting,
                parity=parity, gaps_cm=(levels - levels[0]).tolist(),
                splitting_cm=float(levels[1] - levels[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--q-points", type=int, default=96)
    parser.add_argument("--u-points", type=int, default=44)
    parser.add_argument("--compare-published", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.library, q_points=args.q_points,
                         u_points=args.u_points,
                         compare_published=args.compare_published), indent=2))
