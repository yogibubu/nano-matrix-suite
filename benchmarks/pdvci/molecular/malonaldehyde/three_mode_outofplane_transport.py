"""Three-mode transverse contraction with an overlap-derived kinetic correction.

The active out-of-plane coordinates are fixed TS normal modes 2, 3, and 12.
Their local 3D ground wavefunction is computed on the published PES at each
point of the relaxed transfer path. Overlaps in this common basis give the
diagonal Born--Huang correction to transfer motion. Other modes enter through
their positive harmonic Hessian block. Excited transverse channels and
off-valley coupling to the planar mode remain outside this model.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import null_space
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (BOHR_ANGSTROM, FREQUENCY_FACTOR,
                                            ORDER, PES_ORDER, SQRT_MASS, geometry)
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM, solve
from sine_dvr_kinetic import three_dimensional_sine_hamiltonian


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=20)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--residual-correction", type=Path)
    parser.add_argument("--sine-kinetic", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.channels <= 8:
        raise ValueError("channel count must be between 1 and 8")
    path = json.loads((args.reference / "relaxed_qim_1d.json").read_text())["records"]
    qgrid = np.array([record["q"] for record in path if record["q"] <= 1.0 + 1e-12])
    saddle = geometry(args.reference / "transfer_ts.xyz")
    minimum = geometry(args.reference / "minimum.xyz")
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
    frequencies, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    modes = vibration @ rotation
    if modes[:, 0] @ ((minimum - saddle).ravel() * SQRT_MASS) < 0:
        modes[:, 0] *= -1
    active = (1, 2, 11)  # zero-based vibrational indices: TS modes 2, 3, 12
    inactive = [index for index in range(1, 21) if index not in active]
    active_basis = modes[:, active]
    inactive_basis = modes[:, inactive]
    widths = (1.6, 1.6, 1.2)
    grids = [np.linspace(-width, width, args.intervals + 1)[1:-1]
             for width in widths]
    count = len(grids[0])
    kinetic = None
    if not args.sine_kinetic:
        identities = [eye(count, format="csr") for _ in range(3)]
        for axis, grid in enumerate(grids):
            coefficient = KINETIC_CM / (grid[1] - grid[0])**2
            one = diags((-coefficient * np.ones(count - 1),
                         2 * coefficient * np.ones(count),
                         -coefficient * np.ones(count - 1)),
                        (-1, 0, 1), format="csr")
            factors = [one if index == axis else identities[index]
                       for index in range(3)]
            contribution = kron(kron(factors[0], factors[1], format="csr"),
                                factors[2], format="csr")
            kinetic = contribution if kinetic is None else kinetic + contribution
    points = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    rows = []
    wavefunctions = []
    for i, q in enumerate(qgrid):
        coords = np.array(path[i]["xyz_angstrom"])
        electronic, hessian = evaluate(coords, True)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        residual_eigenvalues = np.linalg.eigvalsh(
            inactive_basis.T @ weighted @ inactive_basis)
        if residual_eigenvalues[0] <= 0:
            raise ValueError(f"inactive Hessian unstable at q={q}")
        residual_zpe = float(.5 * FREQUENCY_FACTOR
                             * np.sqrt(residual_eigenvalues).sum())
        potential = np.empty(len(points))
        displacement = (active_basis @ points.T) / SQRT_MASS[:, None]
        for j in range(len(points)):
            displaced = coords + displacement[:, j].reshape(9, 3)
            potential[j] = ((evaluate(displaced)[0] - electronic) * HARTREE_TO_CM)
        if args.sine_kinetic:
            hamiltonian = three_dimensional_sine_hamiltonian(grids, widths, potential)
            seed = wavefunctions[-1][:, 0] if wavefunctions else None
            level, vector = eigsh(hamiltonian, k=args.channels, which="SA",
                                  v0=seed, tol=2e-8)
        else:
            hamiltonian = kinetic + diags(potential, format="csr")
            level, vector = eigsh(hamiltonian, k=args.channels,
                                  sigma=float(potential.min()) - 1000,
                                  which="LM", tol=2e-8)
        ordering = np.argsort(level)
        level, vector = level[ordering], vector[:, ordering]
        if vector[:, 0].sum() < 0:
            vector[:, 0] *= -1
        wavefunctions.append(vector)
        rows.append({"q": float(q), "electronic_hartree": electronic,
                     "three_mode_ground_cm": float(level[0]),
                     "three_mode_levels_cm": level.tolist(),
                     "residual_harmonic_zpe_cm": residual_zpe,
                     "potential_min_cm": float(potential.min()),
                     "potential_edge_min_cm": float(min(
                         potential.reshape((count,) * 3)[0].min(),
                         potential.reshape((count,) * 3)[-1].min()))})
        print(f"q={q:.2f} three_mode={level[0]:.3f} residual_zpe={residual_zpe:.3f}",
              flush=True)
    overlap = np.array([float(left[:, 0] @ right[:, 0])
                        for left, right in zip(wavefunctions[:-1], wavefunctions[1:])])
    h = qgrid[1] - qgrid[0]
    quantum_metric_midpoints = 2 * (1 - overlap) / h**2
    metric_q = np.r_[qgrid[0], .5 * (qgrid[:-1] + qgrid[1:]), qgrid[-1]]
    metric_values = np.r_[quantum_metric_midpoints[0], quantum_metric_midpoints,
                          quantum_metric_midpoints[-1]]
    quantum_metric = PchipInterpolator(metric_q, metric_values)(qgrid)
    if np.min(quantum_metric) < -1e-9:
        raise ValueError("negative diagonal quantum metric")
    effective = np.array([
        (row["electronic_hartree"] - min(r["electronic_hartree"] for r in rows))
        * HARTREE_TO_CM + row["three_mode_ground_cm"]
        + row["residual_harmonic_zpe_cm"] for row in rows])
    adiabatic = solve(qgrid, effective, 1.0, 1200)
    transported = solve(qgrid, effective + KINETIC_CM * quantum_metric, 1.0, 1200)
    multichannel = None
    if args.channels >= 1:
        residual_correction = np.zeros(len(qgrid))
        if args.residual_correction:
            correction_data = json.loads(args.residual_correction.read_text())
            correction_rows = correction_data["rows"]
            if len(correction_rows) != len(qgrid) or any(
                abs(item["q"] - q) > 1e-12
                for item, q in zip(correction_rows, qgrid)):
                raise ValueError("residual correction uses a different transfer grid")
            residual_correction = np.array([
                item["correction_cm"] for item in correction_rows])
        n = args.intervals - 1
        reflected = [vector.reshape(n, n, n, args.channels)[::-1, :, ::-1, :]
                     .reshape(-1, args.channels) for vector in wavefunctions]
        full_vectors = (reflected[:0:-1] + wavefunctions)[1:-1]
        full_rows = (rows[:0:-1] + rows)[1:-1]
        full_correction = np.r_[residual_correction[:0:-1],
                                residual_correction][1:-1]
        channel_count = args.channels
        nodes = len(full_rows)
        coupling = KINETIC_CM / h**2
        hamiltonian = np.zeros((nodes * channel_count,) * 2)
        electronic_offset = min(item["electronic_hartree"] for item in rows)
        neighbor_overlaps = []
        for node, (record, basis_vectors, correction) in enumerate(
            zip(full_rows, full_vectors, full_correction)):
            sl = slice(node * channel_count, (node + 1) * channel_count)
            common = ((record["electronic_hartree"] - electronic_offset)
                      * HARTREE_TO_CM + record["residual_harmonic_zpe_cm"]
                      + correction + 2 * coupling)
            hamiltonian[sl, sl] = np.diag(
                common + np.array(record["three_mode_levels_cm"]))
            if node + 1 < nodes:
                next_sl = slice((node + 1) * channel_count,
                                (node + 2) * channel_count)
                modal_overlap = basis_vectors.T @ full_vectors[node + 1]
                hamiltonian[sl, next_sl] = -coupling * modal_overlap
                hamiltonian[next_sl, sl] = -coupling * modal_overlap.T
                neighbor_overlaps.append(modal_overlap.tolist())
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
        midpoint = nodes // 2
        zero_vectors = full_vectors[midpoint]
        zero_reflection = zero_vectors.T @ reflected[0]
        parity = []
        for root in range(2):
            amplitudes = eigenvectors[:, root].reshape(nodes, channel_count)
            expectation = sum(
                2 * float(amplitudes[k] @ amplitudes[-1-k])
                for k in range(midpoint))
            expectation += float(amplitudes[midpoint] @ zero_reflection
                                 @ amplitudes[midpoint])
            parity.append(expectation)
        multichannel = {
            "channel_count": channel_count,
            "q_spacing": h,
            "residual_correction": str(args.residual_correction)
            if args.residual_correction else None,
            "levels_cm": eigenvalues[:4].tolist(),
            "splitting_cm": float(eigenvalues[1] - eigenvalues[0]),
            "parity_expectations": parity,
            "zero_q_channel_reflection": zero_reflection.tolist(),
            "neighbor_modal_overlaps": neighbor_overlaps,
        }
    output = {
        "method": "three fixed TS out-of-plane modes dynamically quantized; other 17 modes harmonic; diagonal Born-Huang transfer correction from neighboring overlaps",
        "active_ts_modes": [index + 1 for index in active],
        "intervals_per_outofplane_axis": args.intervals,
        "local_kinetic": "sine DVR" if args.sine_kinetic else "second-order finite difference",
        "ranges_sqrt_amu_angstrom": widths,
        "rows": rows,
        "neighbor_ground_overlaps": overlap.tolist(),
        "diagonal_quantum_metric": quantum_metric.tolist(),
        "adiabatic_transfer_dvr": adiabatic,
        "transported_transfer_dvr": transported,
        "multichannel_transfer": multichannel,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("adiabatic", adiabatic["splitting_cm"],
          "transported", transported["splitting_cm"],
          "multichannel", None if multichannel is None else multichannel["splitting_cm"])


if __name__ == "__main__":
    main()
