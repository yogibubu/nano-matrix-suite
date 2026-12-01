"""Two-dimensional transfer surface with dynamically coupled out-of-plane VCI.

The electronic potential depends on the transfer mode and planar TS mode 5.
At every point, the out-of-plane modes are contracted by a local VCI built
from one- and two-mode cuts of the same PES. The remaining planar modes are
harmonic; ground-channel overlaps supply diagonal Born--Huang corrections.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.linalg import eigh, null_space
from scipy.optimize import linear_sum_assignment
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (
    BOHR_ANGSTROM, FREQUENCY_FACTOR, ORDER, PES_ORDER, SQRT_MASS, geometry,
)
from explicit_transverse_2d import HARTREE_TO_CM, KINETIC_CM, solve_2d
from sine_dvr_kinetic import one_dimensional_sine_kinetic
from six_mode_pair_vci import (
    MODE_INDICES, WIDTHS, c2_modal_signs, local_overlap, occupations,
    pair_matrix, pair_sparse_matrix, physical_modal_overlaps,
)
from matrix_gf import solve_diagonal_pair_vscf


def vscf_pair_modals(one_hamiltonians, pair_potentials, retained):
    """Historical benchmark tuple contract backed by the canonical GF solver."""
    result = solve_diagonal_pair_vscf(
        one_hamiltonians, pair_potentials, retained_modals=retained,
    )
    return (
        list(result.modal_energies), list(result.modal_coefficients),
        result.residual_pair_potentials, result.double_counting_energy,
        result.iterations,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=16)
    parser.add_argument("--maximum-quanta", type=int, default=4)
    parser.add_argument("--mode-count", type=int, choices=(3, 6), default=6)
    parser.add_argument("--additional-ts-modes", type=str, default="")
    parser.add_argument("--state-archive", type=Path)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--sample-q", type=str, default="")
    parser.add_argument("--sample-u", type=str, default="")
    parser.add_argument("--local-harmonic-rotate", action="store_true")
    parser.add_argument("--vscf", action="store_true")
    parser.add_argument("--vscf-density-mixing", type=float, default=0.5)
    parser.add_argument("--vscf-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--vscf-maximum-iterations", type=int, default=200)
    args = parser.parse_args()
    if args.local_harmonic_rotate and not (args.sample_q or args.sample_u):
        raise ValueError("local harmonic rotation is supported for sampled diagnostics")
    if args.intervals <= args.maximum_quanta + 1:
        raise ValueError("sine DVR needs more points than retained modal levels")

    source = json.loads(args.surface.read_text())
    all_q = np.asarray(source["q"])
    all_u = np.asarray(source["u"])
    records = np.asarray(source["records"], dtype=object).reshape(len(all_q), len(all_u))
    q_indices = np.flatnonzero(all_q <= 1.0 + 1e-12)
    u_indices = np.arange(len(all_u))
    sample_q = tuple(float(value) for value in args.sample_q.split(",") if value.strip())
    sample_u = tuple(float(value) for value in args.sample_u.split(",") if value.strip())
    if sample_q:
        q_indices = np.asarray([int(np.argmin(abs(all_q - value))) for value in sample_q])
        if any(abs(all_q[index] - value) > 1e-8
               for index, value in zip(q_indices, sample_q)):
            raise ValueError("each sampled q must be on the acquired grid")
    if sample_u:
        u_indices = np.asarray([int(np.argmin(abs(all_u - value))) for value in sample_u])
        if any(abs(all_u[index] - value) > 1e-8
               for index, value in zip(u_indices, sample_u)):
            raise ValueError("each sampled u must be on the acquired grid")
    q = all_q[q_indices]
    u = all_u[u_indices]
    records = records[np.ix_(q_indices, u_indices)]
    saddle = geometry(args.surface.parent / "transfer_ts.xyz")
    minimum = geometry(args.surface.parent / "minimum.xyz")
    fn = ctypes.CDLL(str(args.library)).pes_eval_c
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]

    def evaluate(coords: np.ndarray, hessian: bool = False):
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
    weighted_saddle = evaluate(saddle, True)[1] / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    _, rotation = np.linalg.eigh(vibration.T @ weighted_saddle @ vibration)
    modes = vibration @ rotation
    if modes[:, 0] @ ((minimum - saddle).ravel() * SQRT_MASS) < 0:
        modes[:, 0] *= -1
    additional = tuple(int(item) - 1 for item in args.additional_ts_modes.split(",")
                       if item.strip())
    active = MODE_INDICES[:args.mode_count] + additional
    if len(set(active)) != len(active) or any(i <= 0 or i >= 21 for i in active):
        raise ValueError("active TS modes must be distinct positive vibrational modes")
    planar = int(source["active_ts_mode"]) - 1
    if planar in active:
        raise ValueError("planar explicit coordinate overlaps the local VCI")
    inactive = [k for k in range(1, 21) if k not in active and k != planar]

    modal_signs = c2_modal_signs(saddle, modes)
    retained = args.maximum_quanta + 1
    states = occupations(len(active), args.maximum_quanta)
    sparse_local = len(states) > 300
    if not 1 <= args.channels <= len(states):
        raise ValueError("requested local channels exceed the finite VCI space")
    ts_curvature = np.diag(modes.T @ weighted_saddle @ modes)
    extra_widths = tuple(max(0.35, min(1.2, 5 * np.sqrt(
        KINETIC_CM / (FREQUENCY_FACTOR * np.sqrt(ts_curvature[index]))
    ))) for index in additional)
    widths = WIDTHS[:args.mode_count] + extra_widths
    grids = [np.linspace(-width, width, args.intervals + 1)[1:-1]
             for width in widths]
    kinetic = [one_dimensional_sine_kinetic(grid, width).toarray()
               for grid, width in zip(grids, widths)]
    displacements = [
        (modes[:, index, None] * grid[None, :] / SQRT_MASS[:, None]).T.reshape(-1, 9, 3)
        for index, grid in zip(active, grids)
    ]
    pairs = tuple(combinations(range(len(active)), 2))
    electronic = np.empty((len(q), len(u)))
    local_energy = np.empty_like(electronic)
    residual_zpe = np.empty_like(electronic)
    minimum_modal_boundary_clearance = float("inf")
    vectors = np.empty((len(q), len(u), len(states)))
    channel_levels = np.empty((len(q), len(u), args.channels))
    channel_vectors = np.empty((len(q), len(u), len(states), args.channels))
    modal_coefficients = np.empty((len(q), len(u), len(active),
                                   args.intervals - 1, retained))
    mode_offsets = np.empty((len(q), len(u), len(active)))
    vscf_iterations = np.zeros((len(q), len(u)), dtype=int)
    vscf_density_change = np.zeros((len(q), len(u)))
    modals: list[list[list[np.ndarray]]] = [[[] for _ in u] for _ in q]
    for qi, qvalue in enumerate(q):
        for uj, uvalue in enumerate(u):
            record = records[qi, uj]
            bath = np.asarray(record["bath_coordinates"])
            mode_offsets[qi, uj] = [bath[index - 1] for index in active]
            center = saddle + ((modes[:, 0] * qvalue
                                + modes[:, 1:] @ bath) / SQRT_MASS).reshape(9, 3)
            e, hessian = evaluate(center, True)
            if abs(e - record["energy_hartree"]) > 1e-8:
                raise ValueError("reconstructed surface geometry has inconsistent PES energy")
            electronic[qi, uj] = e
            weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
            eigenvalues = np.linalg.eigvalsh(
                modes[:, inactive].T @ weighted @ modes[:, inactive]
            ) if inactive else np.empty(0)
            if len(eigenvalues) and eigenvalues[0] <= 0:
                raise ValueError(f"inactive planar block unstable at q={qvalue}, u={uvalue}")
            residual_zpe[qi, uj] = .5 * FREQUENCY_FACTOR * np.sqrt(eigenvalues).sum()

            local_displacements = displacements
            if args.local_harmonic_rotate:
                rotation_active = np.eye(len(active))
                for group in (np.arange(args.mode_count),
                              np.arange(args.mode_count, len(active))):
                    if len(group) < 2:
                        continue
                    block = modes[:, np.asarray(active)[group]].T @ weighted @ modes[
                        :, np.asarray(active)[group]
                    ]
                    curvature, eigenvectors = np.linalg.eigh(block)
                    if curvature[0] <= 0:
                        raise ValueError("sampled local harmonic block is unstable")
                    row, column = linear_sum_assignment(-abs(eigenvectors)**2)
                    assigned = eigenvectors[:, column[np.argsort(row)]]
                    assigned *= np.sign(np.diag(assigned))[None, :]
                    rotation_active[np.ix_(group, group)] = assigned
                directions = modes[:, active] @ rotation_active
                local_displacements = [
                    (directions[:, index, None] * grid[None, :]
                     / SQRT_MASS[:, None]).T.reshape(-1, 9, 3)
                    for index, grid in enumerate(grids)
                ]

            one_cuts = []
            one_hamiltonians = []
            one_levels = []
            local_modals = []
            for t, direction in zip(kinetic, local_displacements):
                potential = np.array([evaluate(center + delta)[0] - e
                                      for delta in direction]) * HARTREE_TO_CM
                level, vector = eigh(t + np.diag(potential),
                                     subset_by_index=(0, retained - 1))
                minimum_modal_boundary_clearance = min(
                    minimum_modal_boundary_clearance,
                    float(min(potential[0], potential[-1]) - level[0]),
                )
                one_cuts.append(potential)
                one_hamiltonians.append(t + np.diag(potential))
                one_levels.append(level)
                local_modals.append(vector)
            pair_potentials = {}
            for i, j in pairs:
                potential = np.empty((len(grids[i]), len(grids[j])))
                for a, delta_i in enumerate(local_displacements[i]):
                    for b, delta_j in enumerate(local_displacements[j]):
                        potential[a, b] = (
                            evaluate(center + delta_i + delta_j)[0] - e
                        ) * HARTREE_TO_CM - one_cuts[i][a] - one_cuts[j][b]
                pair_potentials[i, j] = potential
            constant = 0.0
            if args.vscf:
                vscf = solve_diagonal_pair_vscf(
                    one_hamiltonians,
                    pair_potentials,
                    retained_modals=retained,
                    density_mixing=args.vscf_density_mixing,
                    convergence_tolerance=args.vscf_tolerance,
                    maximum_iterations=args.vscf_maximum_iterations,
                )
                one_levels = list(vscf.modal_energies)
                local_modals = list(vscf.modal_coefficients)
                pair_potentials = vscf.residual_pair_potentials
                constant = vscf.double_counting_energy
                vscf_iterations[qi, uj] = vscf.iterations
                vscf_density_change[qi, uj] = vscf.maximum_density_change
            base = np.zeros(len(states))
            for mode in range(len(active)):
                base += one_levels[mode][states[:, mode]]
            base -= constant
            hamiltonian = (diags(base, format="csr") if sparse_local
                           else np.diag(base))
            for (i, j), potential in pair_potentials.items():
                integral = np.einsum("xa,xb,xy,yc,yd->abcd",
                                     local_modals[i], local_modals[i], potential,
                                     local_modals[j], local_modals[j], optimize=True)
                hamiltonian += (
                    pair_sparse_matrix(states, (i, j), integral) if sparse_local
                    else pair_matrix(states, (i, j), integral)
                )
            if sparse_local:
                level, vector = eigsh(hamiltonian, k=args.channels,
                                      which="SA", tol=1e-9)
                order = np.argsort(level)
                level, vector = level[order], vector[:, order]
            else:
                level, vector = eigh(
                    hamiltonian, subset_by_index=(0, args.channels - 1),
                )
            local_energy[qi, uj] = level[0]
            vectors[qi, uj] = vector[:, 0]
            modals[qi][uj] = local_modals
            channel_levels[qi, uj] = level
            channel_vectors[qi, uj] = vector
            modal_coefficients[qi, uj] = np.stack(local_modals)
        print(f"q={qvalue:.2f} completed", flush=True)

    if sample_q or sample_u:
        diagnostics = []
        for qi in range(len(q)):
            line = []
            for uj in range(len(u)):
                probabilities = channel_vectors[qi, uj, :, 0]**2
                mean_occupations = probabilities @ states
                shell_weights = [float(probabilities[states.sum(axis=1) == n].sum())
                                 for n in range(args.maximum_quanta + 1)]
                dominant = np.argsort(probabilities)[-12:][::-1]
                line.append({
                    "mean_quanta_by_active_mode": mean_occupations.tolist(),
                    "total_quantum_shell_weights": shell_weights,
                    "dominant_product_states": [
                        {"occupations": states[index].tolist(),
                         "weight": float(probabilities[index])}
                        for index in dominant
                    ],
                })
            diagnostics.append(line)
        output = {
            "schema": "matrix.lock.malonaldehyde_nmode_vscf.v1",
            "method": "sampled local multimode VCI on a two-mode PES expansion",
            "active_ts_modes": [i + 1 for i in active],
            "q": q.tolist(), "u": u.tolist(),
            "maximum_total_quanta": args.maximum_quanta,
            "product_basis_size": len(states),
            "local_harmonic_rotate": args.local_harmonic_rotate,
            "vscf": args.vscf,
            "vscf_iterations": vscf_iterations.tolist(),
            "vscf_maximum_density_change": vscf_density_change.tolist(),
            "vscf_density_mixing": args.vscf_density_mixing,
            "vscf_convergence_tolerance": args.vscf_tolerance,
            "vscf_iteration_limit": args.vscf_maximum_iterations,
            "local_ground_cm": local_energy.tolist(),
            "residual_harmonic_zpe_cm": residual_zpe.tolist(),
            "minimum_one_mode_boundary_potential_minus_ground_cm": minimum_modal_boundary_clearance,
            "ground_state_diagnostics": diagnostics,
        }
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        return

    overlap_q = np.empty((len(q) - 1, len(u)))
    overlap_u = np.empty((len(q), len(u) - 1))
    for qi in range(len(q)):
        for uj in range(len(u)):
            if qi + 1 < len(q):
                overlap_q[qi, uj] = abs(local_overlap(
                    modals[qi][uj], modals[qi + 1][uj],
                    vectors[qi, uj], vectors[qi + 1, uj], states,
                    physical_modal_overlaps(
                        modals[qi][uj], modals[qi + 1][uj],
                        mode_offsets[qi, uj], mode_offsets[qi + 1, uj], widths,
                    ),
                ))
            if uj + 1 < len(u):
                overlap_u[qi, uj] = abs(local_overlap(
                    modals[qi][uj], modals[qi][uj + 1],
                    vectors[qi, uj], vectors[qi, uj + 1], states,
                    physical_modal_overlaps(
                        modals[qi][uj], modals[qi][uj + 1],
                        mode_offsets[qi, uj], mode_offsets[qi, uj + 1], widths,
                    ),
                ))
    dq, du = q[1] - q[0], u[1] - u[0]
    metric_q_middle = 2 * (1 - overlap_q) / dq**2
    metric_u_middle = 2 * (1 - overlap_u) / du**2
    metric_q = np.concatenate((metric_q_middle[:1],
                               .5 * (metric_q_middle[:-1] + metric_q_middle[1:]),
                               metric_q_middle[-1:]), axis=0)
    metric_u = np.concatenate((metric_u_middle[:, :1],
                               .5 * (metric_u_middle[:, :-1] + metric_u_middle[:, 1:]),
                               metric_u_middle[:, -1:]), axis=1)
    if min(metric_q.min(), metric_u.min()) < -1e-8:
        raise ValueError("negative ground-state quantum metric")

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

    bath = local_energy + residual_zpe
    zeros = np.zeros(len(q))
    ones = np.ones(len(q))
    calculations = []
    for nq, nu in ((180, 48), (240, 64)):
        for name, data in (("adiabatic", bath),
                           ("born_huang", bath + KINETIC_CM * (metric_q + metric_u))):
            result = solve_2d(
                q, zeros, zeros, ones, zeros,
                qmax=1.0, transverse_halfwidth=float(max(abs(u))),
                nq=nq, nt=nu, include_path_metric=False,
                electronic_surface=electron_surface,
                bath_zpe_surface=interpolate(data),
            )
            calculations.append({"nq": nq, "nu": nu, "model": name,
                                 "splitting_cm": result["splitting_cm"],
                                 "levels_cm": result["levels_cm"]})
            print(nq, nu, name, result["splitting_cm"], flush=True)
    output = {
        "schema": "matrix.lock.malonaldehyde_nmode_vscf.v1",
        "method": "two-dimensional transfer/planar surface with local out-of-plane VCI",
        "limitations": "two-mode expansion of out-of-plane PES; remaining planar modes harmonic; ground-channel transport",
        "source": str(args.surface),
        "active_ts_modes": [i + 1 for i in active],
        "active_c2_characters": [modal_signs[i] for i in active],
        "planar_ts_mode": planar + 1,
        "intervals_per_outofplane_axis": args.intervals,
        "maximum_total_quanta": args.maximum_quanta,
        "product_basis_size": len(states),
        "vscf": args.vscf,
        "vscf_iterations": vscf_iterations.tolist(),
        "vscf_maximum_density_change": vscf_density_change.tolist(),
        "vscf_density_mixing": args.vscf_density_mixing,
        "vscf_convergence_tolerance": args.vscf_tolerance,
        "vscf_iteration_limit": args.vscf_maximum_iterations,
        "minimum_one_mode_boundary_potential_minus_ground_cm": minimum_modal_boundary_clearance,
        "q": q.tolist(), "u": u.tolist(),
        "local_energy_cm": local_energy.tolist(),
        "residual_harmonic_zpe_cm": residual_zpe.tolist(),
        "neighbor_ground_overlap_q": overlap_q.tolist(),
        "neighbor_ground_overlap_u": overlap_u.tolist(),
        "diagonal_quantum_metric_q": metric_q.tolist(),
        "diagonal_quantum_metric_u": metric_u.tolist(),
        "calculations": calculations,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    if args.state_archive:
        np.savez_compressed(
            args.state_archive,
            q=q, u=u, electronic_hartree=electronic,
            residual_harmonic_zpe_cm=residual_zpe,
            modal_coefficients=modal_coefficients,
            mode_offsets=mode_offsets,
            mode_halfwidths=np.asarray(widths),
            active_c2_characters=np.asarray([modal_signs[i] for i in active]),
            ci_coefficients=channel_vectors,
            local_levels_cm=channel_levels,
            occupations=states,
            active_ts_modes=np.asarray([i + 1 for i in active]),
            planar_ts_mode=np.asarray(planar + 1),
        )


if __name__ == "__main__":
    main()
