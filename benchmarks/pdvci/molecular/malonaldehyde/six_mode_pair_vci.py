"""Six out-of-plane modes coupled by a sampled two-mode PES expansion.

At each relaxed transfer point, one-dimensional sine-DVR modals are built for
TS modes 2, 3, 12, 6, 8, and 10. Every pair cut of the same electronic PES is
then contracted into a finite VCI. The other fourteen planar modes contribute
their projected harmonic zero-point energy. This resolves simultaneous
anharmonic pair coupling without identifying the result as full-dimensional.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh, null_space
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import (
    BOHR_ANGSTROM, FREQUENCY_FACTOR, ORDER, PES_ORDER, SQRT_MASS, geometry,
)
from sine_dvr_kinetic import one_dimensional_sine_kinetic
from symmetric_qim_dvr import HARTREE_TO_CM, KINETIC_CM, solve
from matrix_smith.survibfit.symmetry_detector import symmetry_elements_from_geometry


MODE_INDICES = (1, 2, 11, 5, 7, 9)  # zero-based TS modes 2, 3, 12, 6, 8, 10
WIDTHS = (1.6, 1.6, 1.2, 1.2, 1.2, 1.2)
C2_MODAL_SIGNS = (-1, 1, -1, -1, -1, 1)
SYMBOLS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")


def c2_modal_signs(saddle: np.ndarray, modes: np.ndarray) -> tuple[int, ...]:
    """Infer the exact well-exchange parity from the saved saddle geometry."""
    operations, _classes, permutations = symmetry_elements_from_geometry(
        SYMBOLS, saddle, tol=1e-3, max_n=2,
    )
    for (_name, rotation, _error), permutation in zip(
        operations, permutations, strict=True,
    ):
        if np.linalg.det(rotation) < 0 or tuple(permutation) == tuple(range(9)):
            continue
        operator = np.zeros((27, 27))
        for source, destination in enumerate(permutation):
            operator[3 * destination:3 * destination + 3,
                     3 * source:3 * source + 3] = rotation
        characters = np.diag(modes.T @ operator @ modes)
        if characters[0] < -0.999999 and np.allclose(
            abs(characters), 1, atol=1e-6,
        ):
            return tuple(int(np.sign(value)) for value in characters)
    raise ValueError("unable to identify the proper C2 operation exchanging wells")


def occupations(mode_count: int, maximum_quanta: int) -> np.ndarray:
    states = []
    def visit(prefix: tuple[int, ...], remaining: int) -> None:
        if len(prefix) == mode_count:
            states.append(prefix)
            return
        for quanta in range(remaining + 1):
            visit(prefix + (quanta,), remaining - quanta)
    visit((), maximum_quanta)
    return np.asarray(states, dtype=np.int16)


def pair_matrix(
    states: np.ndarray, pair: tuple[int, int], integral: np.ndarray,
) -> np.ndarray:
    """Contract one pair while enforcing Kronecker deltas on every spectator."""
    i, j = pair
    spectators = [k for k in range(states.shape[1]) if k not in pair]
    result = np.zeros((len(states), len(states)))
    blocks: dict[tuple[int, ...], list[int]] = {}
    for index, state in enumerate(states):
        blocks.setdefault(tuple(int(state[k]) for k in spectators), []).append(index)
    for indices in blocks.values():
        ids = np.asarray(indices)
        a = states[ids, i]
        b = states[ids, j]
        result[np.ix_(ids, ids)] = integral[
            a[:, None], a[None, :], b[:, None], b[None, :]
        ]
    return .5 * (result + result.T)


def pair_sparse_matrix(
    states: np.ndarray, pair: tuple[int, int], integral: np.ndarray,
):
    """Build only product states connected by one two-mode interaction."""
    i, j = pair
    spectators = [k for k in range(states.shape[1]) if k not in pair]
    blocks: dict[tuple[int, ...], list[int]] = {}
    for index, state in enumerate(states):
        blocks.setdefault(tuple(int(state[k]) for k in spectators), []).append(index)
    rows, columns, values = [], [], []
    for indices in blocks.values():
        ids = np.asarray(indices)
        a = states[ids, i]
        b = states[ids, j]
        block = integral[a[:, None], a[None, :], b[:, None], b[None, :]]
        rr, cc = np.nonzero(block)
        rows.extend(ids[rr].tolist())
        columns.extend(ids[cc].tolist())
        values.extend(block[rr, cc].tolist())
    result = coo_matrix(
        (values, (rows, columns)), shape=(len(states), len(states)),
    ).tocsr()
    return .5 * (result + result.T)


def local_overlap(
    left_modals: list[np.ndarray], right_modals: list[np.ndarray],
    left_state: np.ndarray, right_state: np.ndarray,
    occupations_: np.ndarray,
    one_mode_overlaps: list[np.ndarray] | None = None,
) -> float:
    overlap = np.ones((len(occupations_), len(occupations_)))
    for mode, (left, right) in enumerate(zip(left_modals, right_modals)):
        one = (one_mode_overlaps[mode] if one_mode_overlaps is not None
               else left.T @ right)
        indices = occupations_[:, mode]
        overlap *= one[np.ix_(indices, indices)]
    return float(left_state @ overlap @ right_state)


def local_overlap_matrix(
    left_modals: list[np.ndarray], right_modals: list[np.ndarray],
    left_states: np.ndarray, right_states: np.ndarray,
    occupations_: np.ndarray,
    one_mode_overlaps: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Overlap between two contracted multichannel spaces on a common DVR grid."""
    overlap = np.ones((len(occupations_), len(occupations_)))
    for mode, (left, right) in enumerate(zip(left_modals, right_modals)):
        one = (one_mode_overlaps[mode] if one_mode_overlaps is not None
               else left.T @ right)
        indices = occupations_[:, mode]
        overlap *= one[np.ix_(indices, indices)]
    return left_states.T @ overlap @ right_states


def shifted_sine_modal_overlap(
    left: np.ndarray, right: np.ndarray, halfwidth: float,
    left_center: float, right_center: float,
) -> np.ndarray:
    """Physical overlap of two sine-DVR modal sets with displaced origins."""
    if left.shape[0] != right.shape[0]:
        raise ValueError("shifted sine modals require the same grid resolution")
    if abs(left_center - right_center) < 1e-13:
        return left.T @ right
    lower = max(left_center - halfwidth, right_center - halfwidth)
    upper = min(left_center + halfwidth, right_center + halfwidth)
    if upper <= lower:
        return np.zeros((left.shape[1], right.shape[1]))
    count = left.shape[0]
    indices = np.arange(1, count + 1)
    transform = np.sqrt(2 / (count + 1)) * np.sin(
        np.pi * np.outer(indices, indices) / (count + 1)
    )
    quadrature_x, quadrature_w = leggauss(max(80, 4 * count))
    x = .5 * (upper - lower) * quadrature_x + .5 * (upper + lower)
    weights = .5 * (upper - lower) * quadrature_w
    left_basis = np.sin(
        np.pi * np.outer((x - left_center + halfwidth) / (2 * halfwidth), indices)
    ) / np.sqrt(halfwidth)
    right_basis = np.sin(
        np.pi * np.outer((x - right_center + halfwidth) / (2 * halfwidth), indices)
    ) / np.sqrt(halfwidth)
    left_values = left_basis @ transform.T @ left
    right_values = right_basis @ transform.T @ right
    return left_values.T @ (weights[:, None] * right_values)


def physical_modal_overlaps(
    left_modals: list[np.ndarray], right_modals: list[np.ndarray],
    left_offsets: np.ndarray, right_offsets: np.ndarray,
    widths: tuple[float, ...],
) -> list[np.ndarray]:
    return [
        shifted_sine_modal_overlap(left, right, width, float(offset_left),
                                   float(offset_right))
        for left, right, width, offset_left, offset_right in zip(
            left_modals, right_modals, widths, left_offsets, right_offsets,
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=24)
    parser.add_argument("--maximum-quanta", type=int, default=4)
    parser.add_argument("--external-cap", type=int)
    parser.add_argument("--mode-count", type=int, choices=(3, 6), default=6)
    parser.add_argument("--additional-ts-modes", type=str, default="")
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--transfer-sine", action="store_true")
    parser.add_argument("--sample-q", type=str, default="")
    args = parser.parse_args()
    if args.external_cap is not None and args.external_cap != args.maximum_quanta + 1:
        raise ValueError("external cap must be exactly one quantum above the local CI cap")
    if args.intervals <= max(args.maximum_quanta, args.external_cap or 0) + 1:
        raise ValueError("sine DVR needs more points than retained modal levels")
    if not 1 <= args.channels <= 48:
        raise ValueError("channel count must be between 1 and 48")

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

    path = json.loads((args.reference / "relaxed_qim_1d.json").read_text())["records"]
    path = [row for row in path if row["q"] <= 1.0 + 1e-12]
    sample_q = tuple(float(value) for value in args.sample_q.split(",") if value.strip())
    if sample_q:
        path = [row for row in path if any(abs(row["q"] - value) < 1e-8
                                          for value in sample_q)]
        if len(path) != len(sample_q):
            raise ValueError("every requested q must be present on the saved path")
    qgrid = np.array([row["q"] for row in path])
    saddle = geometry(args.reference / "transfer_ts.xyz")
    minimum = geometry(args.reference / "minimum.xyz")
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
    if any(index <= 0 or index >= 21 for index in additional):
        raise ValueError("additional TS modes must be numbered 2 through 21")
    active = MODE_INDICES[:args.mode_count] + additional
    if len(set(active)) != len(active):
        raise ValueError("each active mode may be included only once")
    modal_signs = c2_modal_signs(saddle, modes)
    if tuple(modal_signs[index] for index in MODE_INDICES) != C2_MODAL_SIGNS:
        raise ValueError("saved six-mode reflection signs disagree with molecular C2")
    retained = max(args.maximum_quanta, args.external_cap or 0) + 1
    states = occupations(len(active), args.maximum_quanta)
    external_states = (
        occupations(len(active), args.external_cap)
        if args.external_cap is not None else None
    )
    if external_states is not None:
        external_states = external_states[
            external_states.sum(axis=1) == args.external_cap
        ]
    if args.channels > len(states):
        raise ValueError("requested channels exceed the finite local VCI space")
    ts_weighted = evaluate(saddle, True)[1] / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    ts_curvature = np.diag(modes.T @ ts_weighted @ modes)
    extra_widths = tuple(
        max(0.35, min(1.2, 5 * np.sqrt(
            KINETIC_CM / (FREQUENCY_FACTOR * np.sqrt(ts_curvature[index]))
        ))) for index in additional
    )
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
    sparse_local = len(states) > 300
    stages = (("all_pairs",) if sparse_local else
              ("independent", "active_pairs", "within_groups", "all_pairs"))
    stage_energy = {name: [] for name in stages}
    stage_vectors = {name: [] for name in stages}
    stage_modals = []
    stage_offsets = []
    channel_levels = []
    channel_vectors = []
    rows = []
    for item in path:
        q = item["q"]
        center = np.asarray(item["xyz_angstrom"])
        electronic, hessian = evaluate(center, True)
        weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
        inactive = [i for i in range(1, 21) if i not in active]
        eigenvalues = np.linalg.eigvalsh(
            modes[:, inactive].T @ weighted @ modes[:, inactive]
        ) if inactive else np.empty(0)
        if len(eigenvalues) and eigenvalues[0] <= 0:
            raise ValueError(f"inactive harmonic block unstable at q={q}")
        residual_zpe = .5 * FREQUENCY_FACTOR * np.sqrt(eigenvalues).sum()

        one_cuts = []
        one_levels = []
        modals = []
        for grid, t, direction in zip(grids, kinetic, displacements):
            potential = np.array([evaluate(center + delta)[0] - electronic
                                  for delta in direction]) * HARTREE_TO_CM
            if min(potential[0], potential[-1]) < potential.min() + 1000:
                raise ValueError(f"one-mode DVR reaches its boundary at q={q}")
            level, vector = eigh(t + np.diag(potential), subset_by_index=(0, retained - 1))
            one_cuts.append(potential)
            one_levels.append(level)
            modals.append(vector)

        base = np.zeros(len(states))
        for mode in range(len(active)):
            base += one_levels[mode][states[:, mode]]
        couplings = {}
        all_hamiltonian = diags(base.copy(), format="csr") if sparse_local else None
        pair_integrals = {} if external_states is not None else None
        pair_min = float("inf")
        pair_max = float("-inf")
        for i, j in pairs:
            potential = np.empty((len(grids[i]), len(grids[j])))
            for a, delta_i in enumerate(displacements[i]):
                for b, delta_j in enumerate(displacements[j]):
                    potential[a, b] = (
                        evaluate(center + delta_i + delta_j)[0] - electronic
                    ) * HARTREE_TO_CM - one_cuts[i][a] - one_cuts[j][b]
            pair_min = min(pair_min, float(potential.min()))
            pair_max = max(pair_max, float(potential.max()))
            integral = np.einsum("xa,xb,xy,yc,yd->abcd",
                                 modals[i], modals[i], potential,
                                 modals[j], modals[j], optimize=True)
            if pair_integrals is not None:
                pair_integrals[i, j] = integral
            if sparse_local:
                all_hamiltonian += pair_sparse_matrix(states, (i, j), integral)
            else:
                couplings[i, j] = pair_matrix(states, (i, j), integral)

        matrices = ({"all_pairs": all_hamiltonian} if sparse_local else
                    {name: np.diag(base.copy()) for name in stages})
        for (i, j), coupling in couplings.items():
            if "active_pairs" in matrices and i < 3 and j < 3:
                matrices["active_pairs"] += coupling
                matrices["within_groups"] += coupling
            elif "within_groups" in matrices and i >= 3 and j >= 3:
                matrices["within_groups"] += coupling
            matrices["all_pairs"] += coupling
        for name in stages:
            count = args.channels if name == "all_pairs" else 1
            if sparse_local:
                level, vector = eigsh(matrices[name], k=count, which="SA", tol=1e-9)
                order = np.argsort(level)
                level, vector = level[order], vector[:, order]
            else:
                level, vector = eigh(matrices[name], subset_by_index=(0, count - 1))
            stage_energy[name].append(float(level[0]))
            stage_vectors[name].append(vector[:, 0])
            if name == "all_pairs":
                channel_levels.append(level)
                channel_vectors.append(vector)
        external_shift = None
        if external_states is not None:
            ground = stage_energy["all_pairs"][-1]
            ground_vector = stage_vectors["all_pairs"][-1]
            diagonal_external = np.zeros(len(external_states))
            for mode in range(len(active)):
                diagonal_external += one_levels[mode][external_states[:, mode]]
            amplitude = np.zeros(len(external_states))
            for (i, j), integral in pair_integrals.items():
                diagonal_external += integral[
                    external_states[:, i], external_states[:, i],
                    external_states[:, j], external_states[:, j],
                ]
                spectators = [k for k in range(len(active)) if k not in (i, j)]
                selected_blocks: dict[tuple[int, ...], list[int]] = {}
                external_blocks: dict[tuple[int, ...], list[int]] = {}
                for index, state in enumerate(states):
                    key = tuple(int(state[k]) for k in spectators)
                    selected_blocks.setdefault(key, []).append(index)
                for index, state in enumerate(external_states):
                    key = tuple(int(state[k]) for k in spectators)
                    external_blocks.setdefault(key, []).append(index)
                for key, pids in selected_blocks.items():
                    qids = external_blocks.get(key)
                    if not qids:
                        continue
                    p = states[pids]
                    qstate = external_states[qids]
                    block = integral[
                        qstate[:, i, None], p[None, :, i],
                        qstate[:, j, None], p[None, :, j],
                    ]
                    amplitude[qids] += block @ ground_vector[pids]
            denominator = ground - diagonal_external
            if np.any(denominator >= 0):
                raise ValueError(f"nonnegative external denominator at q={q}")
            second_order = float(np.sum(amplitude**2 / denominator))
            weights = (amplitude / denominator)**2
            external_shift = {
                "energy_cm": second_order,
                "largest_external_amplitude": float(np.sqrt(weights.max())),
                "total_external_wavefunction_weight": float(weights.sum()),
                "smallest_denominator_magnitude_cm": float(-denominator.max()),
            }
        stage_modals.append(modals)
        stage_offsets.append(np.asarray([
            item["bath_coordinates"][index - 1] for index in active
        ], dtype=float))
        rows.append({"q": float(q), "electronic_hartree": float(electronic),
                     "remaining_harmonic_zpe_cm": float(residual_zpe),
                     "local_energies_cm": {name: stage_energy[name][-1] for name in stages},
                     "pair_potential_range_cm": [pair_min, pair_max],
                     "external_one_more_quantum": external_shift})
        print(f"q={q:.2f} coupled={stage_energy['all_pairs'][-1]:.3f}", flush=True)

    if sample_q:
        output = {
            "method": "sampled local multimode VCI on a two-mode PES expansion",
            "active_ts_modes": [i + 1 for i in active],
            "maximum_total_quanta": args.maximum_quanta,
            "product_basis_size": len(states),
            "rows": rows,
        }
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        return

    results = {}
    qstep = qgrid[1] - qgrid[0]
    qmid = np.r_[qgrid[0], .5 * (qgrid[:-1] + qgrid[1:]), qgrid[-1]]
    electronic_offset = min(row["electronic_hartree"] for row in rows)
    for name in stages:
        overlaps = []
        for index in range(len(qgrid) - 1):
            value = local_overlap(
                stage_modals[index], stage_modals[index + 1],
                stage_vectors[name][index], stage_vectors[name][index + 1], states,
                physical_modal_overlaps(
                    stage_modals[index], stage_modals[index + 1],
                    stage_offsets[index], stage_offsets[index + 1], widths,
                ),
            )
            overlaps.append(abs(value))
        midpoint = 2 * (1 - np.array(overlaps)) / qstep**2
        quantum_metric = PchipInterpolator(
            qmid, np.r_[midpoint[0], midpoint, midpoint[-1]],
        )(qgrid)
        effective = np.array([
            (row["electronic_hartree"] - electronic_offset) * HARTREE_TO_CM
            + row["remaining_harmonic_zpe_cm"] + stage_energy[name][index]
            for index, row in enumerate(rows)
        ])
        adiabatic = solve(qgrid, effective, 1.0, 1200)
        transported = solve(qgrid, effective + KINETIC_CM * quantum_metric, 1.0, 1200)
        results[name] = {
            "neighbor_ground_overlaps": overlaps,
            "diagonal_quantum_metric": quantum_metric.tolist(),
            "adiabatic_splitting_cm": adiabatic["splitting_cm"],
            "transported_splitting_cm": transported["splitting_cm"],
        }
        print(name, results[name]["transported_splitting_cm"], flush=True)
        if name == "all_pairs" and external_states is not None:
            corrected = effective + np.array([
                row["external_one_more_quantum"]["energy_cm"] for row in rows
            ])
            screened = solve(qgrid, corrected, 1.0, 1200)
            results[name]["external_cap_adiabatic_screen_cm"] = screened["splitting_cm"]
            print("external-cap adiabatic screen", screened["splitting_cm"], flush=True)
    reflected_modals = [
        [modal[::-1] if modal_signs[index] < 0 else modal
         for modal, index in zip(point, active)]
        for point in stage_modals
    ]
    reflected_offsets = [
        offsets * np.asarray([modal_signs[index] for index in active])
        for offsets in stage_offsets
    ]
    full_modals = reflected_modals[:0:-1] + stage_modals
    full_offsets = reflected_offsets[:0:-1] + stage_offsets
    full_vectors = channel_vectors[:0:-1] + channel_vectors
    full_levels = channel_levels[:0:-1] + channel_levels
    full_rows = rows[:0:-1] + rows
    full_modals = full_modals[1:-1]
    full_offsets = full_offsets[1:-1]
    full_vectors = full_vectors[1:-1]
    full_levels = full_levels[1:-1]
    full_rows = full_rows[1:-1]
    full_nodes = len(full_rows)
    if args.transfer_sine:
        full_q = np.linspace(-1.0, 1.0, full_nodes + 2)[1:-1]
        transfer_kinetic = one_dimensional_sine_kinetic(full_q, 1.0).toarray()
        modal_overlaps = {
            (i, j): local_overlap_matrix(
                full_modals[i], full_modals[j], full_vectors[i], full_vectors[j], states,
                physical_modal_overlaps(
                    full_modals[i], full_modals[j],
                    full_offsets[i], full_offsets[j], widths,
                ),
            )
            for i in range(full_nodes) for j in range(i + 1, full_nodes)
        }
    else:
        modal_overlaps = {
            (i, i + 1): local_overlap_matrix(
                full_modals[i], full_modals[i + 1],
                full_vectors[i], full_vectors[i + 1], states,
                physical_modal_overlaps(
                    full_modals[i], full_modals[i + 1],
                    full_offsets[i], full_offsets[i + 1], widths,
                ),
            )
            for i in range(full_nodes - 1)
        }
    origin = len(qgrid) - 2
    origin_reflection = local_overlap_matrix(
        stage_modals[0], reflected_modals[0],
        channel_vectors[0], channel_vectors[0], states,
        physical_modal_overlaps(
            stage_modals[0], reflected_modals[0],
            stage_offsets[0], reflected_offsets[0], widths,
        ),
    )
    multichannel = {}
    for count in sorted(set((1, 4, 8, 12, 24, 32, args.channels))):
        if count > args.channels:
            continue
        matrix = np.zeros((full_nodes * count, full_nodes * count))
        kinetic_q = KINETIC_CM / qstep**2
        for node, (row, levels) in enumerate(zip(full_rows, full_levels)):
            block = slice(node * count, (node + 1) * count)
            diagonal_kinetic = (transfer_kinetic[node, node]
                                if args.transfer_sine else 2 * kinetic_q)
            common = ((row["electronic_hartree"] - electronic_offset) * HARTREE_TO_CM
                      + row["remaining_harmonic_zpe_cm"] + diagonal_kinetic)
            matrix[block, block] = np.diag(common + levels[:count])
        for (left, right), overlap in modal_overlaps.items():
            block = slice(left * count, (left + 1) * count)
            next_block = slice(right * count, (right + 1) * count)
            coefficient = (transfer_kinetic[left, right]
                           if args.transfer_sine else -kinetic_q)
            coupling = coefficient * overlap[:count, :count]
            matrix[block, next_block] = coupling
            matrix[next_block, block] = coupling.T
        eigval, eigvec = eigh(matrix, subset_by_index=(0, 3))
        parity = []
        for root in range(2):
            amplitude = eigvec[:, root].reshape(full_nodes, count)
            expectation = sum(2 * float(amplitude[node] @ amplitude[-1-node])
                              for node in range(origin))
            expectation += float(amplitude[origin] @ origin_reflection[:count, :count]
                                 @ amplitude[origin])
            parity.append(expectation)
        multichannel[str(count)] = {
            "splitting_cm": float(eigval[1] - eigval[0]),
            "levels_cm": eigval.tolist(),
            "parity_expectations": parity,
            "transfer_kinetic": "sine DVR" if args.transfer_sine else "second-order finite difference",
        }
        print(f"{count} channels", multichannel[str(count)]["splitting_cm"],
              "parity", parity, flush=True)
    output = {
        "method": "local multimode VCI on a two-mode expansion of the published PES",
        "limitations": "three-mode and higher PES interactions and any inactive planar modes remain omitted dynamically",
        "active_ts_modes": [i + 1 for i in active],
        "active_c2_characters": [modal_signs[i] for i in active],
        "intervals_per_axis": args.intervals,
        "maximum_total_quanta": args.maximum_quanta,
        "external_cap": args.external_cap,
        "product_basis_size": len(states),
        "rows": rows,
        "results": results,
        "multichannel_transfer": multichannel,
        "origin_c2_reflection": origin_reflection.tolist(),
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
