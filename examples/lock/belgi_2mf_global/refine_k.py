#!/usr/bin/env python3
"""Fit the complete BELGI 2-methylfuran data set with RAM K contraction."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_rovib import (
    LAMLevelSelector,
    RAMOneTopParameters,
    assign_lam_reference_states,
    solve_ram_one_top_k_contracted,
    solve_transition_term_values,
)


CM1_TO_MHZ = 29_979.2458
PARAMETER_NAMES = (
    "A",
    "B",
    "C",
    "D_ab",
    "Delta_J",
    "Delta_JK",
    "Delta_K",
    "delta_J",
    "delta_K",
    "V3",
    "V6",
    "rho",
    "k5",
    "Fv",
    "c2",
    "Delta_ab",
    "Lv",
    "Gv",
    "k4",
    "Nv",
    "HK",
)
BASIS_RESPONSE_PARAMETERS = ("V3", "V6", "rho", "k4")


def _rows(path: Path, j_max: int) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if max(int(row["J_upper"]), int(row["J_lower"])) <= j_max
        ]


def _quantum(row: dict[str, str], side: str) -> tuple[int, str, int, int, int]:
    return (
        int(row[f"J_{side}"]),
        "A" if row["symmetry"] == "A" else "E+",
        int(row["vt"]),
        int(row[f"Ka_{side}"]),
        int(row[f"Kc_{side}"]),
    )


def _state_id(row: dict[str, str], side: str) -> str:
    J, symmetry, vt, Ka, Kc = _quantum(row, side)
    return f"J={J};sym={symmetry};vt={vt};Ka={Ka};Kc={Kc}"


def _reference_states(rows: list[dict[str, str]]):
    transitions, anchors, metadata = [], {}, {}
    for row in rows:
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        belgi = float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"])
        transitions.append(
            {
                "lower_id": lower_id,
                "upper_id": upper_id,
                "frequency_MHz": belgi,
                "uncertainty_MHz": 0.001,
            }
        )
        anchors.setdefault(
            lower_id,
            {
                "state_id": lower_id,
                "energy_MHz": float(row["lower_energy_cm-1"]) * CM1_TO_MHZ,
                "uncertainty_MHz": CM1_TO_MHZ * 1.0e-4,
            },
        )
        metadata[lower_id] = _quantum(row, "lower")
        metadata[upper_id] = _quantum(row, "upper")
    network = solve_transition_term_values(transitions, anchors.values())
    selectors = tuple(
        LAMLevelSelector(
            J=quantum[0],
            lam_symmetry=quantum[1],
            torsional_state=quantum[2],
            Ka=quantum[3],
            Kc=quantum[4],
            state_id=state_id,
            reference_energy_MHz=network.energies_MHz[state_id],
        )
        for state_id, quantum in sorted(metadata.items())
    )
    return selectors, network


def _starting_parameters(reference: dict, start_report: Path | None):
    source = "published BELGI Table S1"
    values = reference["parameters"]
    if start_report is not None:
        if start_report.suffix == ".gz":
            with gzip.open(start_report, "rt", encoding="utf-8") as stream:
                report = json.load(stream)
        else:
            report = json.loads(start_report.read_text(encoding="utf-8"))
        values = report.get("fitted_ram_parameters_cm-1", report.get("parameters", values))
        source = str(start_report)
    return RAMOneTopParameters.from_cm1(**values), source


def _parameter_scales(parameters: RAMOneTopParameters) -> np.ndarray:
    fixed_MHz = {
        "A": 0.05,
        "B": 0.05,
        "C": 0.05,
        "D_ab": 0.2,
        "V3": 1.0,
        "V6": 1.0,
        "rho": 1.0e-6,
        "k5": 0.2,
        "Fv": 0.2,
        "c2": 0.05,
        "Nv": 0.2,
    }
    scales = []
    for name in PARAMETER_NAMES:
        value = float(getattr(parameters, name))
        if name == "rho":
            scales.append(fixed_MHz[name])
        elif name in fixed_MHz:
            scales.append(fixed_MHz[name])
        else:
            scales.append(max(abs(value) * (0.2 if name == "HK" else 0.1), 1.0e-12))
    return np.asarray(scales)


def _displaced(
    parameters: RAMOneTopParameters, scales: np.ndarray, coordinates: np.ndarray
) -> RAMOneTopParameters:
    changes = {
        name: float(getattr(parameters, name)) + float(scales[index] * coordinates[index])
        for index, name in enumerate(PARAMETER_NAMES)
    }
    return replace(parameters, **changes)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values)))


def _robust_weights(residual: np.ndarray, loss: str) -> np.ndarray:
    if loss == "linear":
        return np.ones_like(residual)
    absolute = np.abs(residual)
    if loss == "soft_l1":
        return np.power(1.0 + residual * residual, -0.25)
    return np.where(absolute <= 1.0, 1.0, 1.0 / np.sqrt(absolute))


def _robust_objective(residual: np.ndarray, loss: str) -> float:
    square = residual * residual
    if loss == "linear":
        values = square
    elif loss == "soft_l1":
        values = 2.0 * (np.sqrt(1.0 + square) - 1.0)
    else:
        absolute = np.abs(residual)
        values = np.where(absolute <= 1.0, square, 2.0 * absolute - 1.0)
    return float(np.mean(values))


def _transition_refined_assignments(
    solution,
    rows: list[dict[str, str]],
    selectors: tuple[LAMLevelSelector, ...],
    initial_indices: dict[str, int],
    target_frequencies: np.ndarray,
    *,
    sweeps: int = 12,
    energy_window_MHz: float = 1000.0,
):
    indices = dict(initial_indices)
    selector_by_id = {item.state_id: item for item in selectors}
    incidents: dict[str, list[tuple[int, bool, str]]] = {}
    for row_index, row in enumerate(rows):
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        incidents.setdefault(lower_id, []).append((row_index, False, upper_id))
        incidents.setdefault(upper_id, []).append((row_index, True, lower_id))
    groups: dict[tuple[int, str, int], list[str]] = {}
    for state_id, selector in selector_by_id.items():
        groups.setdefault(
            (selector.J, selector.lam_symmetry or "", selector.torsional_state), []
        ).append(state_id or "")

    def transition_rms() -> float:
        residuals = []
        for row_index, row in enumerate(rows):
            lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
            lower = solution.blocks[int(row["J_lower"])].energies_MHz[indices[lower_id]]
            upper = solution.blocks[int(row["J_upper"])].energies_MHz[indices[upper_id]]
            residuals.append(upper - lower - target_frequencies[row_index])
        return _rms(np.asarray(residuals))

    best_rms = transition_rms()
    best_indices = dict(indices)
    stalled = 0
    ordered_groups = sorted(groups.items())
    for sweep in range(sweeps):
        changed = 0
        group_iterator = ordered_groups if sweep % 2 == 0 else reversed(ordered_groups)
        for (J, symmetry, torsional_state), state_ids in group_iterator:
            block = solution.blocks[J]
            target_energies = np.asarray(
                [selector_by_id[state_id].reference_energy_MHz for state_id in state_ids]
            )
            candidates = [
                level
                for level in block.levels
                if level.lam_symmetry == symmetry
                and level.torsional_state == torsional_state
                and np.min(np.abs(target_energies - level.energy_MHz)) <= energy_window_MHz
            ]
            assigned_candidates = {indices[state_id] for state_id in state_ids}
            candidates.extend(
                block.levels[index]
                for index in assigned_candidates
                if all(level.index != index for level in candidates)
            )
            candidates.sort(key=lambda level: level.energy_MHz)
            if len(candidates) < len(state_ids):
                candidates = [
                    level
                    for level in block.levels
                    if level.lam_symmetry == symmetry and level.torsional_state == torsional_state
                ]
            costs = np.empty((len(state_ids), len(candidates)))
            for state_row, state_id in enumerate(state_ids):
                selector = selector_by_id[state_id]
                for candidate_column, candidate in enumerate(candidates):
                    square_sum = 0.0
                    for line_index, is_upper, other_id in incidents[state_id]:
                        other_selector = selector_by_id[other_id]
                        other_energy = solution.blocks[other_selector.J].energies_MHz[
                            indices[other_id]
                        ]
                        calculated = (
                            candidate.energy_MHz - other_energy
                            if is_upper
                            else other_energy - candidate.energy_MHz
                        )
                        square_sum += (calculated - target_frequencies[line_index]) ** 2
                    energy_prior = candidate.energy_MHz - float(selector.reference_energy_MHz)
                    costs[state_row, candidate_column] = (
                        square_sum / len(incidents[state_id]) + 1.0e-6 * energy_prior**2
                    )
            state_rows, candidate_columns = linear_sum_assignment(costs)
            for state_row, candidate_column in zip(state_rows, candidate_columns, strict=True):
                state_id = state_ids[int(state_row)]
                new_index = candidates[int(candidate_column)].index
                changed += new_index != indices[state_id]
                indices[state_id] = new_index
        current_rms = transition_rms()
        if current_rms < best_rms - 1.0e-9:
            best_rms = current_rms
            best_indices = dict(indices)
            stalled = 0
        else:
            indices = dict(best_indices)
            stalled += 1
        if changed == 0 or stalled >= 2:
            break

    # Follow complete asymmetric-top ladders through high-J avoided crossings.
    # A block-local update can become trapped when every member of a ladder
    # must move to the adjacent eigenvalue at the same time.  Dynamic
    # programming treats the within-ladder transition frequencies jointly.
    ladders: dict[tuple[str, int, int, int], list[str]] = {}
    for state_id, selector in selector_by_id.items():
        if selector.Ka is None or selector.Kc is None:
            continue
        branch = selector.J - selector.Ka - selector.Kc
        ladders.setdefault(
            (
                selector.lam_symmetry or "",
                selector.torsional_state,
                selector.Ka,
                branch,
            ),
            [],
        ).append(state_id or "")
    line_by_pair: dict[frozenset[str], list[int]] = {}
    for line_index, row in enumerate(rows):
        pair = frozenset((_state_id(row, "lower"), _state_id(row, "upper")))
        line_by_pair.setdefault(pair, []).append(line_index)

    for _ladder_sweep in range(4):
        changed = 0
        ordered_ladders = sorted(
            ladders.values(),
            key=lambda state_ids: (
                -len(state_ids),
                min(selector_by_id[item].J for item in state_ids),
            ),
        )
        for state_ids in ordered_ladders:
            state_ids = sorted(state_ids, key=lambda item: selector_by_id[item].J)
            if len(state_ids) < 2:
                continue
            candidate_levels = []
            for state_id in state_ids:
                selector = selector_by_id[state_id]
                block = solution.blocks[selector.J]
                occupied = {
                    index
                    for other_id, index in indices.items()
                    if other_id not in state_ids
                    and selector_by_id[other_id].J == selector.J
                    and selector_by_id[other_id].lam_symmetry == selector.lam_symmetry
                    and selector_by_id[other_id].torsional_state == selector.torsional_state
                }
                candidates = [
                    level
                    for level in block.levels
                    if level.lam_symmetry == selector.lam_symmetry
                    and level.torsional_state == selector.torsional_state
                    and level.index not in occupied
                    and abs(level.energy_MHz - float(selector.reference_energy_MHz))
                    <= energy_window_MHz
                ]
                current_index = indices[state_id]
                if all(level.index != current_index for level in candidates):
                    candidates.append(block.levels[current_index])
                candidates.sort(key=lambda level: level.energy_MHz)
                candidate_levels.append(candidates)
            if any(not candidates for candidates in candidate_levels):
                continue

            unary = []
            for state_id, candidates in zip(state_ids, candidate_levels, strict=True):
                selector = selector_by_id[state_id]
                values = np.zeros(len(candidates))
                for candidate_index, candidate in enumerate(candidates):
                    energy_prior = candidate.energy_MHz - float(selector.reference_energy_MHz)
                    values[candidate_index] = 1.0e-6 * energy_prior**2
                    for line_index, is_upper, other_id in incidents[state_id]:
                        if other_id in state_ids:
                            continue
                        other_selector = selector_by_id[other_id]
                        other_energy = solution.blocks[other_selector.J].energies_MHz[
                            indices[other_id]
                        ]
                        calculated = (
                            candidate.energy_MHz - other_energy
                            if is_upper
                            else other_energy - candidate.energy_MHz
                        )
                        values[candidate_index] += (
                            calculated - target_frequencies[line_index]
                        ) ** 2
                unary.append(values)

            dynamic = unary[0].copy()
            backpointers = []
            for position in range(1, len(state_ids)):
                left_id, right_id = state_ids[position - 1], state_ids[position]
                pair_lines = line_by_pair.get(frozenset((left_id, right_id)), ())
                pair_cost = np.zeros(
                    (len(candidate_levels[position - 1]), len(candidate_levels[position]))
                )
                for left_index, left_level in enumerate(candidate_levels[position - 1]):
                    for right_index, right_level in enumerate(candidate_levels[position]):
                        for line_index in pair_lines:
                            row = rows[line_index]
                            if _state_id(row, "upper") == right_id:
                                calculated = right_level.energy_MHz - left_level.energy_MHz
                            else:
                                calculated = left_level.energy_MHz - right_level.energy_MHz
                            pair_cost[left_index, right_index] += (
                                calculated - target_frequencies[line_index]
                            ) ** 2
                total = dynamic[:, None] + pair_cost
                parents = np.argmin(total, axis=0)
                dynamic = unary[position] + total[parents, np.arange(total.shape[1])]
                backpointers.append(parents)
            selected = [int(np.argmin(dynamic))]
            for parents in reversed(backpointers):
                selected.append(int(parents[selected[-1]]))
            selected.reverse()
            for state_id, candidates, candidate_index in zip(
                state_ids, candidate_levels, selected, strict=True
            ):
                new_index = candidates[candidate_index].index
                changed += new_index != indices[state_id]
                indices[state_id] = new_index
        current_rms = transition_rms()
        if current_rms < best_rms - 1.0e-9:
            best_rms = current_rms
            best_indices = dict(indices)
        else:
            indices = dict(best_indices)
            break
        if changed == 0:
            break

    def local_cost(line_indices: set[int]) -> float:
        value = 0.0
        for line_index in line_indices:
            row = rows[line_index]
            lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
            lower_selector, upper_selector = selector_by_id[lower_id], selector_by_id[upper_id]
            lower = solution.blocks[lower_selector.J].energies_MHz[indices[lower_id]]
            upper = solution.blocks[upper_selector.J].energies_MHz[indices[upper_id]]
            value += (upper - lower - target_frequencies[line_index]) ** 2
        return value

    # Two adjacent asymmetric-top ladders can exchange physical identity at an
    # avoided crossing.  Test every possible common-J crossover and swap the
    # complete tails together.  This preserves continuity on both sides and
    # avoids the local minimum produced by changing only one state at a time.
    ladder_items = sorted(ladders.items())
    for _tail_sweep in range(3):
        changed = 0
        for left_position, (left_key, left_states) in enumerate(ladder_items):
            for right_key, right_states in ladder_items[left_position + 1 :]:
                if left_key[:2] != right_key[:2] or abs(left_key[3] - right_key[3]) > 1:
                    continue
                if abs(left_key[2] - right_key[2]) > 2:
                    continue
                left_by_J = {selector_by_id[item].J: item for item in left_states}
                right_by_J = {selector_by_id[item].J: item for item in right_states}
                common_J = sorted(set(left_by_J) & set(right_by_J))
                if len(common_J) < 2:
                    continue
                affected = {
                    incident[0]
                    for item in (*left_states, *right_states)
                    for incident in incidents[item]
                }
                baseline = local_cost(affected)
                best_cost, best_start = baseline, None
                for start in common_J:
                    for J in common_J:
                        if J < start:
                            continue
                        left_id, right_id = left_by_J[J], right_by_J[J]
                        indices[left_id], indices[right_id] = indices[right_id], indices[left_id]
                    candidate = local_cost(affected)
                    for J in common_J:
                        if J < start:
                            continue
                        left_id, right_id = left_by_J[J], right_by_J[J]
                        indices[left_id], indices[right_id] = indices[right_id], indices[left_id]
                    if candidate < best_cost:
                        best_cost, best_start = candidate, start
                if best_start is not None and best_cost + 1.0e-12 < baseline:
                    for J in common_J:
                        if J < best_start:
                            continue
                        left_id, right_id = left_by_J[J], right_by_J[J]
                        indices[left_id], indices[right_id] = indices[right_id], indices[left_id]
                    changed += 1
        current_rms = transition_rms()
        if current_rms < best_rms - 1.0e-12:
            best_rms = current_rms
            best_indices = dict(indices)
        else:
            indices = dict(best_indices)
            break
        if changed == 0:
            break

    # Resolve the last near-degenerate avoided crossings by testing pairwise
    # state swaps inside each exact (J, symmetry, vt) block.  No molecule-
    # specific state or source-line list is used.

    for _swap_sweep in range(4):
        changed = 0
        for (_J, _symmetry, _torsional_state), state_ids in ordered_groups:
            ordered = sorted(state_ids)
            for left_position, left_id in enumerate(ordered):
                left_selector = selector_by_id[left_id]
                if left_selector.Ka is None:
                    continue
                for right_id in ordered[left_position + 1 :]:
                    right_selector = selector_by_id[right_id]
                    if right_selector.Ka is None or abs(left_selector.Ka - right_selector.Ka) > 2:
                        continue
                    left_index, right_index = indices[left_id], indices[right_id]
                    block = solution.blocks[left_selector.J]
                    if abs(
                        block.energies_MHz[left_index] - block.energies_MHz[right_index]
                    ) > energy_window_MHz:
                        continue
                    affected = {
                        item[0] for item in incidents[left_id]
                    } | {item[0] for item in incidents[right_id]}
                    before = local_cost(affected)
                    indices[left_id], indices[right_id] = right_index, left_index
                    after = local_cost(affected)
                    if after + 1.0e-12 < before:
                        changed += 1
                    else:
                        indices[left_id], indices[right_id] = left_index, right_index
        current_rms = transition_rms()
        if current_rms < best_rms - 1.0e-12:
            best_rms = current_rms
            best_indices = dict(indices)
        else:
            indices = dict(best_indices)
            break
        if changed == 0:
            break

    diagnostics = []
    for state_id, selector in sorted(selector_by_id.items()):
        index = indices[state_id]
        level = solution.blocks[selector.J].levels[index]
        diagnostics.append(
            {
                "state_id": state_id,
                "J": selector.J,
                "lam_symmetry": selector.lam_symmetry,
                "torsional_state": selector.torsional_state,
                "reference_index": index,
                "target_energy_MHz": selector.reference_energy_MHz,
                "assigned_energy_MHz": level.energy_MHz,
                "energy_mismatch_MHz": level.energy_MHz - float(selector.reference_energy_MHz),
                "Ka": level.Ka,
                "Kc": level.Kc,
            }
        )
    return indices, tuple(diagnostics), best_rms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--j-max", type=int, default=70)
    parser.add_argument("--k-truncation", type=int, default=10)
    parser.add_argument("--torsional-states-per-symmetry", type=int, default=9)
    parser.add_argument("--retained-torsional-manifolds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--rank-rcond", type=float, default=1.0e-10)
    parser.add_argument("--step-prior-sigma", type=float, default=5.0)
    parser.add_argument("--scaled-bound", type=float, default=5.0)
    parser.add_argument("--trust-radius", type=float, default=1.0)
    parser.add_argument("--loss", choices=("linear", "soft_l1", "huber"), default="linear")
    parser.add_argument("--basis-response-step", type=float, default=0.02)
    parser.add_argument(
        "--jacobian-refresh-interval",
        type=int,
        default=1,
        help="reuse the last full Jacobian for this many accepted fit iterations",
    )
    parser.add_argument(
        "--jacobian-update",
        choices=("frozen", "broyden"),
        default="broyden",
        help="update a reused Jacobian from accepted nonlinear steps",
    )
    parser.add_argument("--jacobian-refresh-min-ratio", type=float, default=0.25)
    parser.add_argument("--jacobian-refresh-max-ratio", type=float, default=2.0)
    parser.add_argument(
        "--parity-rms-target-khz",
        type=float,
        default=0.5,
        help="BELGI parity threshold set by the precision of the published line table",
    )
    parser.add_argument("--target", choices=("observed", "belgi"), default="observed")
    parser.add_argument(
        "--jacobian",
        choices=("analytic", "hybrid", "hellmann-feynman"),
        default="analytic",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start-report", type=Path)
    args = parser.parse_args()
    if min(args.j_max, args.k_truncation, args.torsional_states_per_symmetry) < 1:
        raise ValueError("J, Fourier, and torsional contraction sizes must be positive")
    if (
        args.workers < 1
        or args.max_iterations < 1
        or args.step_prior_sigma <= 0.0
        or args.scaled_bound <= 0.0
        or args.trust_radius <= 0.0
        or args.basis_response_step <= 0.0
        or args.jacobian_refresh_interval < 1
        or args.parity_rms_target_khz <= 0.0
        or args.jacobian_refresh_min_ratio <= 0.0
        or args.jacobian_refresh_max_ratio <= args.jacobian_refresh_min_ratio
    ):
        raise ValueError("worker and iteration controls must be positive")

    directory = Path(__file__).resolve().parent
    repository = directory.parents[2]
    reference = json.loads((directory / "belgi_s1.json").read_text(encoding="utf-8"))
    default_start = repository / "docs/reports/lock_belgi_2mf_refit_20261015.json"
    start_report = args.start_report
    if start_report is None and default_start.exists():
        start_report = default_start
    starting, starting_source = _starting_parameters(reference, start_report)
    scales = _parameter_scales(starting)
    rows = _rows(directory / "lines.csv.gz", args.j_max)
    if len(rows) != reference["fit"]["total_line_count"]:
        raise ValueError(
            f"J<={args.j_max} selects {len(rows)} lines; the complete fit requires "
            f"{reference['fit']['total_line_count']}"
        )
    selectors, network = _reference_states(rows)
    j_values = tuple(range(args.j_max + 1))
    retained_levels = args.retained_torsional_manifolds * (2 * args.j_max + 1)
    observed = np.asarray([float(row["observed_MHz"]) for row in rows])
    belgi = np.asarray(
        [float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"]) for row in rows]
    )
    fit_target = observed if args.target == "observed" else belgi
    sigma = np.asarray(
        [reference["fit"][f"vt{row['vt']}_standard_deviation_kHz"] / 1000.0 for row in rows]
    )
    lower_ids = tuple(_state_id(row, "lower") for row in rows)
    upper_ids = tuple(_state_id(row, "upper") for row in rows)
    lower_J = np.asarray([int(row["J_lower"]) for row in rows])
    upper_J = np.asarray([int(row["J_upper"]) for row in rows])
    evaluations = 0

    def predict(
        coordinates: np.ndarray,
        *,
        derivatives: bool,
        fixed_indices: dict[str, int] | None = None,
    ):
        nonlocal evaluations
        parameters = _displaced(starting, scales, coordinates)
        solution = solve_ram_one_top_k_contracted(
            parameters,
            j_values=j_values,
            k_truncation=args.k_truncation,
            torsional_states_per_symmetry=args.torsional_states_per_symmetry,
            levels_per_symmetry=retained_levels,
            workers=args.workers,
            compute_parameter_derivatives=derivatives,
            parameter_derivative_names=PARAMETER_NAMES,
            contracted_basis_response=args.jacobian == "analytic",
        )
        if fixed_indices is None:
            resolved, assignments = assign_lam_reference_states(solution, selectors)
            indices = {item.state_id: item.reference_index for item in resolved}
            indices, assignments, assignment_rms = _transition_refined_assignments(
                solution, rows, selectors, indices, belgi
            )
        else:
            indices = fixed_indices
            assignments = ()
            assignment_rms = math.nan
        values = np.fromiter(
            (
                solution.blocks[int(Ju)].energies_MHz[indices[upper_id]]
                - solution.blocks[int(Jl)].energies_MHz[indices[lower_id]]
                for Jl, Ju, lower_id, upper_id in zip(
                    lower_J, upper_J, lower_ids, upper_ids, strict=True
                )
            ),
            dtype=float,
            count=len(rows),
        )
        evaluations += 1
        return (
            values,
            assignments,
            solution.hermiticity_error_MHz,
            solution,
            indices,
            assignment_rms,
        )

    coordinates = np.zeros(len(PARAMETER_NAMES))
    prior_checkpoint_history: list[dict] = []
    completed_iterations_before = 0
    if args.resume:
        if args.checkpoint is None or not args.checkpoint.exists():
            raise ValueError("--resume requires an existing --checkpoint")
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if checkpoint.get("parameter_names") != list(PARAMETER_NAMES):
            raise ValueError("RAM checkpoint parameter order does not match this fit")
        if checkpoint.get("starting_source") != starting_source:
            raise ValueError("RAM checkpoint was generated from a different starting source")
        coordinates = np.asarray(checkpoint["scaled_coordinates"], dtype=float)
        if coordinates.shape != (len(PARAMETER_NAMES),):
            raise ValueError("RAM checkpoint has an invalid coordinate vector")
        prior_checkpoint_history = list(checkpoint.get("history", []))
        completed_iterations_before = int(checkpoint.get("completed_iterations", 0))
    trust_radius = float(args.trust_radius)
    started = time.perf_counter()
    (
        predictions,
        assignments,
        hermiticity,
        solution,
        state_indices,
        _assignment_rms,
    ) = predict(coordinates, derivatives=True)
    history = []
    final_jacobian = None
    cached_jacobian = None
    force_jacobian_refresh = False
    attempted_dampings = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)
    for iteration in range(args.max_iterations):
        refresh_jacobian = (
            cached_jacobian is None
            or force_jacobian_refresh
            or iteration % args.jacobian_refresh_interval == 0
        )
        force_jacobian_refresh = False
        if refresh_jacobian:
            if not solution.blocks[0].parameter_derivatives_MHz:
                (
                    predictions,
                    assignments,
                    hermiticity,
                    solution,
                    state_indices,
                    _assignment_rms,
                ) = predict(coordinates, derivatives=True)
        residual = predictions - fit_target
        print(
            f"iteration {iteration}: target={args.target}, RMS={_rms(residual):.6f} MHz; "
            f"{'assembling' if refresh_jacobian else 'reusing'} 21-column "
            f"{args.jacobian} Jacobian",
            flush=True,
        )

        if refresh_jacobian:
            jacobian = np.empty((len(rows), len(PARAMETER_NAMES)))
            for index, name in enumerate(PARAMETER_NAMES):
                jacobian[:, index] = scales[index] * np.fromiter(
                    (
                        solution.blocks[int(Ju)].parameter_derivatives_MHz[name][
                            state_indices[upper_id]
                        ]
                        - solution.blocks[int(Jl)].parameter_derivatives_MHz[name][
                            state_indices[lower_id]
                        ]
                        for Jl, Ju, lower_id, upper_id in zip(
                            lower_J, upper_J, lower_ids, upper_ids, strict=True
                        )
                    ),
                    dtype=float,
                    count=len(rows),
                )
            if args.jacobian == "hybrid":
                for name in BASIS_RESPONSE_PARAMETERS:
                    index = PARAMETER_NAMES.index(name)
                    plus = coordinates.copy()
                    minus = coordinates.copy()
                    plus[index] += args.basis_response_step
                    minus[index] -= args.basis_response_step
                    plus_values = predict(plus, derivatives=False, fixed_indices=state_indices)[0]
                    minus_values = predict(minus, derivatives=False, fixed_indices=state_indices)[0]
                    jacobian[:, index] = (plus_values - minus_values) / (
                        2.0 * args.basis_response_step
                    )
            cached_jacobian = jacobian.copy()
        else:
            jacobian = cached_jacobian
        normalized_residual = residual / sigma
        robust_weights = _robust_weights(normalized_residual, args.loss)
        weighted_jacobian = robust_weights[:, None] * jacobian / sigma[:, None]
        weighted_residual = robust_weights * normalized_residual
        singular = np.linalg.svd(weighted_jacobian, compute_uv=False)
        rank = int(np.count_nonzero(singular > singular[0] * args.rank_rcond))
        final_jacobian = jacobian
        if (
            args.target == "belgi"
            and _rms(residual) <= args.parity_rms_target_khz / 1000.0
        ):
            print(
                f"iteration {iteration}: BELGI parity target already satisfied; "
                "no parameter step required",
                flush=True,
            )
            break
        augmented_jacobian = np.vstack(
            (
                weighted_jacobian,
                np.eye(len(PARAMETER_NAMES)) / args.step_prior_sigma,
            )
        )
        augmented_target = np.concatenate((-weighted_residual, np.zeros(len(PARAMETER_NAMES))))
        step = np.linalg.lstsq(
            augmented_jacobian,
            augmented_target,
            rcond=args.rank_rcond,
        )[0]
        maximum_step = float(np.max(np.abs(step)))
        if maximum_step > trust_radius:
            step *= trust_radius / maximum_step
        previous_rms = _rms(residual)
        previous_objective = _robust_objective(normalized_residual, args.loss)
        previous_coordinates = coordinates.copy()
        previous_predictions = predictions.copy()
        accepted = False
        reduction_ratio = None
        jacobian_update_applied = False
        for damping in attempted_dampings:
            candidate = np.clip(
                coordinates + damping * step,
                -args.scaled_bound,
                args.scaled_bound,
            )
            (
                candidate_predictions,
                candidate_assignments,
                candidate_error,
                candidate_solution,
                candidate_indices,
                _candidate_assignment_rms,
            ) = predict(candidate, derivatives=False, fixed_indices=state_indices)
            candidate_residual = candidate_predictions - fit_target
            candidate_objective = _robust_objective(candidate_residual / sigma, args.loss)
            if candidate_objective < previous_objective:
                coordinates = candidate
                predictions = candidate_predictions
                if candidate_assignments:
                    assignments = candidate_assignments
                hermiticity = candidate_error
                solution = candidate_solution
                state_indices = candidate_indices
                accepted = True
                break
        if accepted:
            accepted_step = coordinates - previous_coordinates
            predicted_residual = residual + jacobian @ accepted_step
            predicted_objective = _robust_objective(predicted_residual / sigma, args.loss)
            predicted_reduction = previous_objective - predicted_objective
            actual_reduction = previous_objective - candidate_objective
            if predicted_reduction > 0.0:
                reduction_ratio = actual_reduction / predicted_reduction
            step_norm_squared = float(accepted_step @ accepted_step)
            if args.jacobian_update == "broyden" and step_norm_squared > 1.0e-20:
                prediction_change = predictions - previous_predictions
                cached_jacobian = cached_jacobian + np.outer(
                    prediction_change - cached_jacobian @ accepted_step,
                    accepted_step,
                ) / step_norm_squared
                jacobian_update_applied = True
            force_jacobian_refresh = (
                reduction_ratio is None
                or reduction_ratio < args.jacobian_refresh_min_ratio
                or reduction_ratio > args.jacobian_refresh_max_ratio
            )
        else:
            predicted_objective = previous_objective
            force_jacobian_refresh = True
        if accepted and reduction_ratio is not None and reduction_ratio >= 0.75 and damping >= 0.5:
            trust_radius = min(args.scaled_bound, trust_radius * 1.5)
        elif accepted and reduction_ratio is not None and reduction_ratio >= 0.25:
            trust_radius = trust_radius
        else:
            trust_radius = max(1.0e-3, trust_radius * 0.5)
        history.append(
            {
                "iteration": iteration,
                "rms_before_MHz": previous_rms,
                "rms_after_MHz": _rms(predictions - fit_target),
                "objective_before": previous_objective,
                "objective_after": _robust_objective(
                    (predictions - fit_target) / sigma, args.loss
                ),
                "weighted_jacobian_rank": rank,
                "jacobian_refreshed": refresh_jacobian,
                "jacobian_update": args.jacobian_update,
                "jacobian_update_applied": jacobian_update_applied,
                "predicted_objective_after": predicted_objective,
                "actual_to_predicted_reduction_ratio": reduction_ratio,
                "force_jacobian_refresh_next": force_jacobian_refresh,
                "largest_scaled_step": maximum_step,
                "accepted_damping": damping if accepted else None,
                "minimum_attempted_damping": attempted_dampings[-1],
                "trust_radius_after": trust_radius,
                "singular_values": singular.tolist(),
            }
        )
        final_jacobian = cached_jacobian
        print(
            f"iteration {iteration}: accepted={accepted}, "
            f"target RMS={_rms(predictions - fit_target):.6f} MHz, "
            f"observed RMS={_rms(predictions - observed):.6f} MHz, rank={rank}/21",
            flush=True,
        )
        if args.checkpoint is not None:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            args.checkpoint.write_text(
                json.dumps(
                    {
                        "schema": "matrix.lock.ram_k_fit_checkpoint.v1",
                        "starting_source": starting_source,
                        "parameter_names": list(PARAMETER_NAMES),
                        "scaled_coordinates": coordinates.tolist(),
                        "fit_target": args.target,
                        "jacobian": args.jacobian,
                        "jacobian_refresh_interval": args.jacobian_refresh_interval,
                        "jacobian_update": args.jacobian_update,
                        "jacobian_refresh_ratio_bounds": [
                            args.jacobian_refresh_min_ratio,
                            args.jacobian_refresh_max_ratio,
                        ],
                        "loss": args.loss,
                        "completed_iterations": completed_iterations_before + iteration + 1,
                        "target_rms_MHz": _rms(predictions - fit_target),
                        "history": prior_checkpoint_history + history,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        if (
            not accepted
            or _rms(predictions - fit_target) <= 1.0e-6
            or (
                args.target == "belgi"
                and _rms(predictions - fit_target)
                <= args.parity_rms_target_khz / 1000.0
            )
        ):
            break

    if final_jacobian is None:
        raise RuntimeError("RAM fit did not construct a Jacobian")
    fitted = _displaced(starting, scales, coordinates)
    residual = predictions - observed
    target_residual = predictions - fit_target
    inlier_mask = np.abs(residual) <= 1.0
    weighted_jacobian = final_jacobian / sigma[:, None]
    covariance_scaled = np.linalg.pinv(
        weighted_jacobian.T @ weighted_jacobian, rcond=args.rank_rcond
    )
    errors = np.sqrt(np.maximum(np.diag(covariance_scaled), 0.0)) * scales
    singular = np.linalg.svd(weighted_jacobian, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * args.rank_rcond))
    elapsed = time.perf_counter() - started
    parameter_records = []
    for index, name in enumerate(PARAMETER_NAMES):
        is_dimensionless = name == "rho"
        conversion = 1.0 if is_dimensionless else CM1_TO_MHZ
        parameter_records.append(
            {
                "name": name,
                "value": float(getattr(fitted, name) / conversion),
                "units": "dimensionless" if is_dimensionless else "cm-1",
                "standard_error": float(errors[index] / conversion),
                "scaled_displacement": float(coordinates[index]),
            }
        )
    comparisons = [
        {
            "source_line": int(row["source_line"]),
            "observed_MHz": float(row["observed_MHz"]),
            "belgi_MHz": float(belgi[index]),
            "calculated_MHz": float(predictions[index]),
            "calculated_minus_observed_MHz": float(residual[index]),
        }
        for index, row in enumerate(rows)
    ]
    payload = {
        "schema": "matrix.lock.ram_k_global_fit.v1",
        "molecule": reference["molecule"],
        "source": reference["source"],
        "configuration": {
            "j_max": args.j_max,
            "line_count": len(rows),
            "k_truncation": args.k_truncation,
            "torsional_states_per_symmetry": args.torsional_states_per_symmetry,
            "retained_levels_per_symmetry": retained_levels,
            "workers_requested": args.workers,
            "block_workers": args.workers,
            "native_acceleration": solution.native_acceleration,
            "maximum_iterations": args.max_iterations,
            "loss": args.loss,
            "scaled_bound": args.scaled_bound,
            "initial_trust_radius": args.trust_radius,
            "fit_target": args.target,
            "jacobian": args.jacobian,
            "basis_response_parameters": (
                list(BASIS_RESPONSE_PARAMETERS) if args.jacobian == "hybrid" else []
            ),
            "basis_response_scheme": (
                "analytic retained-discarded eigenvector response"
                if args.jacobian == "analytic"
                else "central finite difference"
            ),
            "basis_response_step": args.basis_response_step,
            "jacobian_refresh_interval": args.jacobian_refresh_interval,
            "jacobian_update": args.jacobian_update,
            "jacobian_refresh_ratio_bounds": [
                args.jacobian_refresh_min_ratio,
                args.jacobian_refresh_max_ratio,
            ],
            "parity_rms_target_kHz": args.parity_rms_target_khz,
            "minimum_line_search_damping": attempted_dampings[-1],
            "rank_rcond": args.rank_rcond,
            "step_prior_sigma": args.step_prior_sigma,
            "starting_source": starting_source,
            "elapsed_seconds": elapsed,
            "hamiltonian_evaluations": evaluations,
        },
        "metrics": {
            "rms_residual_MHz": _rms(residual),
            "target_rms_residual_MHz": _rms(target_residual),
            "maximum_absolute_residual_MHz": float(np.max(np.abs(residual))),
            "median_absolute_residual_MHz": float(np.median(np.abs(residual))),
            "residuals_above_1_MHz": int(np.count_nonzero(~inlier_mask)),
            "residuals_above_1_MHz_source_lines": [
                int(rows[index]["source_line"]) for index in np.flatnonzero(~inlier_mask)
            ],
            "rms_excluding_residuals_above_1_MHz": _rms(residual[inlier_mask]),
            "weighted_rms": _rms(residual / sigma),
            "chi_square": float(np.sum((residual / sigma) ** 2)),
            "rank": rank,
            "parameter_count": len(PARAMETER_NAMES),
            "belgi_rms_residual_MHz": _rms(belgi - observed),
            "lock_minus_belgi_rms_MHz": _rms(predictions - belgi),
            "hermiticity_error_MHz": hermiticity,
            "term_network_transition_rms_MHz": _rms(np.asarray(network.transition_residuals_MHz)),
            "assignment_lock_minus_belgi_rms_MHz": _rms(predictions - belgi),
        },
        "acceptance": {
            "all_lines_fitted": len(rows) == reference["fit"]["total_line_count"],
            "reaches_J70": args.j_max == 70,
            "full_numerical_rank": rank == len(PARAMETER_NAMES),
            "matches_published_fit_quality": _rms(residual) <= _rms(belgi - observed) + 1.0e-6,
            "below_reported_108_8_kHz": _rms(residual)
            <= reference["fit"]["total_standard_deviation_kHz"] / 1000.0,
            "belgi_equivalence_within_published_resolution": args.target != "belgi"
            or _rms(target_residual) <= args.parity_rms_target_khz / 1000.0,
            "optimizer_converged": (
                args.target == "belgi"
                and _rms(target_residual) <= args.parity_rms_target_khz / 1000.0
            )
            or (
                bool(history)
                and (
                    history[-1]["accepted_damping"] is None
                    or _rms(target_residual) <= 1.0e-6
                    or abs(
                        history[-1]["rms_before_MHz"] - history[-1]["rms_after_MHz"]
                    )
                    < 1.0e-5
                )
            ),
            "hermitian": hermiticity < 1.0e-7,
        },
        "starting_parameters_MHz": asdict(starting),
        "fitted_parameters": parameter_records,
        "fitted_ram_parameters_cm-1": fitted.to_dict(units="cm-1")["parameters"],
        "history": history,
        "state_assignments": assignments,
        "comparisons": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.out.suffix == ".gz":
        with gzip.open(args.out, "wt", encoding="utf-8", compresslevel=9) as stream:
            stream.write(serialized)
    else:
        args.out.write_text(serialized, encoding="utf-8")
    print(
        f"RAM K fit: {len(rows)} lines through J={args.j_max}, "
        f"RMS={_rms(residual):.6f} MHz, rank={rank}/21, "
        f"evaluations={evaluations}, elapsed={elapsed:.1f} s",
        flush=True,
    )
    core_gates = (
        "all_lines_fitted",
        "reaches_J70",
        "full_numerical_rank",
        "belgi_equivalence_within_published_resolution",
        "optimizer_converged",
        "hermitian",
    )
    return 0 if all(payload["acceptance"][key] for key in core_gates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
