"""Fit the assigned DCOOH--HCOOH tunnelling doublet with native LOCK operators."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from matrix_rovib import (
    NativeRotorParameters, NuclearSpin, SpinHyperfineModel,
    angular_momentum_operators, diagonalize_rotor, rotational_hamiltonian,
    solve_spin_hyperfine_rotor,
)


STATES = ("0plus", "0minus")
NAMES = (
    "A_MHz", "B_0plus_MHz", "C_0plus_MHz", "B_0minus_MHz", "C_0minus_MHz",
    "DJ_MHz", "DJK_MHz", "d1_MHz", "gap_MHz", "Fab_MHz", "chi_aa_MHz",
)
QM_ABC = (6057.32887037, 2268.48440065, 1650.40434933)
INITIAL = np.asarray((
    QM_ABC[0], QM_ABC[1], QM_ABC[2], QM_ABC[1], QM_ABC[2],
    0.00049, 0.0062, -0.00014, 47.6994666, 100.0, 0.19,
))
SCALES = np.asarray((100, 10, 10, 10, 10, 0.001, 0.005, 0.001, 300, 300, 0.1))


def quantum_numbers(row: dict[str, str], side: str) -> tuple[int, int, int, int]:
    return tuple(int(row[f"{name}_{side}"]) for name in ("J", "Ka", "Kc", "F"))


def hyperfine_unit_shifts(rows: list[dict[str, str]]) -> list[float]:
    """Return first-order shifts for unit traceless deuterium chi_aa."""
    rotor = NativeRotorParameters(*QM_ABC)
    model = SpinHyperfineModel(nuclei=(NuclearSpin(
        "D", 2, quadrupole_tensor_MHz=(1.0, -0.5, -0.5, 0, 0, 0),
    ),))
    solution = solve_spin_hyperfine_rotor(
        rotor, model, n_values=range(6), assembly_backend="compiled",
    )
    hyperfine = {
        (level.N, level.two_J, level.two_F, level.Ka, level.Kc): float(energy)
        for block in solution.blocks
        for energy, level in zip(block.energies_MHz, block.levels, strict=True)
    }
    rotational = {}
    for j_value in range(6):
        block = diagonalize_rotor(rotor, j_value)
        rotational.update({
            (j_value, ka, kc): float(energy)
            for energy, (ka, kc, _parity) in zip(
                block.energies_MHz, block.assignments, strict=True,
            )
        })
    shifts = []
    for row in rows:
        upper, lower = quantum_numbers(row, "upper"), quantum_numbers(row, "lower")
        hf_frequency = (
            hyperfine[(upper[0], 2 * upper[0], 2 * upper[3], upper[1], upper[2])]
            - hyperfine[(lower[0], 2 * lower[0], 2 * lower[3], lower[1], lower[2])]
        )
        shifts.append(hf_frequency - (rotational[upper[:3]] - rotational[lower[:3]]))
    return shifts


def observations(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    shifts = hyperfine_unit_shifts(rows)
    return [
        {
            "label": f"{state_name}-{index + 1:03d}", "state": state,
            "upper": quantum_numbers(row, "upper")[:3],
            "lower": quantum_numbers(row, "lower")[:3],
            "observed_MHz": float(row[f"frequency_{state_name}_MHz"]),
            "unit_chi_shift_MHz": shifts[index],
        }
        for state, state_name in enumerate(STATES)
        for index, row in enumerate(rows)
    ]


def coupled_levels(
    values: np.ndarray, j_values: tuple[int, ...],
) -> tuple[dict[tuple[int, int, int, int], float], float]:
    """Diagonalize two S-reduced states coupled by Fab(PaPb+PbPa)."""
    A, B0, C0, B1, C1, DJ, DJK, d1, gap, fab, _chi = values
    result, minimum_overlap = {}, 1.0
    for j_value in j_values:
        ja, jb, _jc = angular_momentum_operators(j_value, "Ir")
        size = 2 * j_value + 1
        hamiltonian = np.zeros((2 * size, 2 * size), dtype=complex)
        references, labels = [], []
        for state, (B, C) in enumerate(((B0, C0), (B1, C1))):
            rotor = NativeRotorParameters(
                A, B, C, quartic_MHz=(-DJ, -DJK, 0.0, d1, 0.0),
                reduction="S", representation="Ir",
            )
            block = diagonalize_rotor(rotor, j_value)
            start, stop = state * size, (state + 1) * size
            hamiltonian[start:stop, start:stop] = rotational_hamiltonian(rotor, j_value)
            if state:
                hamiltonian[start:stop, start:stop] += gap * np.eye(size)
            for column, (_energy, (ka, kc, _parity)) in enumerate(zip(
                block.energies_MHz, block.assignments, strict=True,
            )):
                reference = np.zeros(2 * size, dtype=complex)
                reference[start:stop] = block.vectors[:, column]
                references.append(reference)
                labels.append((state, ka, kc))
        interaction = fab * (ja @ jb + jb @ ja)
        hamiltonian[:size, size:] = interaction
        hamiltonian[size:, :size] = interaction
        energies, vectors = np.linalg.eigh(hamiltonian)
        overlaps = np.abs(np.column_stack(references).conj().T @ vectors) ** 2
        reference_indices, energy_indices = linear_sum_assignment(-overlaps)
        for reference_index, energy_index in zip(reference_indices, energy_indices, strict=True):
            state, ka, kc = labels[reference_index]
            result[(j_value, state, ka, kc)] = float(energies[energy_index])
            minimum_overlap = min(minimum_overlap, float(overlaps[reference_index, energy_index]))
    return result, minimum_overlap


def fit_lines(
    rows: list[dict[str, str]],
    predicates: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    data = observations(rows)
    predicates = [] if predicates is None else predicates
    name_to_index = {name: index for index, name in enumerate(NAMES)}
    predicate_indices, predicate_values, predicate_sigmas = [], [], []
    for predicate in predicates:
        name = str(predicate["name"])
        if name not in name_to_index:
            raise ValueError(f"QM predicate references unknown parameter {name!r}")
        value, sigma = float(predicate["value"]), float(predicate["sigma"])
        if not np.isfinite(value) or not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("QM predicate values must be finite and sigmas positive")
        predicate_indices.append(name_to_index[name])
        predicate_values.append(value)
        predicate_sigmas.append(sigma)
    predicate_indices = np.asarray(predicate_indices, dtype=int)
    predicate_values = np.asarray(predicate_values, dtype=float)
    predicate_sigmas = np.asarray(predicate_sigmas, dtype=float)
    initial_values = INITIAL.copy()
    if len(predicate_indices):
        initial_values[predicate_indices] = predicate_values
    j_values = tuple(sorted({int(level[0]) for row in data
                             for level in (row["upper"], row["lower"])}))
    observed = np.asarray([float(row["observed_MHz"]) for row in data])

    def predict(values: np.ndarray) -> tuple[np.ndarray, float]:
        levels, overlap = coupled_levels(values, j_values)
        calculated = []
        for row in data:
            state = int(row["state"])
            upper, lower = row["upper"], row["lower"]
            calculated.append(
                levels[(upper[0], state, upper[1], upper[2])]
                - levels[(lower[0], state, lower[1], lower[2])]
                + values[-1] * float(row["unit_chi_shift_MHz"])
            )
        return np.asarray(calculated), overlap

    def residual(values: np.ndarray) -> np.ndarray:
        spectral = (predict(values)[0] - observed) / 0.003
        if not len(predicate_indices):
            return spectral
        qm = (values[predicate_indices] - predicate_values) / predicate_sigmas
        return np.concatenate((spectral, qm))

    solution = least_squares(
        residual, initial_values, x_scale=SCALES, jac="3-point", max_nfev=500,
    )
    calculated, minimum_overlap = predict(solution.x)
    differences = calculated - observed
    rank = int(np.linalg.matrix_rank(solution.jac))
    dof = len(observed) - len(solution.x)
    spectral_chi_square = float(np.dot(differences / 0.003, differences / 0.003))
    predicate_residuals = (
        (solution.x[predicate_indices] - predicate_values) / predicate_sigmas
        if len(predicate_indices) else np.empty(0)
    )
    predicate_chi_square = float(np.dot(predicate_residuals, predicate_residuals))
    reduced_chi_square = spectral_chi_square / dof
    covariance = np.linalg.pinv(solution.jac.T @ solution.jac) * reduced_chi_square
    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    comparisons = [
        {
            "label": row["label"], "state": STATES[int(row["state"])],
            "upper": list(row["upper"]), "lower": list(row["lower"]),
            "observed_MHz": row["observed_MHz"], "calculated_MHz": float(calc),
            "calculated_minus_observed_kHz": 1000 * float(delta),
        }
        for row, calc, delta in zip(data, calculated, differences, strict=True)
    ]
    state_metrics = {}
    for state in STATES:
        values = np.asarray([row["calculated_minus_observed_kHz"]
                             for row in comparisons if row["state"] == state])
        state_metrics[state] = {
            "count": len(values), "rms_residual_kHz": float(np.sqrt(np.mean(values**2))),
            "maximum_absolute_residual_kHz": float(np.max(np.abs(values))),
        }
    return {
        "schema": "matrix.lock.formic_acid_dimer_coupled_fit.v1",
        "source": "Li et al., DOI 10.1002/anie.201812754, Table S1",
        "model": "two S-reduced Watson states plus Fab(PaPb+PbPa) and D quadrupole",
        "success": bool(solution.success and rank == len(NAMES)),
        "optimizer_message": solution.message, "function_evaluations": int(solution.nfev),
        "parameter_rank": rank, "parameter_count": len(NAMES),
        "jacobian_condition_number": float(np.linalg.cond(solution.jac)),
        "minimum_assignment_overlap": minimum_overlap,
        "metrics": {
            "observation_count": len(observed), "degrees_of_freedom": dof,
            "reduced_chi_square": reduced_chi_square,
            "spectral_chi_square": spectral_chi_square,
            "predicate_chi_square": predicate_chi_square,
            "predicate_count": len(predicate_indices),
            "rms_residual_kHz": 1000 * float(np.sqrt(np.mean(differences**2))),
            "maximum_absolute_residual_kHz": 1000 * float(np.max(np.abs(differences))),
            "states": state_metrics,
        },
        "parameters": [
            {"name": name, "initial": float(initial), "fitted": float(fitted),
             "standard_error": float(error)}
            for name, initial, fitted, error in zip(
                NAMES, initial_values, solution.x, errors, strict=True,
            )
        ],
        "predicates": [
            {
                **predicate,
                "fitted": float(solution.x[index]),
                "pull": float(pull),
            }
            for predicate, index, pull in zip(
                predicates, predicate_indices, predicate_residuals, strict=True,
            )
        ],
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predicates", type=Path)
    args = parser.parse_args()
    with args.lines.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 50:
        raise ValueError(f"expected 50 assigned doublets, found {len(rows)}")
    predicates = None
    if args.predicates is not None:
        predicate_payload = json.loads(args.predicates.read_text(encoding="utf-8"))
        if predicate_payload.get("schema") != "matrix.lock.qm_predicates.v1":
            raise ValueError("unsupported QM predicate schema")
        predicates = predicate_payload["predicates"]
    payload = fit_lines(rows, predicates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"success": payload["success"], "metrics": payload["metrics"],
                      "parameters": payload["parameters"]}, indent=2))
    if not payload["success"]:
        raise SystemExit("coupled experimental fit did not converge at full rank")


if __name__ == "__main__":
    main()
