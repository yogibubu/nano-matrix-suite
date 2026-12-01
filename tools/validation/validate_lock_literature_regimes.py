#!/usr/bin/env python3
"""Qualify LOCK in three published open-shell rovibrational regimes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    ExternalFieldModel,
    ExternalFieldState,
    G36TwoTopAction,
    LAMRotationSurface,
    NativeRotorParameters,
    NuclearSpin,
    RovibronicBasisState,
    RovibronicInteraction,
    RovibronicModel,
    SpinHyperfineModel,
    fit_effective_hamiltonian,
    primitive_momentum_operators,
    rovibronic_hamiltonian,
    solve_lam_rotation,
    solve_spin_hyperfine_rotor,
    solve_spin_hyperfine_lam_rotation,
    spin_hyperfine_transitions,
)


CM_TO_MHZ = 29979.2458
DEFAULT_FIXTURE = ROOT / "tests/fixtures/lock/literature_regimes_2026.json"
DEFAULT_REPORT = ROOT / "docs/reports/lock_literature_regimes_20261016.json"
OH_CATALOG = ROOT / "tests/fixtures/lock/oh_jpl_c017001.cat"
HO2_SPFIT_REPORT = ROOT / "docs/reports/lock_ho2_saito_expanded_fit_20261015.json"
DMTP_G36_LINES = ROOT / "tests/fixtures/lock/dmtp_g36_table_s5.csv"
DMTP_G36_PROVENANCE = ROOT / "tests/fixtures/lock/dmtp_g36_table_s5.provenance.json"


def oh_transition_network(data: dict[str, Any]) -> dict[str, Any]:
    frequencies = [float(value) for value in data["lines_MHz"]]
    initial = (0.0, 50.0, 1660.0, 1715.0)
    states = tuple(
        ExternalFieldState(f"parity/hyperfine level {index}", energy, 2, 0.0)
        for index, energy in enumerate(initial)
    )
    observations = []
    # The four 18-cm lines form one closed combination-difference network.
    for name, lower, upper, frequency in (
        ("1612", 1, 2, frequencies[0]),
        ("1665", 0, 2, frequencies[1]),
        ("1667", 1, 3, frequencies[2]),
        ("1720", 0, 3, frequencies[3]),
    ):
        observations.append({
            "id": name,
            "lower": {"two_M": 0, "level": lower},
            "upper": {"two_M": 0, "level": upper},
            "frequency_MHz": frequency,
            "uncertainty_MHz": 0.001,
        })
    request = {
        "schema": "matrix.lock.effective_fit.v1",
        "variables": [
            {"path": f"states.{index}.energy_MHz", "scale": 1000.0}
            for index in (1, 2, 3)
        ],
        "observations": observations,
    }
    result = fit_effective_hamiltonian(ExternalFieldModel(states), request)
    closure = frequencies[0] + frequencies[3] - frequencies[1] - frequencies[2]
    passed = result["success"] and result["metrics"]["rms_residual_MHz"] < 5.0e-7
    return {
        "status": "pass" if passed else "fail",
        "scope": "fit of the four measured JPL 18-cm frequencies as a connected term-value network",
        "frequency_count": 4,
        "combination_difference_closure_MHz": closure,
        "rms_residual_MHz": result["metrics"]["rms_residual_MHz"],
        "fitted_term_values_MHz": [item["value"] for item in result["parameters"]],
        "data_rank": result["identifiability"]["rank"],
    }


def oh_global_catalog_network(path: Path = OH_CATALOG) -> dict[str, Any]:
    """Cross-validate all JPL OH lines through their term-value network."""
    states: dict[tuple[str, str], int] = {}
    edges: list[tuple[int, int, float, float]] = []
    for raw in path.read_text(encoding="ascii").splitlines():
        qn_format = raw[51:55]
        upper = (qn_format, raw[55:67])
        lower = (qn_format, raw[67:79])
        for state in (upper, lower):
            states.setdefault(state, len(states))
        edges.append(
            (states[upper], states[lower], float(raw[:13]), float(raw[13:21]))
        )

    parent = list(range(len(states)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> bool:
        left, right = find(left), find(right)
        if left == right:
            return False
        parent[right] = left
        return True

    redundant = []
    for index, (upper, lower, _frequency, _sigma) in enumerate(edges):
        if not union(upper, lower):
            redundant.append(index)
    holdout = set(redundant[::5])
    training = [index for index in range(len(edges)) if index not in holdout]
    roots = {find(index) for index in range(len(states))}
    gauges = {
        next(index for index in range(len(states)) if find(index) == root)
        for root in roots
    }

    columns = {
        state: column
        for column, state in enumerate(index for index in range(len(states)) if index not in gauges)
    }
    rows: list[int] = []
    column_indices: list[int] = []
    values: list[float] = []
    frequencies: list[float] = []
    for row, edge_index in enumerate(training):
        upper, lower, frequency, _sigma = edges[edge_index]
        for state, sign in ((upper, 1.0), (lower, -1.0)):
            if state in columns:
                rows.append(row)
                column_indices.append(columns[state])
                values.append(sign)
        frequencies.append(frequency)
    design = coo_matrix(
        (values, (rows, column_indices)), shape=(len(training), len(columns))
    ).tocsr()
    solution = lsqr(
        design, np.asarray(frequencies), atol=1.0e-14, btol=1.0e-14,
        conlim=1.0e14, iter_lim=20_000,
    )
    term_values = np.zeros(len(states))
    for state, column in columns.items():
        term_values[state] = solution[0][column]

    def metrics(indices: list[int]) -> dict[str, float | int]:
        residuals = np.asarray(
            [term_values[u] - term_values[l] - frequency for u, l, frequency, _s in (edges[i] for i in indices)]
        )
        sigma = np.asarray([max(edges[i][3], 5.0e-5) for i in indices])
        return {
            "count": len(indices),
            "rms_residual_MHz": float(np.sqrt(np.mean(residuals**2))),
            "maximum_absolute_residual_MHz": float(np.max(np.abs(residuals))),
            "coverage_within_1sigma": float(np.mean(np.abs(residuals) <= sigma)),
            "coverage_within_3sigma": float(np.mean(np.abs(residuals) <= 3.0 * sigma)),
        }

    training_metrics = metrics(training)
    holdout_metrics = metrics(sorted(holdout))
    passed = (
        holdout_metrics["rms_residual_MHz"] < 1.0e-4
        and holdout_metrics["coverage_within_3sigma"] > 0.99
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": "cross-validated term-value network for the complete JPL OH X2Pi v=0,1,2 catalog",
        "catalog_line_count": len(edges),
        "state_count": len(states),
        "connected_components": len(roots),
        "training": training_metrics,
        "holdout": holdout_metrics,
        "catalog_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "catalog_source": "https://spec.jpl.nasa.gov/ftp/pub/catalog/c017001.cat",
        "catalog_model_reference": "10.1021/jp400923z",
    }


def ho2_spfit_archive_comparison(path: Path = HO2_SPFIT_REPORT) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    comparisons = report["comparisons"]
    coverage = {}
    for multiplier in (1, 2, 3):
        inside = 0
        for row in comparisons:
            propagated = float(row.get("calculated_standard_uncertainty_MHz") or 0.0)
            combined = math.hypot(float(row["uncertainty_MHz"]), propagated)
            inside += abs(float(row["calculated_minus_observed_MHz"])) <= multiplier * combined
        coverage[f"within_{multiplier}sigma"] = inside / len(comparisons)
    metrics = report["metrics"]
    passed = (
        report["status"] == "converged"
        and metrics["rms_residual_MHz"] < 0.2
        and metrics["outlier_count"] == 0
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": "independent LOCK refit of the complete 34-line Saito subset distributed by the JPL SPFIT/SPCAT archive",
        "observation_count": metrics["observation_count"],
        "free_parameter_count": metrics["free_parameter_count"],
        "rms_residual_MHz": metrics["rms_residual_MHz"],
        "maximum_absolute_residual_MHz": metrics["maximum_absolute_residual_MHz"],
        "reduced_chi_square": metrics["reduced_chi_square"],
        "outlier_count": metrics["outlier_count"],
        "propagated_uncertainty_coverage": coverage,
        "reference_engine": report["validation"]["reference_engine"],
        "source_sha256": report["validation"]["vendored_subset_sha256"],
    }


def ccn_renner_case(data: dict[str, Any]) -> dict[str, Any]:
    origin = float(data["band_origin_cm-1"]) * CM_TO_MHZ
    uncertainty = float(data["band_origin_uncertainty_cm-1"]) * CM_TO_MHZ
    states = (
        RovibronicBasisState("ground", "X2Pi", "000", 0.0, 2, -1, 1, 1, 100.0),
        RovibronicBasisState("mu2Sigma", "X2Pi", "010", 170.0 * CM_TO_MHZ, 0, 1, 1, 1, 100.0),
    )
    request = {
        "schema": "matrix.lock.effective_fit.v1",
        "variables": [{"path": "states.1.term_energy_MHz", "scale": origin}],
        "observations": [{
            "id": "band-origin",
            "lower": {"two_J": 1, "parity": 1, "level": 0},
            "upper": {"two_J": 1, "parity": 1, "level": 1},
            "frequency_MHz": origin,
            "uncertainty_MHz": uncertainty,
        }],
    }
    fit = fit_effective_hamiltonian(RovibronicModel(states), request)

    coupling = float(data["renner_epsilon_omega2_cm-1"]) * CM_TO_MHZ
    degenerate = (
        RovibronicBasisState("Lambda+", "X2Pi", "bend", 0.0, 2, -1, 1, 1, 1.0),
        RovibronicBasisState("Lambda-", "X2Pi", "bend", 0.0, -2, 1, -1, 1, 1.0),
    )
    model = RovibronicModel(
        degenerate, (RovibronicInteraction(0, 1, coupling, "Renner-Teller"),)
    )
    _basis, matrix = rovibronic_hamiltonian(model, 1, 1)
    calculated = np.linalg.eigvalsh(matrix)
    center = float(np.mean(np.diag(matrix).real))
    exact = np.asarray([center - coupling, center + coupling])
    error = float(np.max(np.abs(calculated - exact)))
    passed = (
        fit["success"] and abs(fit["parameters"][0]["value"] - origin) < 1.0e-6
        and error < 1.0e-8
    )
    splitting_rows = []
    for row in data["spin_orbit_splittings_cm-1"]:
        perturbative_error = float(row["A_second_order"]) - float(row["A_effective_experimental"])
        splitting_rows.append({**row, "second_order_error_cm-1": perturbative_error})
    return {
        "status": "pass" if passed else "fail",
        "scope": "published band-origin fit and exact two-state Renner-Teller operator limit",
        "fitted_band_origin_cm-1": fit["parameters"][0]["value"] / CM_TO_MHZ,
        "published_uncertainty_cm-1": data["band_origin_uncertainty_cm-1"],
        "renner_operator_scale_cm-1": data["renner_epsilon_omega2_cm-1"],
        "maximum_two_state_error_MHz": error,
        "published_spin_orbit_splittings": splitting_rows,
        "maximum_second_order_error_cm-1": max(
            abs(row["second_order_error_cm-1"]) for row in splitting_rows
        ),
    }


def ch3co_spin_torsion_case(data: dict[str, Any]) -> dict[str, Any]:
    size = 90
    gamma = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False)
    v3 = float(data["V3_cm-1"]) * CM_TO_MHZ
    potential = 0.5 * v3 * (1.0 - np.cos(3.0 * gamma))
    surface = LAMRotationSurface(
        coordinates=(gamma,), potential_MHz=potential,
        F_MHz=np.full((size, 1, 1), float(data["F_MHz"])),
        rho=np.zeros((size, 3, 1)),
        R_MHz=np.broadcast_to(np.eye(3), (size, 3, 3)).copy(),
        periodic=(True,), labels=("gamma",), torsional_symmetry_order=3,
    )
    momentum = primitive_momentum_operators(surface)[0]
    F = float(data["F_MHz"])
    rho = float(data["rho"])
    ez = float(data["ez_MHz"])
    maximum_error = 0.0
    splittings = {}
    for k in (0, 1, 2):
        spin_energies = []
        for two_ms in (-1, 1):
            ms = two_ms / 2.0
            dvr = (
                F * (momentum - rho * k * np.eye(size)) @ (momentum - rho * k * np.eye(size))
                + ez * ms * momentum + 0.5 * ez * ms * k * np.eye(size)
                + np.diag(potential)
            )
            dvr_values = np.linalg.eigvalsh(dvr)[:8]
            modes = 2.0 * np.pi * np.fft.fftfreq(size, d=2.0 * np.pi / size)
            reference = np.diag(
                F * (modes - rho * k) ** 2 + ez * ms * modes + 0.5 * ez * ms * k + 0.5 * v3
            ).astype(complex)
            for index in range(size):
                reference[index, (index - 3) % size] += -0.25 * v3
                reference[index, (index + 3) % size] += -0.25 * v3
            reference_values = np.linalg.eigvalsh(reference)[:8]
            maximum_error = max(maximum_error, float(np.max(np.abs(dvr_values - reference_values))))
            spin_energies.append(float(dvr_values[0]))
        splittings[str(k)] = spin_energies[1] - spin_energies[0]
    theory_difference = abs(float(data["ez_from_spin_rotation_MHz"]) - ez) / abs(ez)
    rms_gain = float(data["model_I_rms_MHz"]["millimeter"]) / float(
        data["model_II_rms_MHz"]["millimeter"]
    )
    # Exercise the same contracted F-block implementation reached by
    # ``matrix lock coupled SURFACE XYZIN MODEL``.  This checks that the
    # reported e_z coefficient changes the production spectrum while the
    # independently assembled reduced Eq. (13) remains the numerical oracle.
    production_surface = LAMRotationSurface(
        coordinates=(gamma,), potential_MHz=potential,
        F_MHz=np.full((size, 1, 1), F),
        rho=np.zeros((size, 3, 1)),
        R_MHz=np.broadcast_to(
            np.diag([float(data["A_MHz"]), float(data["B_MHz"]), float(data["C_MHz"])]),
            (size, 3, 3),
        ).copy(),
        periodic=(True,), labels=("gamma",), torsional_symmetry_order=3,
    )
    lam = solve_lam_rotation(
        production_surface, j_values=(0, 1), lam_state_count=8,
        level_count=24, diagonalizer_backend="numpy",
    )
    uncoupled = solve_spin_hyperfine_lam_rotation(
        production_surface, lam, SpinHyperfineModel(electron=ElectronSpin(two_S=1)),
        levels_per_f=24, assembly_backend="python", diagonalizer_backend="numpy",
    )
    coupled = solve_spin_hyperfine_lam_rotation(
        production_surface, lam,
        SpinHyperfineModel(electron=ElectronSpin(
            two_S=1, spin_lam_momentum_vectors_MHz=((0.0, 0.0, ez),)
        )),
        levels_per_f=24, assembly_backend="python", diagonalizer_backend="numpy",
    )
    production_shift = max(
        float(np.max(np.abs(after.energies_MHz - before.energies_MHz)))
        for before, after in zip(uncoupled.blocks, coupled.blocks, strict=True)
    )
    passed = (
        maximum_error < 2.0e-7
        and abs(splittings["0"]) < 2.0e-7
        and production_shift > 1.0
        and coupled.maximum_hermiticity_error_MHz < 1.0e-7
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": "DVR realization of the published reduced torsion-spin Hamiltonian, Eq. (13)",
        "grid_points": size,
        "maximum_DVR_vs_Fourier_error_MHz": maximum_error,
        "lowest_level_spin_splitting_MHz_by_k": splittings,
        "k_zero_vanishing_error_MHz": abs(splittings["0"]),
        "published_ez_theory_vs_fit_relative_difference": theory_difference,
        "published_millimeter_rms_improvement_factor": rms_gain,
        "production_coupled_maximum_shift_MHz": production_shift,
        "production_maximum_hermiticity_error_MHz": coupled.maximum_hermiticity_error_MHz,
        "production_entry_point": "matrix lock coupled",
    }


def clcn_two_quadrupole_case(data: dict[str, Any]) -> dict[str, Any]:
    """Exercise two inequivalent quadrupolar nuclei with published constants."""

    def axial_tensor(eq_q: float) -> tuple[float, float, float, float, float, float]:
        return (eq_q, -0.5 * eq_q, -0.5 * eq_q, 0.0, 0.0, 0.0)

    chlorine = NuclearSpin(
        "35Cl", two_I=3,
        quadrupole_tensor_MHz=axial_tensor(float(data["eqQ_35Cl_MHz"])),
    )
    nitrogen = NuclearSpin(
        "14N", two_I=2,
        quadrupole_tensor_MHz=axial_tensor(float(data["eqQ_14N_MHz"])),
    )
    # A large axial constant isolates the K=0 manifold of the linear rotor.
    # It is a representation parameter, not a fitted molecular constant.
    rotor = NativeRotorParameters(
        1.0e6, float(data["B_MHz"]), float(data["B_MHz"])
    )
    forward = solve_spin_hyperfine_rotor(
        rotor, SpinHyperfineModel(nuclei=(chlorine, nitrogen)),
        n_values=(0, 1, 2), assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    reverse = solve_spin_hyperfine_rotor(
        rotor, SpinHyperfineModel(nuclei=(nitrogen, chlorine)),
        n_values=(0, 1, 2), assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    reverse_blocks = {block.two_F: block for block in reverse.blocks}
    order_error = max(
        float(np.max(np.abs(block.energies_MHz - reverse_blocks[block.two_F].energies_MHz)))
        for block in forward.blocks
    )
    transitions = spin_hyperfine_transitions(
        forward, (1.0, 0.0, 0.0), temperature_K=10.0
    )
    maximum_residual = forward.maximum_scaled_residual
    passed = (
        order_error < 2.0e-7
        and maximum_residual < 2.0e-7
        and forward.maximum_hermiticity_error_MHz < 1.0e-9
        and len(transitions) > 0
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": (
            "two-inequivalent-nucleus quadrupole recoupling and permutation "
            "invariance using published 35ClCN constants"
        ),
        "published_B_MHz": data["B_MHz"],
        "published_eqQ_35Cl_MHz": data["eqQ_35Cl_MHz"],
        "published_eqQ_14N_MHz": data["eqQ_14N_MHz"],
        "F_block_count": len(forward.blocks),
        "allowed_transition_count": len(transitions),
        "nuclear_order_maximum_energy_error_MHz": order_error,
        "maximum_scaled_residual": maximum_residual,
        "maximum_hermiticity_error_MHz": forward.maximum_hermiticity_error_MHz,
    }


def dimethyl_ether_two_top_symmetry_case(data: dict[str, Any]) -> dict[str, Any]:
    """Resolve two equivalent H3 sets with the physical G36 top exchange."""

    def permutation(size: int, *cycles: tuple[int, ...]) -> tuple[int, ...]:
        images = list(range(size))
        for cycle in cycles:
            for index, source in enumerate(cycle):
                images[source] = cycle[(index + 1) % len(cycle)]
        return tuple(images)

    action = G36TwoTopAction.from_generators(
        rotor_a_cycle=permutation(6, (0, 1, 2)),
        rotor_b_cycle=permutation(6, (3, 4, 5)),
        top_exchange=permutation(6, (0, 3), (1, 4), (2, 5)),
        simultaneous_torsion_reversal=permutation(6, (1, 2), (4, 5)),
        two_I=1,
        spin_label="six methyl protons",
    )
    group = action.group
    decomposition = group.nuclear_spin_decomposition()
    expected = {
        "A1A1": 10,
        "A1E": 3,
        "A2A2": 6,
        "A2E": 1,
        "EA1": 3,
        "EA2": 1,
        "EE": 8,
    }
    modes = tuple((left, right) for left in range(-2, 3) for right in range(-2, 3))
    state_representation = action.rovibrational_representation(modes, J=1)
    rovib_bases = tuple(
        group.symmetry_basis(state_representation, label) for label in group.labels
    )
    rovib_basis = np.column_stack(rovib_bases)
    rovib_orthogonality_error = float(np.max(np.abs(
        rovib_basis.conj().T @ rovib_basis - np.eye(rovib_basis.shape[1])
    )))
    spin_representation = group.nuclear_spin_representation()
    projectors = tuple(
        group.projector(spin_representation, label) for label in group.labels
    )
    projector_error = max(
        float(np.max(np.abs(projector @ projector - projector)))
        for projector in projectors
    )
    spin_bases = [group.nuclear_spin_symmetry_basis(label) for label in group.labels]
    complete_basis = np.column_stack(spin_bases)
    orthogonality_error = float(np.max(np.abs(
        complete_basis.conj().T @ complete_basis - np.eye(64)
    )))
    passed = (
        len(group.operations) == 36
        and decomposition == expected
        and complete_basis.shape == (64, 64)
        and orthogonality_error < 1.0e-10
        and projector_error < 1.0e-10
        and rovib_basis.shape == (75, 75)
        and rovib_orthogonality_error < 1.0e-10
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": "full G36 spin and torsion-rotation actions for two equivalent methyl tops",
        "group_order": len(group.operations),
        "irrep_dimensions": {item.label: item.dimension for item in group.irreps},
        "published_catalog_line_count": data["catalog_line_count"],
        "published_maximum_J": data["maximum_J"],
        "published_torsional_species": data["torsional_species"],
        "nuclear_spin_dimension": complete_basis.shape[0],
        "nuclear_spin_irrep_multiplicities": decomposition,
        "maximum_basis_orthogonality_error": orthogonality_error,
        "maximum_projector_idempotency_error": projector_error,
        "rovibrational_test_J": 1,
        "rovibrational_Fourier_modes_per_axis": 5,
        "rovibrational_state_dimension": rovib_basis.shape[0],
        "rovibrational_irrep_dimensions": {
            label: int(basis.shape[1])
            for label, basis in zip(group.labels, rovib_bases, strict=True)
        },
        "maximum_rovibrational_basis_orthogonality_error": rovib_orthogonality_error,
        "qualification_limit": (
            "The G36 action on a finite torsion-Fourier x |J,K> basis is validated. "
            "This check does not fit the dimethyl-ether catalog or apply G36 projectors "
            "to the production contracted-DVR Hamiltonian."
        ),
    }


def dmtp_g36_rovibrational_case(
    lines_path: Path = DMTP_G36_LINES,
    provenance_path: Path = DMTP_G36_PROVENANCE,
) -> dict[str, Any]:
    """Validate the primary DMTP line-list transcription and G36 state action."""

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    with lines_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    included = [row for row in rows if row["included_in_published_fit"] == "true"]
    excluded = [row for row in rows if row["included_in_published_fit"] == "false"]
    assignments = {
        tuple(
            int(row[f"{level}_{quantum}"])
            for level in ("upper", "lower")
            for quantum in ("J", "Ka", "Kc")
        )
        for row in rows
    }
    residuals = np.asarray([float(row["XIAM_residual_kHz"]) for row in included])
    residual_rms = float(np.sqrt(np.mean(residuals**2)))

    def permutation(size: int, *cycles: tuple[int, ...]) -> tuple[int, ...]:
        images = list(range(size))
        for cycle in cycles:
            for index, source in enumerate(cycle):
                images[source] = cycle[(index + 1) % len(cycle)]
        return tuple(images)

    action = G36TwoTopAction.from_generators(
        rotor_a_cycle=permutation(8, (0, 1, 2)),
        rotor_b_cycle=permutation(8, (3, 4, 5)),
        top_exchange=permutation(8, (0, 3), (1, 4), (2, 5), (6, 7)),
        simultaneous_torsion_reversal=permutation(8, (1, 2), (4, 5)),
        two_I=1,
        spin_label="DMTP eight protons",
    )
    group = action.group
    spin_decomposition = group.nuclear_spin_decomposition()
    published_spin_decomposition = {
        "A1A1": 36,
        "A2A2": 28,
        "EA1": 10,
        "EA2": 6,
        "A1E": 10,
        "A2E": 6,
        "EE": 32,
    }
    modes = tuple((left, right) for left in range(-2, 3) for right in range(-2, 3))
    state_representation = action.rovibrational_representation(modes, J=1)
    bases = tuple(
        group.symmetry_basis(state_representation, label) for label in group.labels
    )
    complete_basis = np.column_stack(bases)
    basis_error = float(np.max(np.abs(
        complete_basis.conj().T @ complete_basis - np.eye(complete_basis.shape[1])
    )))
    passed = (
        len(rows) == provenance["line_count"] == 158
        and len(included) == provenance["included_in_published_fit_count"] == 157
        and len(excluded) == provenance["excluded_by_source_footnote_count"] == 1
        and len(assignments) == provenance["distinct_rotational_assignments"] == 47
        and spin_decomposition == published_spin_decomposition
        and complete_basis.shape == (75, 75)
        and basis_error < 1.0e-10
    )
    return {
        "status": "pass" if passed else "fail",
        "scope": "G36 action on DMTP torsion-Fourier x |J,K> states and primary assigned-line recovery",
        "group_order": len(group.operations),
        "irrep_dimensions": {item.label: item.dimension for item in group.irreps},
        "published_nuclear_spin_multiplicities": spin_decomposition,
        "rovibrational_test_J": 1,
        "rovibrational_Fourier_modes_per_axis": 5,
        "rovibrational_state_dimension": complete_basis.shape[0],
        "maximum_rovibrational_basis_orthogonality_error": basis_error,
        "assigned_line_count": len(rows),
        "included_in_published_fit_count": len(included),
        "excluded_source_footnote_count": len(excluded),
        "distinct_rotational_assignments": len(assignments),
        "published_XIAM_standard_deviation_kHz": provenance[
            "published_XIAM_fit_standard_deviation_kHz"
        ],
        "recomputed_rms_of_published_XIAM_residuals_kHz": residual_rms,
        "primary_reference": provenance["primary_reference"],
        "primary_supplement_snapshot": provenance["archived_primary_supplement"],
        "qualification_limit": (
            "The assigned primary line list and G36 state representation are recovered. "
            "A LOCK-versus-XIAM spectral comparison still requires projecting the "
            "contracted two-top Hamiltonian into these irreps and solving the listed transitions."
        ),
    }


def build_report(fixture: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    data = json.loads(fixture.read_text(encoding="utf-8"))
    cases = {
        "OH_18cm_transition_network": oh_transition_network(data["oh"]),
        "OH_global_JPL_catalog": oh_global_catalog_network(),
        "HO2_JPL_SPFIT_archive_refit": ho2_spfit_archive_comparison(),
        "CCN_Renner_Teller": ccn_renner_case(data["ccn"]),
        "CH3CO_spin_torsion_DVR": ch3co_spin_torsion_case(data["ch3co"]),
        "ClCN_two_quadrupole_nuclei": clcn_two_quadrupole_case(data["clcn"]),
        "dimethyl_ether_two_equivalent_tops": dimethyl_ether_two_top_symmetry_case(
            data["dimethyl_ether"]
        ),
        "dmtp_full_G36_rovibrational_action": dmtp_g36_rovibrational_case(),
    }
    return {
        "schema": "matrix.lock.literature_regimes_result.v1",
        "status": "pass" if all(case["status"] == "pass" for case in cases.values()) else "fail",
        "fixture": str(fixture.relative_to(ROOT)),
        "sources": {
            name: data[name]["primary_reference"]
            for name in ("oh", "ccn", "ch3co", "clcn", "dimethyl_ether")
        },
        "cases": cases,
        "scope_note": (
            "OH includes the measured 18-cm network and a 3153-line JPL catalog holdout. HO2 is "
            "an independent comparison with the JPL SPFIT/SPCAT archive and propagated covariance. "
            "CCN qualifies the band origin, Renner operator and two measured spin-orbit splittings. "
            "CH3CO qualifies the reduced torsion-spin operator in the production solver; the open "
            "arXiv source contains the manuscript and derivation but no assigned 371-line list, so "
            "a full refit cannot yet be reproduced from publicly redistributed observations. "
            "ClCN exercises two inequivalent quadrupolar nuclei with published constants. "
            "Dimethyl ether now exercises the complete order-36 nuclear-permutation "
            "representation for two equivalent H3 sets, including top exchange, and tests "
            "its action on torsion-Fourier x rotational states. The DMTP case reconstructs "
            "the 158 assigned Table S5 entries (157 retained in the published XIAM fit) and "
            "validates the same G36 action. LOCK-versus-XIAM line residuals still require "
            "the production contracted-DVR symmetry-block solver."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report(args.fixture.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "cases": report["cases"]}, indent=2))
    print(f"report: {args.output}")
    return int(args.check and report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
