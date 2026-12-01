#!/usr/bin/env python3
"""Qualify FAST_TDA interstate derivatives, APOC tracking, and LINK MECI."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ANGSTROM_TO_BOHR = 1.8897261254578281
SCHEMA = "matrix.sf_tda.meci_qualification.v1"


@dataclass(frozen=True)
class Case:
    name: str
    atoms: tuple[str, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    charge: int
    multiplicity: int
    finite_difference_step_angstrom: float


CASES = (
    Case(
        "formaldehyde",
        ("C", "O", "H", "H"),
        ((0.0, 0.0, 0.0), (1.21, 0.0, 0.0), (-0.59, 0.94, 0.0), (-0.59, -0.94, 0.0)),
        0,
        3,
        5.0e-4,
    ),
    Case(
        "ethylene",
        ("C", "C", "H", "H", "H", "H"),
        (
            (-0.67, 0.04, 0.02),
            (0.67, -0.02, 0.05),
            (-1.23, 0.93, 0.08),
            (-1.23, -0.93, -0.02),
            (1.23, 0.07, 0.93),
            (1.23, -0.03, -0.93),
        ),
        0,
        3,
        1.0e-4,
    ),
    Case(
        "allyl",
        ("C", "C", "C", "H", "H", "H", "H", "H"),
        (
            (-1.32, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.32, 0.0, 0.0),
            (-1.88, 0.92, 0.0),
            (-1.88, -0.92, 0.0),
            (0.0, 1.08, 0.0),
            (1.88, 0.92, 0.0),
            (1.88, -0.92, 0.0),
        ),
        0,
        2,
        2.0e-3,
    ),
    Case(
        "butadiene",
        ("C", "C", "C", "C", "H", "H", "H", "H", "H", "H"),
        (
            (-2.01, 0.33, 0.0),
            (-0.67, -0.33, 0.0),
            (0.67, 0.33, 0.0),
            (2.01, -0.33, 0.0),
            (-2.55, -0.61, 0.0),
            (-2.52, 1.27, 0.0),
            (-0.62, -1.42, 0.0),
            (0.62, 1.42, 0.0),
            (2.52, -1.27, 0.0),
            (2.55, 0.61, 0.0),
        ),
        0,
        3,
        1.0e-4,
    ),
)


@dataclass(frozen=True)
class MECICase:
    name: str
    motif: str
    literature_doi: str
    atoms: tuple[str, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    gap_tolerance_hartree: float = 2.0e-5
    seam_tolerance_hartree_per_bohr: float = 5.0e-4
    maximum_iterations: int = 60
    maximum_step: float = 0.08


MECI_CASES = (
    MECICase(
        "ethylene_twisted_pyramidalized",
        "twisted-pyramidalized ethylene",
        "10.1021/jp908032x",
        CASES[1].atoms,
        CASES[1].coordinates,
        maximum_iterations=40,
    ),
    MECICase(
        "ethylene_ethylidene",
        "ethylidene-like hydrogen-migration ethylene",
        "10.1021/jp908032x",
        CASES[1].atoms,
        (
            (-0.68, 0.00, 0.00),
            (0.68, 0.00, 0.10),
            (-1.10, 0.90, 0.00),
            (-1.10, -0.45, 0.78),
            (-1.10, -0.45, -0.78),
            (1.25, 0.00, 0.95),
        ),
    ),
    MECICase(
        "propene_twisted_pyramidalized",
        "methyl-substituted ethylenic twist-pyramidalization",
        "10.1021/ct400598b",
        ("C", "C", "C", "H", "H", "H", "H", "H", "H"),
        (
            (-0.67, 0.00, 0.00),
            (0.67, 0.00, 0.05),
            (1.95, 0.80, 0.10),
            (-1.25, 0.00, 0.95),
            (-1.25, 0.00, -0.95),
            (0.70, -0.95, 0.30),
            (2.80, 0.25, 0.20),
            (1.90, 1.45, 0.95),
            (1.90, 1.45, -0.75),
        ),
        gap_tolerance_hartree=1.0e-4,
        seam_tolerance_hartree_per_bohr=2.0e-3,
        maximum_iterations=50,
        maximum_step=0.06,
    ),
)


def _tr_free_direction(coordinates: np.ndarray) -> np.ndarray:
    direction = np.sin(np.arange(coordinates.size, dtype=float) + 0.37).reshape(
        coordinates.shape
    )
    direction -= np.mean(direction, axis=0)
    centered = coordinates - np.mean(coordinates, axis=0)
    rotations = np.column_stack(
        tuple(np.cross(centered, np.eye(3)[axis]).reshape(-1) for axis in range(3))
    )
    flattened = direction.reshape(-1)
    flattened -= rotations @ np.linalg.lstsq(rotations, flattened, rcond=None)[0]
    return flattened.reshape(coordinates.shape) / np.linalg.norm(flattened)


def _case_record(case: Case, repeats: int, step_angstrom: float) -> dict[str, object]:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(case.coordinates, dtype=float)
    calculator = GFN2Calculator(
        case.atoms, charge=case.charge, multiplicity=case.multiplicity
    )
    central = calculator.evaluate_sf_tda_coupling(
        coordinates, state_i=0, state_j=1, roots=6
    )
    direction = _tr_free_direction(coordinates)
    displaced = []
    for sign in (-1.0, 1.0):
        displaced.append(
            calculator.evaluate_sf_tda(
                coordinates + sign * step_angstrom * direction,
                roots=6,
            )
        )

    reference_amplitudes = np.asarray(
        central.manifold.sf_tda_result.amplitudes, dtype=float
    )
    analytic_energy = np.einsum(
        "sij,ij->s",
        np.asarray(central.manifold.total_gradients_hartree_per_bohr[:2]),
        direction,
    ) * ANGSTROM_TO_BOHR
    numerical_energy = (
        np.asarray(displaced[1].total_energies_hartree[:2])
        - np.asarray(displaced[0].total_energies_hartree[:2])
    ) / (2.0 * step_angstrom)

    hessian_step_angstrom = 4.0e-3
    hessian_displaced = [
        calculator.evaluate_sf_tda(
            coordinates + sign * hessian_step_angstrom * direction,
            roots=6,
        )
        for sign in (-1.0, 1.0)
    ]
    hessian_step_bohr = hessian_step_angstrom * ANGSTROM_TO_BOHR
    hessian_actions = (
        np.asarray(hessian_displaced[1].total_gradients_hartree_per_bohr[:2])
        - np.asarray(hessian_displaced[0].total_gradients_hartree_per_bohr[:2])
    ) / (2.0 * hessian_step_bohr)
    projected_gradient_hessian = np.einsum(
        "sij,ij->s", hessian_actions, direction
    )
    projected_energy_hessian = (
        np.asarray(hessian_displaced[1].total_energies_hartree[:2])
        - 2.0 * np.asarray(central.manifold.total_energies_hartree[:2])
        + np.asarray(hessian_displaced[0].total_energies_hartree[:2])
    ) / hessian_step_bohr**2

    analytic_numerator = float(
        np.sum(central.interstate_numerator_hartree_per_bohr * direction)
        * ANGSTROM_TO_BOHR
    )
    analytic_derivative_coupling = float(
        np.sum(central.derivative_coupling_per_bohr * direction)
        * ANGSTROM_TO_BOHR
    )
    gradient_times = []
    coupling_times = []
    for _ in range(repeats):
        started = time.perf_counter()
        manifold = calculator.evaluate_sf_tda(coordinates, roots=6)
        gradient_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        calculator.sf_tda_coupling_from_manifold(
            manifold, state_i=0, state_j=1
        )
        coupling_times.append(time.perf_counter() - started)

    numerator = np.asarray(
        central.interstate_numerator_hartree_per_bohr, dtype=float
    )
    root_gradients = np.asarray(
        central.manifold.total_gradients_hartree_per_bohr[:2], dtype=float
    )
    centered = coordinates - np.mean(coordinates, axis=0)
    return {
        "system": case.name,
        "atoms": len(case.atoms),
        "charge": case.charge,
        "multiplicity": case.multiplicity,
        "selected_configurations": int(reference_amplitudes.shape[1]),
        "roots": int(reference_amplitudes.shape[0]),
        "gap_hartree": float(central.energy_gap_hartree),
        "finite_difference_step_angstrom": step_angstrom,
        "gradient_directional_max_residual_hartree_per_angstrom": float(
            np.max(np.abs(analytic_energy - numerical_energy))
        ),
        "directional_hessian": {
            "finite_difference_step_angstrom": hessian_step_angstrom,
            "from_analytic_gradient_hartree_per_bohr2": (
                projected_gradient_hessian.tolist()
            ),
            "from_energy_hartree_per_bohr2": projected_energy_hessian.tolist(),
            "maximum_absolute_residual_hartree_per_bohr2": float(
                np.max(
                    np.abs(projected_gradient_hessian - projected_energy_hessian)
                )
            ),
        },
        "interstate_numerator": {
            "analytic_hartree_per_angstrom": analytic_numerator,
            "finite_difference_hartree_per_angstrom": None,
            "absolute_residual_hartree_per_angstrom": None,
            "reference": "operator-level finite difference reported separately",
        },
        "derivative_coupling": {
            "analytic_per_angstrom": analytic_derivative_coupling,
            "finite_difference_per_angstrom": None,
            "absolute_residual_per_angstrom": None,
        },
        "rigid_motion": {
            "translation_norm_hartree_per_bohr": float(
                np.linalg.norm(np.sum(numerator, axis=0))
            ),
            "torque_norm_hartree": float(
                np.linalg.norm(np.sum(np.cross(centered, numerator), axis=0))
            ),
            "root_gradient_translation_max_norm_hartree_per_bohr": float(
                np.max(np.linalg.norm(np.sum(root_gradients, axis=1), axis=1))
            ),
            "root_gradient_torque_max_norm_hartree": float(
                np.max(
                    np.linalg.norm(
                        np.sum(np.cross(centered[None, :, :], root_gradients), axis=1),
                        axis=1,
                    )
                )
            ),
        },
        "timing": {
            "energy_gradient_median_seconds": float(np.median(gradient_times)),
            "coupling_increment_median_seconds": float(np.median(coupling_times)),
            "coupling_to_energy_gradient_ratio": float(
                np.median(coupling_times) / np.median(gradient_times)
            ),
            "repeats": repeats,
        },
    }


def _tracking_restart_record(directory: Path) -> dict[str, object]:
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    case = next(item for item in CASES if item.name == "ethylene")
    coordinates = np.asarray(case.coordinates, dtype=float)
    direction = _tr_free_direction(coordinates)
    points = tuple(coordinates + scale * direction for scale in (0.0, 0.001, 0.002, 0.003))
    uninterrupted = MatrixGFN2Session(
        case.atoms,
        charge=case.charge,
        multiplicity=case.multiplicity,
        population_analysis="never",
    )
    results = []
    for point in points:
        results.append(
            uninterrupted.evaluate_sf_tda_coupling(
                point,
                state_ids=(1, 2),
                roots=6,
                minimum_principal_overlap=0.50,
                ambiguity_margin=0.005,
            )
        )
    checkpoint_source = MatrixGFN2Session(
        case.atoms,
        charge=case.charge,
        multiplicity=case.multiplicity,
        population_analysis="never",
    )
    for point in points[:3]:
        checkpoint_source.evaluate_sf_tda_coupling(
            point,
            state_ids=(1, 2),
            roots=6,
            minimum_principal_overlap=0.50,
            ambiguity_margin=0.005,
        )
    checkpoint = checkpoint_source.write_sf_tda_tracking_checkpoint(
        directory / "sf-tda-tracking.json"
    )
    restarted = MatrixGFN2Session(
        case.atoms,
        charge=case.charge,
        multiplicity=case.multiplicity,
        population_analysis="never",
    )
    restarted.load_sf_tda_tracking_checkpoint(checkpoint)
    resumed = restarted.evaluate_sf_tda_coupling(
        points[-1],
        state_ids=(1, 2),
        roots=6,
        minimum_principal_overlap=0.50,
        ambiguity_margin=0.005,
    )
    reference = results[-1]
    return {
        "system": "ethylene",
        "points": len(points),
        "minimum_principal_overlap": float(
            min(
                item.subspace_match.minimum_principal_overlap
                for item in results[1:]
            )
        ),
        "state_ids": list(resumed.state_ids),
        "restart_state_ids_equal": resumed.state_ids == reference.state_ids,
        "restart_energy_max_residual_hartree": float(
            np.max(np.abs(resumed.energies_hartree - reference.energies_hartree))
        ),
        "restart_interstate_max_residual_hartree_per_bohr": float(
            np.max(
                np.abs(
                    resumed.interstate_numerator_hartree_per_bohr
                    - reference.interstate_numerator_hartree_per_bohr
                )
            )
        ),
    }


def _operator_coupling_finite_difference() -> dict[str, float]:
    """Independent eigenvector finite difference for the coupling algebra."""

    from matrix_gfn2 import (
        PairPackedSFTDAContribution,
        PairPackedSFTDADerivativeKernel,
        SFTDAResult,
        sf_tda_interstate_coupling,
    )

    coordinate = 0.27
    off_diagonal = 0.13
    slope = 0.8
    matrix = np.asarray(
        ((slope * coordinate, off_diagonal), (off_diagonal, -slope * coordinate))
    )
    derivative = np.asarray((((slope, 0.0), (0.0, -slope)),))

    def solve(value: np.ndarray) -> SFTDAResult:
        energies, vectors = np.linalg.eigh(value)
        return SFTDAResult(energies, vectors.T, np.zeros(2), 1, True)

    kernel = PairPackedSFTDADerivativeKernel(
        1,
        2,
        tuple(
            PairPackedSFTDAContribution(
                name,
                lambda direction, scale=0.25: scale
                * np.einsum("q,qij->ij", direction, derivative),
                lambda left, right, scale=0.25: scale
                * np.einsum("i,qij,j->q", left, derivative, right),
                lambda root, direction: np.zeros(1),
            )
            for name in ("ao", "scc_multipole", "embedding", "orbital_adjoint")
        ),
    )
    reference = solve(matrix)
    analytic = sf_tda_interstate_coupling(
        reference,
        kernel,
        0,
        1,
        reference_amplitudes=reference.amplitudes,
    )
    step = 1.0e-6
    displaced = []
    for shift in (-step, step):
        root = solve(matrix + shift * derivative[0]).amplitudes[1].copy()
        if np.dot(root, reference.amplitudes[1]) < 0.0:
            root *= -1.0
        displaced.append(root)
    numerical = float(
        np.dot(
            reference.amplitudes[0],
            (displaced[1] - displaced[0]) / (2.0 * step),
        )
    )
    value = float(analytic.derivative_coupling_per_bohr[0])
    return {
        "step": step,
        "analytic": value,
        "finite_difference": numerical,
        "absolute_residual": abs(value - numerical),
    }


def _tracking_exchange_stress() -> dict[str, object]:
    """Exercise an exact root exchange followed by an intrablock rotation."""

    from matrix_apoc import StateFingerprint, follow_state_subspace

    representation = "qualification-transition-density.v1"
    first = np.asarray((1.0, 0.0, 0.0, 0.0))
    second = np.asarray((0.0, 1.0, 0.0, 0.0))
    reference = (
        StateFingerprint(1, first, representation),
        StateFingerprint(2, second, representation),
    )
    exchanged = (
        StateFingerprint(1, second, representation),
        StateFingerprint(2, first, representation),
        StateFingerprint(3, np.asarray((0.0, 0.0, 1.0, 0.0)), representation),
    )
    selected, exchange = follow_state_subspace(reference, exchanged, strict=True)
    angle = np.deg2rad(37.0)
    rotated = (
        StateFingerprint(
            1, np.cos(angle) * first + np.sin(angle) * second, representation
        ),
        StateFingerprint(
            2, -np.sin(angle) * first + np.cos(angle) * second, representation
        ),
        StateFingerprint(3, np.asarray((0.0, 0.0, 1.0, 0.0)), representation),
    )
    _, rotation = follow_state_subspace(selected, rotated, strict=True)
    return {
        "root_exchange_continuous": exchange.continuous,
        "root_exchange_minimum_principal_overlap": exchange.minimum_principal_overlap,
        "rotation_degrees": 37.0,
        "rotation_continuous": rotation.continuous,
        "rotation_minimum_principal_overlap": rotation.minimum_principal_overlap,
        "selected_state_ids": list(exchange.candidate_state_ids),
    }


def _meci_record(directory: Path, case: MECICase) -> dict[str, object]:
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import (
        SFTDAMECIProtocol,
        coordinate_model_from_xyzin,
        optimize_sf_tda_meci,
    )
    from matrix_smith import write_gicforge_build_sections

    xyz = directory / f"{case.name}.xyz"
    lines = [str(len(case.atoms)), f"{case.motif} MECI seed"]
    lines.extend(
        f"{atom} {x:.10f} {y:.10f} {z:.10f}"
        for atom, (x, y, z) in zip(case.atoms, case.coordinates, strict=True)
    )
    xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
    xyzin = directory / f"{case.name}.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin, cartesian_symmetrization="retain")
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    coordinates = coordinate_model_from_xyzin(
        xyzin, kind="sycart", task_regime="CONICAL_INTERSECTION"
    )
    protocol = SFTDAMECIProtocol(
        (1, 2),
        roots=6,
        maximum_iterations=int(case.maximum_iterations),
        gap_tolerance_hartree=float(case.gap_tolerance_hartree),
        seam_gradient_tolerance=float(case.seam_tolerance_hartree_per_bohr),
        minimum_principal_overlap=0.30,
        ambiguity_margin=0.0005,
        maximum_step=float(case.maximum_step),
    )
    started = time.perf_counter()
    result = optimize_sf_tda_meci(
        xyzin,
        run_dir=directory / f"meci-{case.name}",
        coordinate_model=coordinates,
        state_ids=(1, 2),
        charge=0,
        multiplicity=3,
        protocol=protocol,
    )
    elapsed = time.perf_counter() - started
    return {
        "system": case.name,
        "reference_motif": case.motif,
        "literature_doi": case.literature_doi,
        "coordinate_system": "SYCART",
        "converged": result.converged,
        "iterations": len(result.iterations),
        "initial_gap_hartree": float(result.iterations[0].gap_hartree),
        "final_gap_hartree": float(result.gap_hartree),
        "final_seam_gradient_inf_norm_hartree_per_bohr": float(
            result.iterations[-1].seam_gradient_inf_norm
        ),
        "branching_rank": int(result.iterations[-1].branching_rank),
        "gap_tolerance_hartree": float(case.gap_tolerance_hartree),
        "seam_tolerance_hartree_per_bohr": float(
            case.seam_tolerance_hartree_per_bohr
        ),
        "elapsed_seconds": elapsed,
        "trace": [
            {
                "iteration": item.iteration,
                "gap_hartree": item.gap_hartree,
                "seam_gradient_inf_norm": item.seam_gradient_inf_norm,
                "step_norm": item.step_norm,
            }
            for item in result.iterations
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/science/data/sf-tda-meci-qualification-v1.json"),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--step", type=float)
    arguments = parser.parse_args()
    if arguments.repeats < 1 or (
        arguments.step is not None and arguments.step <= 0.0
    ):
        raise SystemExit("repeats and finite-difference step must be positive")
    with tempfile.TemporaryDirectory(prefix="matrix-sf-tda-meci-") as scratch:
        directory = Path(scratch)
        records = [
            _case_record(
                case,
                arguments.repeats,
                (
                    case.finite_difference_step_angstrom
                    if arguments.step is None
                    else arguments.step
                ),
            )
            for case in CASES
        ]
        meci_records = [_meci_record(directory, case) for case in MECI_CASES]
        document = {
            "schema": SCHEMA,
            "model": "SF-TDA-MATRIX-GFN2-R.v1",
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "timing_policy": "one process; persistent calculator; median wall time",
            "corpus": records,
            "operator_coupling_finite_difference": _operator_coupling_finite_difference(),
            "tracking_exchange_stress": _tracking_exchange_stress(),
            "tracking_restart": _tracking_restart_record(directory),
            "meci": meci_records[0],
            "meci_corpus": meci_records,
            "external_reference": {
                "energy_parity": "matrix.sf_tda.external_parity.v1; 67 roots",
                "analytic_nonadiabatic_coupling": "not available in the external sTDA program",
                "geometry_comparison_policy": (
                    "qualitative motif comparison only; distinct electronic "
                    "Hamiltonians do not define a numerical geometry-parity target"
                ),
            },
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
