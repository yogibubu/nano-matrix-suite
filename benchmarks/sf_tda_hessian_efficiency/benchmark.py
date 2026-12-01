#!/usr/bin/env python3
"""Efficiency audit for the analytic matrix-free SF-TDA Hessian action.

The benchmark separates three questions that must not be conflated.

1. At fixed localized selected space, how does one analytic Hessian--vector
   product scale with the number of nuclear degrees of freedom?
2. How does the cost of one analytic action compare with one analytic gradient,
   and with the ``2 D`` gradients required by a complete central-difference
   Hessian for ``D`` vibrational degrees of freedom?
3. At fixed nuclear dimension, how do the same costs scale with the selected
   TDA configuration-space dimension?
4. How does one directly timed complete analytic Hessian compare with the
   ``2 D`` gradient cost, without estimating its time from individual actions?

The controlled Hamiltonian has an exact analytic first and second derivative,
so the timing audit also reports the numerical finite-difference residual.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import numpy as np

from matrix_gfn2 import (
    PairPackedSFTDAContribution,
    PairPackedSFTDADerivativeKernel,
    PairPackedSFTDAFusedActions,
    SFTDAHessianOperator,
    SFTDAResult,
)


CONTRIBUTIONS = ("ao", "scc_multipole", "embedding", "orbital_adjoint")


def _fused_actions(
    first_weights: tuple[np.ndarray, ...],
    second_weights: tuple[np.ndarray, ...],
    matrices: np.ndarray,
) -> PairPackedSFTDAFusedActions:
    first = np.ascontiguousarray(np.stack(first_weights))
    second = np.ascontiguousarray(np.stack(second_weights))
    matrix_stack = np.ascontiguousarray(matrices)

    def matrix_direction(direction: np.ndarray) -> np.ndarray:
        return np.tensordot(first @ direction, matrix_stack, axes=(0, 0))

    def hessian_terms(
        root: np.ndarray, response: np.ndarray, direction: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        images = matrix_stack @ np.column_stack((response, root))
        contractions = np.einsum("i,kiq->kq", root, images, optimize=True)
        explicit = direction * (second.T @ contractions[:, 1])
        relaxation = first.T @ contractions[:, 0]
        return explicit, relaxation

    return PairPackedSFTDAFusedActions(
        matrix_direction, hessian_terms, symmetric_by_construction=True
    )


class _DenseReferenceOperator:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=float)
        self.size = int(self.matrix.shape[0])
        self.diagonal_hartree = np.diag(self.matrix).copy()

    def apply(self, vector: np.ndarray) -> np.ndarray:
        return self.matrix @ vector


class _FactorizedReferenceOperator:
    def __init__(self, diagonal: np.ndarray, factors: np.ndarray) -> None:
        self.diagonal_hartree = np.asarray(diagonal, dtype=float)
        self.factors = np.asarray(factors, dtype=float)
        self.size = len(self.diagonal_hartree)

    def apply(self, vector: np.ndarray) -> np.ndarray:
        return self.diagonal_hartree * vector + 0.08 * self.factors @ (
            self.factors.T @ vector
        )


def _cpu_name() -> str:
    try:
        value = subprocess.check_output(
            ("sysctl", "-n", "machdep.cpu.brand_string"), text=True
        ).strip()
        if value:
            return value
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def _problem(
    atoms: int,
    selected_dimension: int,
    seed: int,
    *,
    fused: bool = True,
) -> tuple[SFTDAHessianOperator, callable, np.ndarray]:
    rng = np.random.default_rng(seed)
    nuclear_dimension = 3 * int(atoms) - 6
    diagonal = np.linspace(0.4, 2.0, selected_dimension)
    matrix = np.diag(diagonal)
    result = SFTDAResult(
        diagonal,
        np.eye(selected_dimension),
        np.zeros(selected_dimension),
        iterations=1,
        converged=True,
    )

    first_weights = tuple(
        rng.normal(scale=1.0e-2, size=nuclear_dimension) for _ in CONTRIBUTIONS
    )
    second_weights = tuple(
        rng.normal(scale=2.0e-3, size=nuclear_dimension) for _ in CONTRIBUTIONS
    )
    matrices = []
    for _ in CONTRIBUTIONS:
        factor = rng.normal(size=(selected_dimension, min(4, selected_dimension)))
        contribution = factor @ factor.T
        contribution /= np.linalg.norm(contribution)
        matrices.append(contribution)

    matrix_stack = np.ascontiguousarray(np.stack(matrices))
    matrices = tuple(matrix_stack[index] for index in range(len(CONTRIBUTIONS)))
    contributions = []
    for name, first, second, contribution in zip(
        CONTRIBUTIONS, first_weights, second_weights, matrices, strict=True
    ):
        contributions.append(
            PairPackedSFTDAContribution(
                name,
                lambda direction, first=first, contribution=contribution: (
                    float(first @ direction) * contribution
                ),
                lambda left, right, first=first, contribution=contribution: (
                    first * float(left @ contribution @ right)
                ),
                lambda root, direction, second=second, contribution=contribution: (
                    second * direction * float(root @ contribution @ root)
                ),
            )
        )

    kernel = PairPackedSFTDADerivativeKernel(
        nuclear_dimension,
        selected_dimension,
        contributions,
        fused_actions=(
            _fused_actions(first_weights, second_weights, matrix_stack)
            if fused
            else None
        ),
    )
    operator = SFTDAHessianOperator(
        _DenseReferenceOperator(matrix),
        result,
        None,
        None,
        derivative_kernel=kernel,
        response_tolerance=1.0e-10,
    )

    def gradient(coordinates: np.ndarray) -> np.ndarray:
        displaced = matrix.copy()
        for first, second, contribution in zip(
            first_weights, second_weights, matrices, strict=True
        ):
            coefficient = float(
                first @ coordinates + 0.5 * np.dot(second * coordinates, coordinates)
            )
            displaced += coefficient * contribution
        _, eigenvectors = np.linalg.eigh(displaced)
        root = eigenvectors[:, 0]
        return sum(
            (first + second * coordinates) * float(root @ contribution @ root)
            for first, second, contribution in zip(
                first_weights, second_weights, matrices, strict=True
            )
        )

    direction = rng.normal(size=nuclear_dimension)
    direction /= np.linalg.norm(direction)
    return operator, gradient, direction


def _coupled_response_problem(
    selected_dimension: int,
    seed: int,
) -> tuple[SFTDAHessianOperator, SFTDAHessianOperator, np.ndarray]:
    rng = np.random.default_rng(seed)
    nuclear_dimension = 24
    diagonal = np.linspace(0.4, 2.0, selected_dimension)
    factors = rng.normal(size=(selected_dimension, 8)) / np.sqrt(selected_dimension)
    dense = np.diag(diagonal) + 0.08 * factors @ factors.T
    energies, eigenvectors = np.linalg.eigh(dense)
    roots = min(17, selected_dimension)
    result = SFTDAResult(
        energies[:roots],
        eigenvectors[:, :roots].T,
        np.zeros(roots),
        iterations=1,
        converged=True,
    )
    matrices = []
    for _ in CONTRIBUTIONS:
        factor = rng.normal(size=(selected_dimension, min(4, selected_dimension)))
        contribution = factor @ factor.T
        contribution /= np.linalg.norm(contribution)
        matrices.append(contribution)
    first_weights = tuple(
        rng.normal(scale=1.0e-2, size=nuclear_dimension) for _ in CONTRIBUTIONS
    )
    second_weights = tuple(
        rng.normal(scale=2.0e-3, size=nuclear_dimension) for _ in CONTRIBUTIONS
    )
    matrix_stack = np.ascontiguousarray(np.stack(matrices))
    matrices = tuple(matrix_stack[index] for index in range(len(CONTRIBUTIONS)))
    contributions = tuple(
        PairPackedSFTDAContribution(
            name,
            lambda direction, first=first, contribution=contribution: (
                float(first @ direction) * contribution
            ),
            lambda left, right, first=first, contribution=contribution: (
                first * float(left @ contribution @ right)
            ),
            lambda root, direction, second=second, contribution=contribution: (
                second * direction * float(root @ contribution @ root)
            ),
        )
        for name, first, second, contribution in zip(
            CONTRIBUTIONS, first_weights, second_weights, matrices, strict=True
        )
    )
    kernel = PairPackedSFTDADerivativeKernel(
        nuclear_dimension,
        selected_dimension,
        contributions,
        fused_actions=_fused_actions(first_weights, second_weights, matrix_stack),
    )
    reference = _FactorizedReferenceOperator(diagonal, factors)
    plain = SFTDAHessianOperator(
        reference,
        result,
        None,
        None,
        derivative_kernel=kernel,
        response_tolerance=1.0e-10,
        response_deflation_roots=0,
        response_diagonal_preconditioning=False,
    )
    optimized = SFTDAHessianOperator(
        reference,
        result,
        None,
        None,
        derivative_kernel=kernel,
        response_tolerance=1.0e-10,
    )
    direction = rng.normal(size=nuclear_dimension)
    direction /= np.linalg.norm(direction)
    return plain, optimized, direction


def _median_seconds(function: callable, repeats: int) -> float:
    function()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - started) * 1.0e-9)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--step", type=float, default=1.0e-4)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()

    nuclear_records = []
    atom_counts = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
    for index, atoms in enumerate(atom_counts):
        operator, gradient, direction = _problem(atoms, 20, 3100 + index)
        elapsed = _median_seconds(lambda: operator.matvec(direction), options.repeats)
        zero = np.zeros(3 * atoms - 6)
        gradient_seconds = _median_seconds(lambda: gradient(zero), options.repeats)
        nuclear_dimension = 3 * atoms - 6
        nuclear_records.append(
            {
                "atoms": atoms,
                "nuclear_dimension": nuclear_dimension,
                "selected_dimension": 20,
                "gradient_seconds": gradient_seconds,
                "analytic_hessian_action_seconds": elapsed,
                "hessian_action_over_gradient": elapsed / gradient_seconds,
                "finite_difference_complete_hessian_projected_seconds": (
                    2 * nuclear_dimension * gradient_seconds
                ),
            }
        )

    selected_records = []
    fusion_records = []
    atoms = 304
    step = float(options.step)
    for index, selected_dimension in enumerate((128, 256, 512, 1024)):
        operator, gradient, direction = _problem(
            atoms, selected_dimension, 4100 + index
        )
        analytic = operator.matvec(direction)

        def finite_difference() -> np.ndarray:
            return (
                gradient(step * direction) - gradient(-step * direction)
            ) / (2.0 * step)

        numerical = finite_difference()
        analytic_seconds = _median_seconds(
            lambda: operator.matvec(direction), options.repeats
        )
        zero = np.zeros(3 * atoms - 6)
        gradient_seconds = _median_seconds(lambda: gradient(zero), options.repeats)
        finite_difference_seconds = _median_seconds(
            finite_difference, options.repeats
        )
        nuclear_dimension = 3 * atoms - 6
        selected_records.append(
            {
                "atoms": atoms,
                "nuclear_dimension": nuclear_dimension,
                "selected_dimension": selected_dimension,
                "gradient_seconds": gradient_seconds,
                "analytic_hessian_action_seconds": analytic_seconds,
                "hessian_action_over_gradient": analytic_seconds / gradient_seconds,
                "central_difference_two_gradients_seconds": finite_difference_seconds,
                "finite_difference_over_analytic": (
                    finite_difference_seconds / analytic_seconds
                ),
                "finite_difference_complete_hessian_projected_seconds": (
                    2 * nuclear_dimension * gradient_seconds
                ),
                "maximum_residual_hartree_per_bohr2": float(
                    np.max(np.abs(analytic - numerical))
                ),
            }
        )
        fallback, _, fallback_direction = _problem(
            atoms, selected_dimension, 4100 + index, fused=False
        )
        fallback_action = fallback.matvec(fallback_direction)
        fallback_seconds = _median_seconds(
            lambda: fallback.matvec(fallback_direction), options.repeats
        )
        fusion_records.append(
            {
                "selected_dimension": selected_dimension,
                "separate_kernel_seconds": fallback_seconds,
                "fused_kernel_seconds": analytic_seconds,
                "speedup": fallback_seconds / analytic_seconds,
                "maximum_hessian_action_difference": float(
                    np.max(np.abs(fallback_action - analytic))
                ),
            }
        )

    complete_hessian_records = []
    selected_dimension = 1024
    for index, atoms in enumerate((4, 6, 8, 10)):
        operator, gradient, direction = _problem(
            atoms, selected_dimension, 5100 + index
        )
        nuclear_dimension = 3 * atoms - 6
        zero = np.zeros(nuclear_dimension)
        gradient_seconds = _median_seconds(lambda: gradient(zero), options.repeats)
        hessian = operator.materialize(symmetrize=False)
        hessian_seconds = _median_seconds(
            lambda: operator.materialize(symmetrize=False), options.repeats
        )
        finite_difference_seconds = 2 * nuclear_dimension * gradient_seconds
        complete_hessian_records.append(
            {
                "atoms": atoms,
                "nuclear_dimension": nuclear_dimension,
                "selected_dimension": selected_dimension,
                "gradient_seconds": gradient_seconds,
                "analytic_complete_hessian_seconds": hessian_seconds,
                "analytic_hessian_over_gradient": hessian_seconds / gradient_seconds,
                "finite_difference_projected_seconds": finite_difference_seconds,
                "finite_difference_over_analytic": (
                    finite_difference_seconds / hessian_seconds
                ),
                "maximum_reciprocity_residual_hartree_per_bohr2": float(
                    np.max(np.abs(hessian - hessian.T))
                ),
            }
        )

    coupled_response_records = []
    for index, selected_dimension in enumerate((128, 256, 512, 1024)):
        plain, optimized, direction = _coupled_response_problem(
            selected_dimension, 6100 + index
        )
        plain_result = plain.directional_result(direction)
        optimized_result = optimized.directional_result(direction)
        plain_seconds = _median_seconds(
            lambda: plain.matvec(direction), options.repeats
        )
        optimized_seconds = _median_seconds(
            lambda: optimized.matvec(direction), options.repeats
        )
        coupled_response_records.append(
            {
                "selected_dimension": selected_dimension,
                "retained_roots": len(optimized.result.excitation_energies_hartree),
                "plain_seconds": plain_seconds,
                "optimized_seconds": optimized_seconds,
                "speedup": plain_seconds / optimized_seconds,
                "plain_iterations": plain_result.response_iterations,
                "optimized_iterations": optimized_result.response_iterations,
                "optimized_response_residual": optimized_result.response_residual_norm,
                "maximum_hessian_action_difference": float(
                    np.max(
                        np.abs(
                            plain_result.total_hessian_vector_hartree_per_bohr2
                            - optimized_result.total_hessian_vector_hartree_per_bohr2
                        )
                    )
                ),
            }
        )

    asymptotic_nuclear = nuclear_records[-5:]
    log_dimensions = np.log(
        [record["nuclear_dimension"] for record in asymptotic_nuclear]
    )
    log_times = np.log(
        [record["analytic_hessian_action_seconds"] for record in asymptotic_nuclear]
    )
    pair_slopes = [
        (log_times[right] - log_times[left])
        / (log_dimensions[right] - log_dimensions[left])
        for left in range(len(asymptotic_nuclear))
        for right in range(left + 1, len(asymptotic_nuclear))
    ]
    nuclear_exponent = float(np.median(pair_slopes))
    payload = {
        "schema": "matrix.sf_tda.hessian_efficiency.v1",
        "hardware": {
            "cpu": _cpu_name(),
            "architecture": platform.machine(),
            "threads": 1,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "protocol": {
            "nuclear_scaling": (
                "fixed 20-configuration local TDA root; four mandatory derivative "
                "contributions; shifted-diagonal right preconditioning and locked-root "
                "deflation; one persistent analytic Hessian action; robust log-log "
                "Theil-Sen exponent over the five largest dimensions"
            ),
            "finite_difference": (
                "same analytic model and direction; two independently diagonalized "
                "displaced root gradients; central step 1e-4; complete numerical "
                "Hessian cost defined as 2 D gradients"
            ),
        },
        "asymptotic_nuclear_time_exponent": nuclear_exponent,
        "nuclear_scaling": nuclear_records,
        "selected_space_comparison": selected_records,
        "directional_kernel_fusion_audit": fusion_records,
        "direct_complete_hessian_comparison": complete_hessian_records,
        "coupled_response_preconditioner_audit": coupled_response_records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
