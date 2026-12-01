"""Backward selected VCI starting from a second-order dressed space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .effective import (
    CanonicalWaveOperator,
    canonical_wave_operator,
    external_property_strength_scores,
    second_order_effective_property,
    _dense, _diagonal,
)
from .operators import ProductOperator


@dataclass(frozen=True)
class DressedSelectionSettings:
    roots: int = 4
    maximum_iterations: int = 30
    promotion_batch: int = 8
    energy_score_threshold_cm: float = 1.0e-3
    wavefunction_weight_threshold: float = 1.0e-7
    property_strength_threshold: float = 1.0e-8
    energy_convergence_cm: float = 1.0e-5
    denominator_floor_cm: float = 1.0e-4

    def validate(self) -> None:
        if min(self.roots, self.maximum_iterations, self.promotion_batch) < 1:
            raise ValueError("roots, iterations, and promotion batch must be positive")
        if min(
            self.energy_score_threshold_cm,
            self.wavefunction_weight_threshold,
            self.property_strength_threshold,
            self.energy_convergence_cm,
        ) < 0.0:
            raise ValueError("PDVCI thresholds must be nonnegative")
        if self.denominator_floor_cm <= 0.0:
            raise ValueError("PDVCI denominator floor must be positive")


@dataclass(frozen=True)
class DressedIteration:
    iteration: int
    variational_size: int
    external_size: int
    energies_cm: np.ndarray
    maximum_external_energy_score_cm: float
    maximum_external_wavefunction_weight: float
    maximum_external_property_strength: float
    promoted_states: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class DressedSelectionResult:
    states: tuple[tuple[int, ...], ...]
    variational_indices: tuple[int, ...]
    energies_cm: np.ndarray
    variational_eigenvectors: np.ndarray
    approximate_wavefunctions: np.ndarray
    external_amplitudes: np.ndarray
    wave_operator: CanonicalWaveOperator
    iterations: tuple[DressedIteration, ...]
    converged: bool


def _safe_denominators(values: np.ndarray, floor: float) -> np.ndarray:
    sign = np.where(values < 0.0, -1.0, 1.0)
    return np.where(np.abs(values) < floor, sign * floor, values)


def _dressed_problem(
    hamiltonian: np.ndarray,
    selected: np.ndarray,
    external: np.ndarray,
    roots: int,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hpp = _dense(hamiltonian[np.ix_(selected, selected)])
    diagonal = _diagonal(hamiltonian)
    dressed = np.array(hpp, copy=True)
    for position, alpha in enumerate(external):
        coupling = _dense(hamiltonian[selected, alpha]).reshape(-1)
        denominators = _safe_denominators(diagonal[selected] - diagonal[alpha], floor)
        delta = 0.5 * np.outer(coupling, coupling.conjugate()) * (
            1.0 / denominators[:, None] + 1.0 / denominators[None, :]
        )
        dressed += delta
    values, vectors = np.linalg.eigh(dressed)
    count = min(roots, len(values))
    values, vectors = values[:count], vectors[:, :count]
    wave_operator = canonical_wave_operator(
        hamiltonian, selected, external, denominator_floor=floor,
    )
    amplitudes = (wave_operator.first + wave_operator.second) @ vectors
    energy_scores = np.empty(len(external))
    for position, alpha in enumerate(external):
        coupling = _dense(hamiltonian[selected, alpha]).reshape(-1)
        denominators = _safe_denominators(diagonal[selected] - diagonal[alpha], floor)
        left = vectors.conjugate().T @ coupling
        right = vectors.conjugate().T @ (coupling / denominators)
        energy_scores[position] = np.max(abs(np.real(left * right.conjugate())))
    wavefunction_scores = (
        np.max(abs(amplitudes) ** 2, axis=1) if amplitudes.size else np.zeros(len(external))
    )
    return values, vectors, amplitudes, energy_scores, wavefunction_scores


def solve_dressed_selected_vci(
    hamiltonian: ProductOperator,
    states: tuple[tuple[int, ...], ...],
    initial_states: tuple[tuple[int, ...], ...],
    *,
    settings: DressedSelectionSettings = DressedSelectionSettings(),
    selection_properties: tuple[ProductOperator, ...] = (),
) -> DressedSelectionResult:
    """Promote states selected by energy, wave-function, or property errors."""
    settings.validate()
    if len(set(states)) != len(states):
        raise ValueError("candidate product states must be unique")
    lookup = {state: index for index, state in enumerate(states)}
    if not initial_states:
        raise ValueError("the initial variational space cannot be empty")
    if any(state not in lookup for state in initial_states):
        raise ValueError("every initial state must belong to the candidate space")
    matrix = hamiltonian.sparse_matrix(states)
    property_matrices = tuple(
        operator.sparse_matrix(states)
        for operator in selection_properties
    )
    if any(
        len(operator.modes) != len(hamiltonian.modes)
        or any(left is not right for left, right in zip(operator.modes, hamiltonian.modes))
        for operator in selection_properties
    ):
        raise ValueError("selection properties and Hamiltonian must use the same modes")
    selected_set = {lookup[state] for state in initial_states}
    history: list[DressedIteration] = []
    previous: np.ndarray | None = None
    converged = False
    final = None
    for iteration in range(settings.maximum_iterations):
        selected = np.array(sorted(selected_set), dtype=int)
        external = np.array([i for i in range(len(states)) if i not in selected_set], dtype=int)
        values, vectors, amplitudes, energy_scores, wavefunction_scores = _dressed_problem(
            matrix, selected, external, settings.roots, settings.denominator_floor_cm,
        )
        property_scores = external_property_strength_scores(
            matrix,
            property_matrices,
            selected,
            external,
            vectors,
            denominator_floor=settings.denominator_floor_cm,
        )
        significant = np.flatnonzero(
            (energy_scores >= settings.energy_score_threshold_cm)
            | (wavefunction_scores >= settings.wavefunction_weight_threshold)
            | (property_scores >= settings.property_strength_threshold)
        )
        ordering = sorted(
            significant,
            key=lambda position: (
                -max(
                    energy_scores[position] / max(settings.energy_score_threshold_cm, 1e-300),
                    wavefunction_scores[position]
                    / max(settings.wavefunction_weight_threshold, 1e-300),
                    property_scores[position]
                    / max(settings.property_strength_threshold, 1e-300),
                ),
                states[external[position]],
            ),
        )
        promote_positions = ordering[: settings.promotion_batch]
        promoted = tuple(states[external[position]] for position in promote_positions)
        delta = np.inf if previous is None or len(previous) != len(values) else np.max(
            abs(values - previous)
        )
        history.append(DressedIteration(
            iteration=iteration,
            variational_size=len(selected),
            external_size=len(external),
            energies_cm=values.copy(),
            maximum_external_energy_score_cm=float(max(energy_scores, default=0.0)),
            maximum_external_wavefunction_weight=float(max(wavefunction_scores, default=0.0)),
            maximum_external_property_strength=float(max(property_scores, default=0.0)),
            promoted_states=promoted,
        ))
        final = (selected, external, values, vectors, amplitudes)
        if not promoted and delta <= settings.energy_convergence_cm:
            converged = True
            break
        if not promoted:
            converged = True
            break
        selected_set.update(external[position] for position in promote_positions)
        previous = values
    if final is None:
        raise RuntimeError("PDVCI selection produced no iteration")
    selected, external, values, vectors, amplitudes = final
    final_selected = np.array(sorted(selected_set), dtype=int)
    if not np.array_equal(selected, final_selected):
        selected = final_selected
        external = np.array(
            [i for i in range(len(states)) if i not in selected_set], dtype=int
        )
        values, vectors, amplitudes, _, _ = _dressed_problem(
            matrix,
            selected,
            external,
            settings.roots,
            settings.denominator_floor_cm,
        )
    wave_operator = canonical_wave_operator(
        matrix,
        selected,
        external,
        denominator_floor=settings.denominator_floor_cm,
    )
    approximate = wave_operator.embedding(len(states)) @ vectors
    amplitudes = (wave_operator.first + wave_operator.second) @ vectors
    return DressedSelectionResult(
        states=states,
        variational_indices=tuple(int(index) for index in selected),
        energies_cm=values,
        variational_eigenvectors=vectors,
        approximate_wavefunctions=approximate,
        external_amplitudes=amplitudes,
        wave_operator=wave_operator,
        iterations=tuple(history),
        converged=converged,
    )


def dressed_transition_matrix(
    property_operator: ProductOperator,
    result: DressedSelectionResult,
) -> np.ndarray:
    """Evaluate a property with the normalized perturbatively dressed states."""
    operator = property_operator.sparse_matrix(result.states)
    effective = second_order_effective_property(operator, result.wave_operator)
    vectors = result.variational_eigenvectors
    return np.real_if_close(vectors.conjugate().T @ effective @ vectors)
