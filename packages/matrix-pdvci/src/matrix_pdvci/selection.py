"""Backward selected VCI starting from a second-order dressed space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .effective import (
    CanonicalWaveOperator,
)
from .operators import ProductOperator
from .symmetry import ProductSymmetry
from .targeted import target_problem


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
    workers: int = 0  # automatic, at most four native scoring threads
    maximum_external_amplitude: float = 0.25
    maximum_variational_size: int | None = None

    def validate(self) -> None:
        from numbers import Integral
        for name in ("roots", "maximum_iterations", "promotion_batch", "workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if name == "workers" else 1):
                raise ValueError(f"{name} must be an integer in its allowed range")
        if self.maximum_variational_size is not None and (
                isinstance(self.maximum_variational_size, bool)
                or not isinstance(self.maximum_variational_size, Integral)
                or self.maximum_variational_size < 1):
            raise ValueError("maximum variational size must be a positive integer")
        for name in (
            "energy_score_threshold_cm", "wavefunction_weight_threshold",
            "property_strength_threshold", "energy_convergence_cm",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError("PDVCI thresholds must be finite and nonnegative")
        if not np.isfinite(self.maximum_external_amplitude) or not 0 < self.maximum_external_amplitude < 1:
            raise ValueError("maximum external amplitude must lie between zero and one")
        if not np.isfinite(self.denominator_floor_cm) or self.denominator_floor_cm <= 0:
            raise ValueError("PDVCI denominator floor must be finite and positive")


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
    resonance_promoted_states: tuple[tuple[int, ...], ...] = ()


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
    root_symmetries: tuple = ()
    symmetry: ProductSymmetry | None = None
    symmetry_residuals: tuple = ()


def solve_dressed_selected_vci(
    hamiltonian: ProductOperator | np.ndarray,
    states: tuple[tuple[int, ...], ...],
    initial_states: tuple[tuple[int, ...], ...],
    *,
    settings: DressedSelectionSettings = DressedSelectionSettings(),
    selection_properties: tuple[ProductOperator | np.ndarray, ...] = (),
    symmetry: ProductSymmetry | None = None,
) -> DressedSelectionResult:
    """Promote products using the existing energy/wave/property selector.

    A resident dense Hamiltonian and corresponding property matrices may be
    supplied in the exact order of ``states``. This preserves the same
    canonical dressing for precontracted nonpolynomial operators. The
    optional variational cap returns an explicitly unconverged result at
    exhaustion; unsafe resonances beyond that cap raise an error.
    """
    settings.validate()
    if len(set(states)) != len(states):
        raise ValueError("candidate product states must be unique")
    lookup = {state: index for index, state in enumerate(states)}
    if not initial_states:
        raise ValueError("the initial variational space cannot be empty")
    if any(state not in lookup for state in initial_states):
        raise ValueError("every initial state must belong to the candidate space")
    resident = isinstance(hamiltonian, np.ndarray)
    matrix = np.asarray(hamiltonian) if resident else hamiltonian.sparse_matrix(states)
    if matrix.shape != (len(states), len(states)):
        raise ValueError("Hamiltonian must match the ordered candidate states")
    from .operators import _validate_hamiltonian
    _validate_hamiltonian(matrix)
    property_matrices = tuple(
        np.asarray(operator) if resident else operator.sparse_matrix(states)
        for operator in selection_properties
    )
    if any(op.shape != matrix.shape or not np.all(np.isfinite(op.data if hasattr(op,"toarray") else op)) for op in property_matrices):
        raise ValueError("Selection properties must match finite candidate matrices")
    if not resident and any(
        len(operator.modes) != len(hamiltonian.modes)
        or any(left is not right for left, right in zip(operator.modes, hamiltonian.modes))
        for operator in selection_properties
    ):
        raise ValueError("selection properties and Hamiltonian must use the same modes")
    labels = symmetry.labels(states) if symmetry is not None else ((1,),)*len(states)
    residuals = []
    if symmetry is not None:
        if len(symmetry.property_characters) != len(property_matrices):
            raise ValueError("each selection property needs a symmetry character")
        matrix, residual = symmetry.project(matrix, labels)
        residuals.append(residual)
        projected = []
        for operator, character in zip(property_matrices, symmetry.property_characters):
            operator, residual = symmetry.project(operator, labels, character, property_component=True)
            projected.append(operator); residuals.append(residual)
        property_matrices = tuple(projected)
    selected_set = {lookup[state] for state in initial_states}
    cap = settings.maximum_variational_size
    if cap is not None and len(selected_set) > cap:
        raise ValueError("Initial variational space exceeds the finite selection budget")
    history: list[DressedIteration] = []
    previous: np.ndarray | None = None
    converged = False
    final = None
    for iteration in range(settings.maximum_iterations):
        protected = []
        while True:
            selected = np.array(sorted(selected_set), dtype=int)
            external = np.array([i for i in range(len(states)) if i not in selected_set], dtype=int)
            problem, unsafe = target_problem(matrix, property_matrices, selected, external, labels, settings)
            if not len(unsafe):
                break
            if cap is not None and len(selected_set) + len(unsafe) > cap:
                raise RuntimeError("Resonant products exceed the finite variational budget")
            protected.extend(states[external[position]] for position in unsafe)
            selected_set.update(external[position] for position in unsafe)
        values, vectors, wave_operator, energy_scores, wavefunction_scores, property_scores, root_labels = problem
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
            resonance_promoted_states=tuple(protected),
        ))
        final = (selected, external, values, vectors, wave_operator, root_labels)
        if not promoted and delta <= settings.energy_convergence_cm:
            converged = True
            break
        if not promoted:
            converged = True
            break
        if cap is not None and len(selected_set) + len(promote_positions) > cap:
            # Keep the last dressed result, explicitly unconverged. Never
            # turn a bounded selection request into a complete CI expansion.
            break
        if iteration + 1 < settings.maximum_iterations:
            selected_set.update(external[position] for position in promote_positions)
        previous = values
    if final is None:
        raise RuntimeError("PDVCI selection produced no iteration")
    selected, external, values, vectors, wave_operator, root_labels = final
    # Same embedding algebra, contracted with requested roots before storage.
    approximate = np.zeros((len(states),vectors.shape[1]),complex)
    approximate[np.asarray(wave_operator.selected)] = vectors
    if wave_operator.internal_second is not None:
        approximate[np.asarray(wave_operator.selected)] += wave_operator.internal_second @ vectors
    approximate[np.asarray(wave_operator.external,dtype=int)] = (wave_operator.first+wave_operator.second) @ vectors
    norms, rotation = np.linalg.eigh(approximate.conjugate().T @ approximate)
    approximate = approximate @ (rotation @ np.diag(norms**-.5) @ rotation.conjugate().T)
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
        root_symmetries=root_labels, symmetry=symmetry, symmetry_residuals=tuple(residuals),
    )


def dressed_transition_matrix(
    property_operator: ProductOperator,
    result: DressedSelectionResult,
    *, character: tuple | None = None,
) -> np.ndarray:
    """Evaluate a property with the normalized perturbatively dressed states."""
    operator = property_operator.sparse_matrix(result.states)
    if result.symmetry is not None:
        if character is None:
            raise ValueError("a transition property requires its symmetry character")
        operator, _ = result.symmetry.project(operator, result.symmetry.labels(result.states),
            character, property_component=True)
    from .grouped import _components, _moments
    components = _components(result,len(result.states))
    return np.real_if_close(_moments(operator,components,components))
