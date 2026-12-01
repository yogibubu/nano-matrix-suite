"""Sparse sum-of-products operators over contracted modal functions."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np

from .basis import ContractedModeBasis


def _validate_hamiltonian(matrix):
    """Check a sparse/dense Hamiltonian before any Hermitian eigensolver."""
    from scipy.sparse import issparse
    values = matrix.data if issparse(matrix) else np.asarray(matrix)
    if not np.all(np.isfinite(values)):
        raise ValueError("PDVCI Hamiltonian must be finite")
    difference = matrix - matrix.conjugate().T
    error = difference.data if issparse(difference) else difference
    scale = max(1., float(np.max(np.abs(values), initial=0.)))
    if np.max(np.abs(error), initial=0.) > 1.e-11 * scale:
        raise ValueError("PDVCI Hamiltonian must be Hermitian")


@dataclass(frozen=True)
class ProductTerm:
    coefficient: complex
    factors: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        modes = [mode for mode, _name in self.factors]
        if len(modes) != len(set(modes)) or any(mode < 0 for mode in modes):
            raise ValueError("a product term may contain each nonnegative mode once")


def lam_sam_quadratic_terms(
    force_constants: np.ndarray,
    coordinate_scales: np.ndarray,
    large_amplitude_modes: tuple[int, ...],
    *,
    threshold_cm: float = 0.0,
) -> tuple[ProductTerm, ...]:
    """Return the exact mixed quadratic K_ij q_i q_j product terms.

    ``coordinate_scales`` converts each saved modal ``q`` operator to the
    coordinate units of the force field. Pure one-mode quadratic terms belong
    in the contracted modal Hamiltonians and are deliberately omitted here.
    """
    force = np.asarray(force_constants, dtype=float)
    scales = np.asarray(coordinate_scales, dtype=float)
    count = len(scales)
    if (force.shape != (count, count) or count == 0
            or not np.all(np.isfinite(force))
            or not np.allclose(force, force.T, rtol=1e-10, atol=1e-10)):
        raise ValueError("a finite symmetric quadratic force field is required")
    if scales.shape != (count,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("coordinate scales must be positive and finite")
    lam = set(large_amplitude_modes)
    if not lam or any(index < 0 or index >= count for index in lam):
        raise ValueError("large-amplitude mode indices are invalid")
    if not np.isfinite(threshold_cm) or threshold_cm < 0:
        raise ValueError("the coupling threshold must be nonnegative")
    terms = []
    for i in sorted(lam):
        for j in range(count):
            if j in lam:
                continue
            coefficient = float(force[i, j] * scales[i] * scales[j])
            if abs(coefficient) > threshold_cm:
                terms.append(ProductTerm(coefficient, ((i, "q"), (j, "q"))))
    return tuple(terms)


def product_states(
    modes: tuple[ContractedModeBasis, ...],
    *,
    use_virtual_space: bool,
    energy_cutoff_cm: float | None = None,
    maximum_quanta_per_mode: int | tuple[int, ...] | None = None,
    maximum_total_quanta: int | None = None,
    energy_interval_cm: tuple[float, float] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Generate a finite contracted basis with explicit occupation/energy bounds.

    Energies are sums of saved modal level energies relative to their ground
    levels. For DVR functions, occupation denotes the ordinal modal level.
    Bounds are inclusive. Target energy windows belong to the grouped solver
    and need not coincide with this (usually wider) candidate interval.
    """
    from numbers import Integral
    if not modes:
        raise ValueError("at least one contracted mode is required")
    dimensions = [mode.virtual_size if use_virtual_space else mode.active_size for mode in modes]
    if maximum_quanta_per_mode is not None:
        caps = ((maximum_quanta_per_mode,) * len(modes)
                if isinstance(maximum_quanta_per_mode, Integral)
                else tuple(maximum_quanta_per_mode))
        if len(caps) != len(modes) or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in caps
        ):
            raise ValueError("per-mode quantum limits must be nonnegative integers")
        if any(n >= size for n, size in zip(caps, dimensions)):
            raise ValueError("a per-mode limit exceeds the saved modal basis")
        dimensions = [n + 1 for n in caps]
    if maximum_total_quanta is not None and (
        isinstance(maximum_total_quanta, bool)
        or not isinstance(maximum_total_quanta, Integral) or maximum_total_quanta < 0
    ):
        raise ValueError("total quantum limit must be a nonnegative integer")
    low, high = (0.0, np.inf) if energy_interval_cm is None else energy_interval_cm
    if not np.isfinite(low) or low < 0 or np.isnan(high) or high < low:
        raise ValueError("invalid candidate energy interval")
    if energy_cutoff_cm is not None:
        if not np.isfinite(energy_cutoff_cm) or energy_cutoff_cm < 0:
            raise ValueError("energy cutoff must be finite and nonnegative")
        high = min(high, energy_cutoff_cm)
        if high < low:
            raise ValueError("energy cutoff conflicts with the candidate interval")
    levels = [np.asarray(mode.energies_cm[:size]) - mode.energies_cm[0]
              for mode, size in zip(modes, dimensions)]
    if any(np.any(np.diff(e) < 0) for e in levels):
        raise ValueError("saved modal energies must be ordered")
    states = []
    # Prune before forming the Cartesian product, especially for many modes.
    def visit(prefix, energy, occupation):
        axis = len(prefix)
        if axis == len(modes):
            if low <= energy <= high:
                states.append((float(energy), prefix))
            return
        for n, e in enumerate(levels[axis]):
            if maximum_total_quanta is not None and occupation + n > maximum_total_quanta:
                break
            if energy + e > high:
                break
            visit(prefix + (n,), energy + e, occupation + n)
    visit((), 0.0, 0)
    states.sort(key=lambda item: (item[0], item[1]))
    return tuple(state for _energy, state in states)


@dataclass(frozen=True)
class ProductOperator:
    modes: tuple[ContractedModeBasis, ...]
    terms: tuple[ProductTerm, ...]

    def __post_init__(self) -> None:
        if not self.modes:
            raise ValueError("a product operator requires at least one mode")
        for term in self.terms:
            for mode, name in term.factors:
                if mode >= len(self.modes) or name not in self.modes[mode].operators:
                    raise ValueError(f"unknown one-mode factor {(mode, name)!r}")

    def element(self, left: tuple[int, ...], right: tuple[int, ...]) -> complex:
        if len(left) != len(self.modes) or len(right) != len(self.modes):
            raise ValueError("product-state dimensionality mismatch")
        total = 0.0j
        for term in self.terms:
            factors = dict(term.factors)
            value = complex(term.coefficient)
            for mode, basis in enumerate(self.modes):
                if left[mode] >= basis.dimension or right[mode] >= basis.dimension:
                    raise ValueError("product state exceeds a contracted mode dimension")
                if mode in factors:
                    value *= basis.operators[factors[mode]][left[mode], right[mode]]
                elif left[mode] != right[mode]:
                    value = 0.0j
                    break
            total += value
        return total

    def matrix(self, states: Iterable[tuple[int, ...]]) -> np.ndarray:
        basis = tuple(states)
        result = np.empty((len(basis), len(basis)), dtype=complex)
        for row, left in enumerate(basis):
            for column in range(row + 1):
                value = self.element(left, basis[column])
                result[row, column] = value
                result[column, row] = value.conjugate()
        return np.real_if_close(result)

    def sparse_matrix(self, states):
        """Generate exact connected product states; never form a dense N x N array.

        Only exact zeros in stored modal integrals are skipped. The supplied
        candidate list defines the finite space, including any energy cutoff.
        """
        from scipy.sparse import coo_matrix
        states = tuple(states)
        lookup = {state: i for i, state in enumerate(states)}
        if len(lookup) != len(states):
            raise ValueError("candidate states must be unique")
        rows, cols, values = [], [], []
        for col, right in enumerate(states):
            if len(right) != len(self.modes) or any(
                n < 0 or n >= mode.dimension for n, mode in zip(right, self.modes)
            ):
                raise ValueError("invalid product state")
            for term in self.terms:
                choices = []
                for mode, name in term.factors:
                    column = self.modes[mode].operators[name][:, right[mode]]
                    choices.append([(mode, int(i), column[i]) for i in np.flatnonzero(column)])
                for entries in product(*choices):
                    left = list(right); value = complex(term.coefficient)
                    for mode, level, element in entries:
                        left[mode] = level; value *= element
                    row = lookup.get(tuple(left))
                    if row is not None and value != 0:
                        rows.append(row); cols.append(col); values.append(value)
        matrix = coo_matrix((values, (rows, cols)), shape=(len(states), len(states)), dtype=complex).tocsr()
        matrix.sum_duplicates(); matrix.eliminate_zeros()
        error = matrix - matrix.conjugate().T
        if error.nnz and np.max(abs(error.data)) > 1e-10:
            raise ValueError("sum-of-products operator is not Hermitian")
        return matrix

    def compiled_matrix(self, states, *, workers=1, maximum_workspace_bytes=128*1024**2):
        """Reuse PDVCI's support-bucket kernel for arbitrary saved local factors.

        This is the same finite Hermitian product operator as ``matrix``;
        neither kinetic order nor numerical sparsity is changed.
        """
        from .block_polynomial import project_saved_product_integrals
        rows = np.asarray(tuple(states))
        factors = tuple(tuple((axis, self.modes[axis].operators[name])
                              for axis, name in term.factors) for term in self.terms)
        matrix = project_saved_product_integrals(rows, [term.coefficient for term in self.terms],
                    factors, [mode.dimension for mode in self.modes], workers=workers,
                    maximum_workspace_bytes=maximum_workspace_bytes)
        _validate_hamiltonian(matrix)
        return np.real_if_close(matrix)
