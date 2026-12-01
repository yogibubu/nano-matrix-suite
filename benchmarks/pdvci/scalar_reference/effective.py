"""Second-order canonical wave and property transformations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _dense(array):
    return array.toarray() if hasattr(array, "toarray") else np.asarray(array)


def _diagonal(array):
    return np.asarray(array.diagonal()).real


def _offdiagonal(array):
    array = array.copy()
    if hasattr(array, "setdiag"):
        array.setdiag(0); array.eliminate_zeros()
    else:
        np.fill_diagonal(array, 0)
    return array


def _safe_denominators(values: np.ndarray, floor: float) -> np.ndarray:
    sign = np.where(values < 0.0, -1.0, 1.0)
    return np.where(np.abs(values) < floor, sign * floor, values)


@dataclass(frozen=True)
class CanonicalWaveOperator:
    """External amplitudes of a Hermitian canonical transformation.

    ``first`` and ``second`` have dimensions ``Q x P``.  The zeroth-order
    Hamiltonian is the diagonal of the supplied Hamiltonian, while all
    intra-P and intra-Q off-diagonal elements belong to the perturbation.
    """

    selected: tuple[int, ...]
    external: tuple[int, ...]
    first: np.ndarray
    second: np.ndarray

    def embedding(self, full_dimension: int, *, exact_normalization: bool = True) -> np.ndarray:
        """Embed P in the full space, including amplitudes through second order."""
        p_count = len(self.selected)
        result = np.zeros((full_dimension, p_count), dtype=complex)
        result[np.asarray(self.selected)] = np.eye(p_count)
        if self.external:
            result[np.asarray(self.external)] = self.first + self.second
        if exact_normalization:
            overlap = result.conjugate().T @ result
            values, vectors = np.linalg.eigh(overlap)
            if np.min(values) <= 0.0:
                raise ValueError("canonical wave-operator images are linearly dependent")
            result = result @ (
                vectors @ np.diag(values**-0.5) @ vectors.conjugate().T
            )
        return result


def canonical_wave_operator(
    hamiltonian: np.ndarray,
    selected: np.ndarray,
    external: np.ndarray,
    *,
    denominator_floor: float,
) -> CanonicalWaveOperator:
    """Construct chi(1) and chi(2) for a diagonal H0 and a multistate P space."""
    matrix = hamiltonian.astype(complex) if hasattr(hamiltonian, "toarray") else np.asarray(hamiltonian, dtype=complex)
    selected = np.asarray(selected, dtype=int)
    external = np.asarray(external, dtype=int)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Hamiltonian must be square")
    if denominator_floor <= 0.0:
        raise ValueError("denominator floor must be positive")
    if len(set(selected)) != len(selected) or len(set(external)) != len(external):
        raise ValueError("P and Q indices must each be unique")
    if set(selected).intersection(external):
        raise ValueError("P and Q spaces must be disjoint")
    if any(index < 0 or index >= matrix.shape[0] for index in (*selected, *external)):
        raise ValueError("P or Q index exceeds the Hamiltonian dimension")
    difference = matrix - matrix.conjugate().T
    if (np.max(abs(difference.data), initial=0) > 1e-10 if hasattr(matrix, "toarray") else not np.allclose(matrix, matrix.conjugate().T, atol=1e-11, rtol=1e-12)):
        raise ValueError("Hamiltonian must be Hermitian")
    diagonal = _diagonal(matrix)
    p_energies = diagonal[selected]
    q_energies = diagonal[external]
    denominators = _safe_denominators(
        p_energies[None, :] - q_energies[:, None], denominator_floor,
    )
    if not len(external):
        empty = np.zeros((0, len(selected)), dtype=complex)
        return CanonicalWaveOperator(tuple(selected), (), empty, empty.copy())
    first = _dense(matrix[np.ix_(external, selected)]) / denominators
    v_pp = _dense(matrix[np.ix_(selected, selected)]) - np.diag(p_energies)
    v_qq = _offdiagonal(matrix[np.ix_(external, external)])
    second = (v_qq @ first - first @ v_pp) / denominators
    return CanonicalWaveOperator(
        tuple(int(index) for index in selected),
        tuple(int(index) for index in external),
        first,
        second,
    )


def second_order_effective_property(
    property_matrix: np.ndarray,
    wave_operator: CanonicalWaveOperator,
) -> np.ndarray:
    """Return the complete Hermitian property transform through second order.

    The expression contains chi(2), Q--Q property pathways, and both
    normalization counterterms.  It is valid for diagonal properties and
    transition operators represented by a Hermitian Cartesian component.
    """
    return second_order_transition_property(
        property_matrix, wave_operator, wave_operator,
    )


def second_order_transition_property(
    property_matrix: np.ndarray,
    final_wave_operator: CanonicalWaveOperator,
    initial_wave_operator: CanonicalWaveOperator,
) -> np.ndarray:
    """Transform a property between independently dressed final and initial spaces."""
    operator = property_matrix.astype(complex) if hasattr(property_matrix, "toarray") else np.asarray(property_matrix, dtype=complex)
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("property matrix must be square")
    dimension = operator.shape[0]

    def components(
        wave: CanonicalWaveOperator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.asarray(wave.selected, dtype=int)
        q = np.asarray(wave.external, dtype=int)
        if any(index < 0 or index >= dimension for index in (*p, *q)):
            raise ValueError("wave-operator indices exceed the property matrix")
        reference = np.zeros((dimension, len(p)), dtype=complex)
        reference[p] = np.eye(len(p))
        first = np.zeros_like(reference)
        second = np.zeros_like(reference)
        first[q] = wave.first
        second[q] = wave.second
        return reference, first, second

    p_final, first_final, second_final = components(final_wave_operator)
    p_initial, first_initial, second_initial = components(initial_wave_operator)
    o_pp = p_final.conjugate().T @ operator @ p_initial
    metric_final = first_final.conjugate().T @ first_final
    metric_initial = first_initial.conjugate().T @ first_initial
    effective = (
        o_pp
        + first_final.conjugate().T @ operator @ p_initial
        + p_final.conjugate().T @ operator @ first_initial
        + second_final.conjugate().T @ operator @ p_initial
        + p_final.conjugate().T @ operator @ second_initial
        + first_final.conjugate().T @ operator @ first_initial
        - 0.5 * metric_final @ o_pp
        - 0.5 * o_pp @ metric_initial
    )
    return np.real_if_close(effective)


def external_property_strength_scores(
    hamiltonian: np.ndarray,
    property_matrices: tuple[np.ndarray, ...],
    selected: np.ndarray,
    external: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    denominator_floor: float,
) -> np.ndarray:
    """Estimate each external state's direct error in squared transition moments.

    For every candidate alpha, cached contractions give the exact difference
    between the complete transforms with and without alpha in Q.  The score is the largest absolute
    change in the component-summed strength over the requested roots.  The
    matrices therefore represent Cartesian or tensor components of one
    observable and must use a common unit.
    No candidate triggers reconstruction of the wave operator or full transform.
    """
    if not property_matrices or not len(external):
        return np.zeros(len(external))
    full_wave = canonical_wave_operator(
        hamiltonian,
        selected,
        external,
        denominator_floor=denominator_floor,
    )
    # Cache the full transform once. Removing alpha changes chi2 in every
    # remaining row through V_beta,alpha chi1_alpha / D_beta,a.
    p = np.asarray(selected, dtype=int)
    q = np.asarray(external, dtype=int)
    x, y = full_wave.first, full_wave.second
    diagonal = _diagonal(hamiltonian)
    den = _safe_denominators(diagonal[p][None, :] - diagonal[q][:, None],
                             denominator_floor)
    vqq = _offdiagonal(hamiltonian[np.ix_(q, q)])
    if hasattr(vqq, "tocsc"):
        vqq = vqq.tocsc()
    cached = []
    full_strength = np.zeros((eigenvectors.shape[1], eigenvectors.shape[1]))
    for operator in property_matrices:
        opp = _dense(operator[np.ix_(p, p)])
        opq = _dense(operator[np.ix_(p, q)])
        oqp = _dense(operator[np.ix_(q, p)])
        oqq = operator[np.ix_(q, q)]
        metric = x.conjugate().T @ x
        eff = (opp + opq @ (x + y) + (x + y).conjugate().T @ oqp
               + x.conjugate().T @ oqq @ x
               - 0.5 * (metric @ opp + opp @ metric))
        moments = eigenvectors.conjugate().T @ eff @ eigenvectors
        cached.append((opp, opq, oqp, oqq, oqq @ x, x.conjugate().T @ oqq, moments))
        full_strength += abs(moments) ** 2
    scores = np.zeros(len(q))
    for a in range(len(q)):
        if not np.any(x[a]) and not np.any(y[a]):
            continue
        if hasattr(vqq, "indptr"):
            start, stop = vqq.indptr[a:a+2]
            neighbours = vqq.indices[start:stop]
            couplings = vqq.data[start:stop]
        else:
            neighbours = np.flatnonzero(vqq[:, a])
            couplings = vqq[neighbours, a]
        affected = np.append(neighbours, a)
        dy = np.empty((len(affected), x.shape[1]), dtype=complex)
        dy[:-1] = couplings[:, None] * x[a][None, :] / den[neighbours]
        dy[-1] = y[a]
        metric_delta = np.outer(x[a].conjugate(), x[a])
        reduced_strength = np.zeros_like(full_strength)
        for opp, opq, oqp, oqq, ox, xo, moments in cached:
            delta = (np.outer(opq[:, a], x[a])
                     + np.outer(x[a].conjugate(), oqp[a])
                     + opq[:, affected] @ dy + dy.conjugate().T @ oqp[affected]
                     + np.outer(x[a].conjugate(), ox[a])
                     + np.outer(xo[:, a], x[a])
                     - oqq[a, a] * metric_delta
                     - 0.5 * (metric_delta @ opp + opp @ metric_delta))
            reduced = moments - eigenvectors.conjugate().T @ delta @ eigenvectors
            reduced_strength += abs(reduced) ** 2
        scores[a] = np.max(abs(full_strength - reduced_strength))
    return scores
