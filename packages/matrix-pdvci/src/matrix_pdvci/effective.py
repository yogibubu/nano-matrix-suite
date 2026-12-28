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

    ``first`` and ``second`` have dimensions ``Q x P``. For target-root
    dressing, their columns are rotated back to the selected product basis.
    ``internal_second`` retains second-order paths into unrequested selected
    eigenstates. The canonical constructor below uses a diagonal H0; the
    target-root constructor uses the full selected block in H0.
    """

    selected: tuple[int, ...]
    external: tuple[int, ...]
    first: np.ndarray
    second: np.ndarray
    internal_second: np.ndarray | None = None

    def embedding(self, full_dimension: int, *, exact_normalization: bool = True) -> np.ndarray:
        """Embed P in the full space, including amplitudes through second order."""
        p_count = len(self.selected)
        result = np.zeros((full_dimension, p_count), dtype=complex)
        result[np.asarray(self.selected)] = np.eye(p_count)
        if self.internal_second is not None:
            result[np.asarray(self.selected)] += self.internal_second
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
        if wave.internal_second is not None:
            second[p] = wave.internal_second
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


def second_order_transition_property_orders(property_orders, final_wave_operator,
                                          initial_wave_operator):
    """Retain explicit property grades in the existing canonical transform.

    Rectangular endpoint spaces are permitted (e.g. different total J).
    Returns orders zero, one and two, including both metric counterterms.
    No higher-order product of a truncated property and wave is retained.
    """
    if len(property_orders) != 3:
        raise ValueError('three explicit property orders required')
    operators = tuple(o.astype(complex) if hasattr(o, 'toarray')
                      else np.asarray(o, dtype=complex) for o in property_orders)
    shape = operators[0].shape
    if len(shape) != 2 or any(o.shape != shape for o in operators):
        raise ValueError('property orders must have one common rectangular shape')

    def components(wave, dimension):
        p = np.asarray(wave.selected, dtype=int)
        q = np.asarray(wave.external, dtype=int)
        if any(index < 0 or index >= dimension for index in (*p, *q)):
            raise ValueError('wave indices exceed their endpoint dimension')
        reference = np.zeros((dimension, len(p)), complex)
        reference[p] = np.eye(len(p))
        first = np.zeros_like(reference); first[q] = wave.first
        second = np.zeros_like(reference); second[q] = wave.second
        if wave.internal_second is not None:
            second[p] = wave.internal_second
        return reference, first, second

    pf, xf, yf = components(final_wave_operator, shape[0])
    pi, xi, yi = components(initial_wave_operator, shape[1])
    return _graded_transition_contraction(operators,
        (pf,xf,yf-.5*pf@(xf.conj().T@xf)),
        (pi,xi,yi-.5*pi@(xi.conj().T@xi)))


def _graded_transition_contraction(operators, left, right):
    """Collect declared grades, reusing each operator/right-wave action once.

    ``None`` denotes an exactly zero operator grade. Existing dense/sparse
    three-grade inputs retain their original canonical contraction.
    """
    count=min(len(operators),len(left),len(right))
    acted={(j,k):operators[j]@right[k] for j in range(count)
           if operators[j] is not None for k in range(count-j)}
    return tuple(np.real_if_close(sum(
        (left[i].conj().T@acted[j,order-i-j]
         for i in range(order+1) for j in range(order-i+1)
         if (j,order-i-j) in acted),
        np.zeros((left[0].shape[1],right[0].shape[1]),complex)))
        for order in range(count))


def canonical_wavefunction_orders(wave, full_dimension, columns=None):
    """Embed requested columns through order two, including normalization.

    Projecting columns before the embedding avoids carrying every selected
    root into rectangular (e.g. different-J) transition contractions. The
    unrequested selected-state paths in internal_second are retained.
    """
    p=np.asarray(wave.selected,dtype=int);q=np.asarray(wave.external,dtype=int)
    c=np.eye(len(p),dtype=complex) if columns is None else np.asarray(columns,dtype=complex)
    if (not isinstance(full_dimension,(int,np.integer)) or full_dimension<1
            or c.ndim!=2 or c.shape[0]!=len(p) or not np.all(np.isfinite(c))
            or any(i<0 or i>=full_dimension for i in (*p,*q))):
        raise ValueError('Matching finite selected columns and endpoint dimension required')
    reference=np.zeros((full_dimension,c.shape[1]),complex);reference[p]=c
    first=np.zeros_like(reference);first[q]=wave.first@c
    second=np.zeros_like(reference);second[q]=wave.second@c
    if wave.internal_second is not None:second[p]=wave.internal_second@c
    second[p]-=.5*(wave.first.conj().T@wave.first)@c
    return reference,first,second


def retained_unitary_property_orders(property_orders, final_unitary_orders,
                                     initial_unitary_orders, *, tolerance=1e-8):
    """Transport an operator and its grades by small retained-space unitaries.

    Returns U_final^dagger O U_initial through order two. No eigenproblem,
    fitted rotation or resonance denominator is introduced. U0,U1,U2 must
    satisfy unitarity at each retained order; higher-order products are absent.
    """
    if len(property_orders)!=3 or not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError('three property grades and positive tolerance required')
    operators=tuple(np.asarray(o) for o in property_orders)
    if any(o.ndim!=2 or o.shape!=operators[0].shape or not np.all(np.isfinite(o))
           for o in operators):
        raise ValueError('compatible finite retained property grades required')
    unitaries=[]
    for orders,dimension in zip((final_unitary_orders,initial_unitary_orders),operators[0].shape):
        if len(orders)!=3:raise ValueError('three retained unitary grades required')
        u=tuple(np.asarray(a) for a in orders)
        if any(a.shape!=(dimension,dimension) or not np.all(np.isfinite(a)) for a in u):
            raise ValueError('finite square endpoint unitary grades required')
        for degree in range(3):
            check=sum(u[i].conj().T@u[degree-i] for i in range(degree+1))
            if degree==0:check=check-np.eye(dimension)
            if np.max(abs(check),initial=0)>tolerance:
                raise ValueError('retained gauge is not unitary through order two')
        unitaries.append(u)
    return _graded_transition_contraction(operators,*unitaries)


def external_property_strength_scores(
    hamiltonian: np.ndarray,
    property_matrices: tuple[np.ndarray, ...],
    selected: np.ndarray,
    external: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    denominator_floor: float,
    workers: int = 0,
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
    from scipy.sparse import csc_matrix
    from .score_kernel import score_candidates
    vqq = csc_matrix(vqq)
    c = eigenvectors
    xc, yc = x @ c, y @ c
    cached = []
    full_strength = np.zeros((c.shape[1], c.shape[1]))
    metric = x.conjugate().T @ x
    for operator in property_matrices:
        opp = _dense(operator[np.ix_(p, p)])
        opq = _dense(operator[np.ix_(p, q)])
        oqp = _dense(operator[np.ix_(q, p)])
        oqq = operator[np.ix_(q, q)]
        u = c.conjugate().T @ opq
        v = oqp @ c
        ox = oqq @ xc
        xo = xc.conjugate().T @ oqq
        z = c.conjugate().T @ opp @ x.conjugate().T
        w = x @ opp @ c
        moments = (c.conjugate().T @ opp @ c + u @ (xc + yc)
                   + (xc + yc).conjugate().T @ v + xc.conjugate().T @ ox
                   - 0.5 * c.conjugate().T @ (metric @ opp + opp @ metric) @ c)
        cached.append((u.T, v, ox, xo.T, z.T, w, np.asarray(oqq.diagonal()), moments))
        full_strength += abs(moments)**2
    arrays = [np.ascontiguousarray(np.stack([row[i] for row in cached])) for i in range(8)]
    return score_candidates(x, xc, yc, c, den, vqq.indptr, vqq.indices,
                            vqq.data, full_strength, *arrays, workers=workers)
