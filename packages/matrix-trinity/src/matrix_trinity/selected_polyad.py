"""Residual-selected eigenstates of a finite-connectivity effective Hamiltonian.

The caller supplies the already defined resonance Hamiltonian. Connections of
an admitted occupation are evaluated once; the connected component is never
recursively enumerated. Virtual states used by a transition operator remain
that operator's responsibility. Eigenpair residuals do not certify intensities
or completeness of an energy window.
"""
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh

State = tuple[int, ...]


def _state(value, modes):
    row = np.asarray(value)
    if (row.shape != (modes,) or row.dtype.kind not in 'iu' or np.any(row < 0)):
        raise ValueError('Matching nonnegative integer occupations required')
    return tuple(map(int, row))


def solve_selected_polyad(
    initial_states: Sequence[State],
    diagonal: Callable[[State], float],
    connections: Callable[[State], Mapping[State, complex]],
    number_of_roots: int,
    *, residual_tolerance_cm: float = 0.1,
    target_energy_cm: float | None = None,
    additions_per_iteration: int = 32,
    maximum_states: int = 20000,
    maximum_iterations: int = 100,
    maximum_workspace_bytes: int = 512*1024**2,
    hermitian_tolerance_cm: float = 1e-9,
    observer=None,
):
    """Return targeted roots, admitting states by residual importance.

    ``connections(n)[m]`` is <m|H|n>, excluding the diagonal, and must contain
    every nonzero term of the declared Hamiltonian. Every boundary contribution
    is summed coherently before selection. Diagonal gaps rank candidates; only
    the absolute full eigenpair residual is used for stopping. Near-degenerate
    roots must be requested together. Limits return an explicitly unconverged
    result; no residue is represented as convergence or silently discarded.

    This construction follows the residual selection principle of adaptive
    vibrational configuration interaction (doi:10.1063/1.4984266), applied here
    to the supplied effective polyad Hamiltonian rather than to a new PES.
    """
    if len(initial_states) == 0:
        raise ValueError('A nonempty initial space is required')
    modes = len(initial_states[0])
    if not modes:
        raise ValueError('Nonempty occupations required')
    states = [_state(s, modes) for s in initial_states]
    if len(set(states)) != len(states):
        raise ValueError('Distinct initial occupations required')
    for value in (number_of_roots, additions_per_iteration, maximum_states, maximum_iterations, maximum_workspace_bytes):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError('Positive integer root and resource controls required')
    if number_of_roots > len(states) or maximum_states < len(states):
        raise ValueError('Initial basis must fit the resources and requested root count')
    if (not np.isfinite(residual_tolerance_cm) or residual_tolerance_cm <= 0
            or not np.isfinite(hermitian_tolerance_cm) or hermitian_tolerance_cm < 0):
        raise ValueError('Finite positive residual and nonnegative Hermiticity tolerances required')
    if target_energy_cm is not None and not np.isfinite(target_energy_cm):
        raise ValueError('Finite target energy required')
    energies_cache = {}
    columns = {}

    def energy(state):
        if state not in energies_cache:
            value = complex(diagonal(state))
            if not np.isfinite(value) or abs(value.imag) > hermitian_tolerance_cm:
                raise ValueError('Finite real Hamiltonian diagonal required')
            energies_cache[state] = float(value.real)
        return energies_cache[state]

    history = []
    for iteration in range(maximum_iterations):
        for state in states:
            if state in columns:
                continue
            column = {}
            for target, value in connections(state).items():
                target = _state(target, modes); value = complex(value)
                if not np.isfinite(value) or target == state:
                    raise ValueError('Finite off-diagonal connections required')
                if value != 0:
                    column[target] = value
            columns[state] = column
        index = {state:i for i, state in enumerate(states)}
        rows, cols, data = [], [], []
        outside = set()
        for j, state in enumerate(states):
            rows.append(j); cols.append(j); data.append(energy(state))
            for target, value in columns[state].items():
                if target in index:
                    i = index[target]
                    reverse = columns[target].get(state, 0.)
                    if abs(value-np.conjugate(reverse)) > hermitian_tolerance_cm:
                        raise ValueError('Non-Hermitian supplied polyad connections')
                    rows.append(i); cols.append(j); data.append(value)
                else:
                    outside.add(target)
        h = csc_matrix((data, (rows, cols)), shape=(len(states), len(states)))
        dense = len(states) <= 256 or number_of_roots >= len(states)//3
        ncv = min(len(states), max(2*number_of_roots+1, 20))
        required = (h.data.nbytes+h.indices.nbytes+h.indptr.nbytes
                    +16*(len(outside)+4*len(states))*number_of_roots
                    +(48*len(states)**2 if dense else 32*len(states)*ncv))
        if required > maximum_workspace_bytes:
            raise MemoryError('Selected polyad numerical workspace exceeds budget')
        if dense:
            subset = (0, number_of_roots-1) if target_energy_cm is None else None
            values, vectors = eigh(h.toarray(), subset_by_index=subset, check_finite=False)
            if target_energy_cm is not None:
                chosen = np.argsort(abs(values-target_energy_cm), kind='stable')[:number_of_roots]
                chosen = chosen[np.argsort(values[chosen])]
                values = values[chosen]; vectors = vectors[:, chosen]
        else:
            # A fixed start and tight inner tolerance make repeat runs stable;
            # the independently evaluated outer residual remains the criterion.
            v0 = np.random.default_rng(1747).normal(size=len(states))
            spectral = dict(which='SA') if target_energy_cm is None else dict(
                which='LM', sigma=float(target_energy_cm)+64*np.finfo(float).eps*max(1., abs(target_energy_cm)))
            values, vectors = eigsh(h, k=number_of_roots,
                tol=min(1e-12, residual_tolerance_cm*1e-4), v0=v0, ncv=ncv, **spectral)
            order = np.argsort(values); values = values[order]; vectors = vectors[:, order]
        boundary = sorted(outside)
        boundary_index = {state:i for i, state in enumerate(boundary)}
        residual = np.zeros((len(boundary), number_of_roots), complex)
        for j, state in enumerate(states):
            for target, value in columns[state].items():
                if target in boundary_index:
                    residual[boundary_index[target]] += value*vectors[j]
        internal = h@vectors-vectors*values[None, :]
        norms = np.sqrt(np.sum(abs(residual)**2, axis=0)+np.sum(abs(internal)**2, axis=0))
        maximum = float(np.max(norms))
        record = dict(iteration=iteration, states=len(states), boundary_states=len(boundary),
                      evaluated_columns=len(columns), maximum_residual_cm=maximum)
        history.append(record)
        if observer is not None:
            observer(dict(record))
        converged = maximum <= residual_tolerance_cm
        result = dict(converged=converged, states=np.asarray(states, np.int64),
                      energies_cm=values, coefficients=vectors, residuals_cm=norms,
                      history=history, evaluated_columns=len(columns),
                      qualification='Eigenpair residuals only; transition observables require separate control')
        if converged:
            result['stop_reason'] = 'residual tolerance'; return result
        if not boundary or len(states) >= maximum_states or iteration+1 == maximum_iterations:
            result['stop_reason'] = 'resource or numerical limit before convergence'; return result
        diagonal_outside = np.array([energy(s) for s in boundary])
        gap = np.maximum(abs(diagonal_outside[:, None]-values[None, :]), 1.)
        importance = np.max(abs(residual)/gap, axis=1)
        # Stable ties follow lexicographic occupation order, independent of
        # mapping insertion order or worker completion order.
        order = np.argsort(-importance, kind='stable')
        count = min(additions_per_iteration, maximum_states-len(states), len(boundary))
        states.extend(boundary[i] for i in order[:count])


def solve_selected_gvpt2_polyad(operator, initial_states, number_of_roots, **controls):
    """Connect an occupation-indexed effective operator without a root catalog.

    The supplied operator owns the resonance policy and virtual partition.
    This adapter neither infers nor changes either. Its ``neighbors`` method
    must enumerate every accepted off-diagonal channel of that operator.
    """
    def connections(source):
        return {target:operator.coupling(target, source)
                for target in operator.neighbors(source) if target != source}
    return solve_selected_polyad(initial_states, operator.diagonal, connections,
                                 number_of_roots, **controls)
