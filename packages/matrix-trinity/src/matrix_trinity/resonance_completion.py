"""Incremental completion of degenerate resonance multiplets on a saved catalog.

Supplied effective couplings are evaluated by the caller's existing operator.
Old diagonal elements and accepted edges are retained. Only connected blocks
receiving additional edges are diagonalized again; singleton states are implicit
identity columns in the saved reference format.
"""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def missing_one_three_candidates(states, frequencies, *, window_cm=100., four_distinct_only=True):
    """Enumerate four-distinct 1:3 edges omitted by semidiagonal coverage.

    This is a candidate search for an explicitly declared stored-polynomial
    model: an absent direct quartic is zero in that model, while the acquired
    cubic-mediated coupling must still be evaluated. It makes no assertion
    that the unacquired physical quartic vanishes. Set
    ``four_distinct_only=False`` to include repeated-index triplets.
    Occupied spectators are
    retained, and only endpoints in the supplied catalog are returned.
    """
    states = np.asarray(states); frequencies = np.asarray(frequencies)
    if (states.ndim != 2 or states.shape[1] != len(frequencies)
            or not np.all(states >= 0) or not np.all(states == np.floor(states))
            or not np.all(np.isfinite(frequencies))
            or not np.isfinite(window_cm) or window_cm < 0):
        raise ValueError('Occupation catalog, finite frequencies and nonnegative window required')
    lookup = {tuple(s): i for i, s in enumerate(states)}
    if len(lookup) != len(states):
        raise ValueError('Duplicate occupation states')
    order = np.argsort(frequencies, kind='stable'); sorted_w = frequencies[order]
    pairs = set()
    for i, state in enumerate(states):
        removed_sets=(combinations(np.flatnonzero(state),3) if four_distinct_only else
                      sorted(set(combinations(np.repeat(np.flatnonzero(state),state[state!=0].astype(int)),3))))
        for removed in removed_sets:
            energy = float(frequencies[list(removed)].sum())
            first = np.searchsorted(sorted_w, energy-window_cm, side='left')
            stop = np.searchsorted(sorted_w, energy+window_cm, side='right')
            for added in order[first:stop]:
                if added in removed:
                    continue
                target = state.copy()
                for mode in removed:target[mode] -= 1
                target[added] += 1
                j = lookup.get(tuple(target))
                if j is not None:
                    pairs.add((min(i, j), max(i, j)))
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def missing_one_one_candidates(states, frequencies, *, window_cm=100.):
    """All 1:1 exchanges, including occupied spectator and overtone factors."""
    states=np.asarray(states);frequencies=np.asarray(frequencies)
    if (states.ndim!=2 or states.shape[1]!=len(frequencies) or not np.all(states>=0)
            or not np.all(states==np.floor(states)) or not np.all(np.isfinite(frequencies))
            or not np.isfinite(window_cm) or window_cm<0):
        raise ValueError('Occupation catalog, finite frequencies and nonnegative window required')
    if len({tuple(s) for s in states})!=len(states):raise ValueError('Duplicate occupation states')
    buckets={}
    for index,state in enumerate(states):
        occupied=list(np.repeat(np.flatnonzero(state),state[state!=0].astype(int)))
        for removed in np.flatnonzero(state):
            spectator=occupied.copy();spectator.remove(removed)
            buckets.setdefault(tuple(spectator),[]).append((frequencies[removed],index))
    pairs=set()
    for rows in buckets.values():
        rows.sort();stop=0
        for position,(energy,i) in enumerate(rows):
            stop=max(stop,position+1)
            while stop<len(rows) and rows[stop][0]-energy<=window_cm:stop+=1
            for _,j in rows[position+1:stop]:pairs.add((min(i,j),max(i,j)))
    return np.asarray(sorted(pairs),np.int64).reshape(-1,2)


def degenerate_quartic_candidates(states, frequencies, *, tolerance_cm=1e-6, quartic_only=True):
    """Four-distinct-mode pairs in frequency multiplets or a degenerate gap.

    Multiplet membership is determined by individual harmonic frequencies, so
    tiny partner splittings do not accumulate into a missed product multiplet.
    No frequency or energy in the actual Hamiltonian is changed.
    With ``quartic_only=False``, include the complete even-parity projector,
    also retaining degenerate zero elements of degree six.
    """
    states = np.asarray(states); frequencies = np.asarray(frequencies)
    if tolerance_cm <= 0 or states.ndim != 2 or states.shape[1] != len(frequencies):
        raise ValueError('Positive tolerance and matching occupation catalog required')
    mode_order = np.argsort(frequencies, kind='stable')
    labels = np.empty(len(frequencies), int); group = 0
    anchor = frequencies[mode_order[0]]
    for i in mode_order:
        if frequencies[i]-anchor > tolerance_cm:
            group += 1; anchor = frequencies[i]
        labels[i] = group
    multiplets = {}
    for i, state in enumerate(states):
        key = tuple(sorted(labels[np.repeat(np.flatnonzero(state), state[state != 0])]))
        multiplets.setdefault(key, []).append(i)
    pairs = set()

    def consider(i, j):
        delta = states[i]-states[j]
        # The restricted form finds the quartic indices omitted by the stencil
        # gate; the full form also includes zero entries of the even projector.
        if ((not quartic_only and int(delta.sum()) % 2 == 0 and np.abs(delta).sum() <= 6)
                or (np.count_nonzero(delta) == 4 and np.abs(delta).sum() == 4)):
            pairs.add((min(i, j), max(i, j)))

    for indices in multiplets.values():
        for i, j in combinations(indices, 2):
            consider(i, j)
    energies = states @ frequencies
    order = np.argsort(energies, kind='stable'); sorted_e = energies[order]
    for position, i in enumerate(order):
        stop = np.searchsorted(sorted_e, energies[i]+tolerance_cm, side='right')
        for j in order[position+1:stop]:
            consider(int(i), int(j))
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def _block_reference_overlap(vectors, blocks, panel_size=512):
    """Apply the saved block-diagonal basis without a dense identity matrix."""
    overlap = vectors.astype(complex, copy=True)
    for positions, coefficients in blocks:
        for first in range(0, vectors.shape[1], panel_size):
            stop = first+panel_size
            # Conjugate the small panel instead of copying the whole saved
            # block. This is exactly coefficients.conj().T @ selected_vectors.
            overlap[positions, first:stop] = (
                coefficients.T @ vectors[positions, first:stop].conj()).conj()
    return overlap


def _check_block_eigenvectors(hamiltonian, vectors, values, panel_size=256):
    """Check every eigenpair and Gram entry with bounded temporary matrices."""
    maximum = 0.
    for first in range(0, len(values), panel_size):
        stop = min(first+panel_size, len(values))
        panel = vectors[:, first:stop]
        error = float(np.max(abs(hamiltonian @ panel-panel*values[None, first:stop])))
        if not np.isfinite(error) or error > 1e-8:
            raise ValueError('Repaired block eigenproblem failed')
        maximum = max(maximum, error)
        gram = panel.conj().T @ vectors
        gram[np.arange(stop-first), np.arange(first, stop)] -= 1
        np.testing.assert_allclose(gram, 0., atol=2e-12, rtol=0)
    return maximum


def _maximum_overlap_assignment(overlap, panel_size=256):
    """Use the exact row bound when it proves a unique global assignment.

    Distinct strict row maxima attain the sum of all row upper bounds, so no
    assignment solver is needed. Conflicts or ties retain the complete dense
    solver and its tie handling. No small overlap is discarded.
    """
    n = len(overlap)
    assignment = np.empty(n, dtype=int)
    strict = True
    for first in range(0, n, panel_size):
        stop = min(first+panel_size, n)
        weights = np.abs(overlap[first:stop])
        np.square(weights, out=weights)
        columns = np.argmax(weights, axis=1)
        maxima = weights[np.arange(stop-first), columns]
        strict = strict and bool(np.all(np.isfinite(maxima))) and bool(np.all(
            np.count_nonzero(weights == maxima[:, None], axis=1) == 1))
        assignment[first:stop] = columns
    if strict and len(np.unique(assignment)) == n:
        return assignment
    # One real matrix rather than separate absolute, square and negative
    # matrices, including for genuinely complex overlaps.
    cost = np.empty(overlap.shape, dtype=float)
    np.abs(overlap, out=cost)
    np.square(cost, out=cost)
    np.negative(cost, out=cost)
    rows, columns = linear_sum_assignment(cost)
    assignment[rows] = columns
    return assignment


def merge_reference_blocks(reference, edges, *, edge_zero_cm=1e-12, prefer_real=True):
    """Return a copied reference with supplemental edges and updated roots.

    Root labels follow maximum overlap with the saved eigenvectors, including
    phase alignment. Unaffected blocks, diagonal values and state order are
    copied without arithmetic or reevaluation.
    """
    n = len(reference['states'])
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return int(i)

    def union(i, j):
        i, j = find(i), find(j)
        if i != j:
            parent[max(i, j)] = min(i, j)

    blocks = []
    owner = np.full(n, -1, int)
    position_in_block = np.full(n, -1, int)
    for k in range(int(reference['block_count'])):
        ix = np.asarray(reference[f'indices_{k}'])
        blocks.append((ix, reference[f'h_{k}'], reference[f'c_{k}']))
        owner[ix] = k
        position_in_block[ix] = np.arange(len(ix))
        for i in ix[1:]:
            union(int(ix[0]), int(i))
    accepted = []
    for i, j, value in edges:
        i, j, value = int(i), int(j), complex(value)
        if i == j or not (0 <= i < n and 0 <= j < n) or not np.isfinite(value):
            raise ValueError('Invalid supplemental edge')
        if abs(value) <= edge_zero_cm:
            continue
        if owner[i] >= 0 and owner[i] == owner[j]:
            ix, h, _ = blocks[owner[i]]
            a, b = position_in_block[i], position_in_block[j]
            if abs(h[a, b]) > edge_zero_cm:
                np.testing.assert_allclose(value, h[a, b], atol=1e-7, rtol=1e-10)
                continue
        accepted.append((i, j, value)); union(i, j)
    affected = {find(i) for i, j, v in accepted}
    components = {key: [] for key in affected}
    for i in range(n):
        key = find(i)
        if key in components:
            components[key].append(i)
    output = {key: np.array(reference[key], copy=True) for key in reference
              if not key.startswith(('indices_', 'h_', 'c_'))}
    output['energies_cm'] = np.array(reference['energies_cm'], copy=True)
    origin = float(reference['zero_point_cm']-np.sum(reference['frequencies_cm'])/2)
    result_blocks = []
    grouped_blocks = {key: [] for key in affected}
    grouped_edges = {key: [] for key in affected}
    for ix, h, c in blocks:
        key = find(int(ix[0]))
        if key not in affected:
            result_blocks.append((ix, h, c))
        else:
            grouped_blocks[key].append((ix, h, c))
    for edge in accepted:
        grouped_edges[find(edge[0])].append(edge)
    checked = 0; max_residual = 0.
    for key, indices in sorted(components.items()):
        ix = np.array(indices, int); lookup = {int(i): k for k, i in enumerate(ix)}
        h = np.diag(reference['deperturbed_cm'][ix]+origin).astype(complex)
        old_blocks = []
        for bix, bh, bc in grouped_blocks[key]:
            positions = [lookup[int(i)] for i in bix]
            h[np.ix_(positions, positions)] = bh
            old_blocks.append((positions, bc))
        before_diagonal = h.diagonal().copy()
        for i, j, value in grouped_edges[key]:
            a, b = lookup[i], lookup[j]
            h[a, b] = value; h[b, a] = np.conjugate(value)
        np.testing.assert_array_equal(h.diagonal(), before_diagonal)
        # Preserve genuinely complex fields; a real Hamiltonian needs only
        # the real symmetric solver, even when its archive dtype is complex.
        real_hamiltonian = prefer_real and not np.any(h.imag)
        solver_h = np.ascontiguousarray(h.real) if real_hamiltonian else h
        values, vectors = np.linalg.eigh(solver_h)
        overlap = _block_reference_overlap(vectors, old_blocks)
        assignment = _maximum_overlap_assignment(overlap)
        phases = np.exp(-1j*np.angle(overlap[np.arange(len(ix)), assignment]))
        del overlap
        basis = vectors[:, assignment]
        del vectors
        # Unit column phases leave both validation criteria invariant. Check
        # the real basis with real arithmetic whenever the Hamiltonian is real.
        residual = _check_block_eigenvectors(solver_h, basis, values[assignment])
        max_residual = max(max_residual, residual)
        c = basis.astype(complex, copy=False)
        c *= phases[None, :]
        del basis, solver_h
        output['energies_cm'][ix] = values[assignment]-origin
        result_blocks.append((ix, h, c)); checked += len(ix)
    result_blocks.sort(key=lambda b: int(np.min(b[0])))
    output['block_count'] = np.array(len(result_blocks))
    for k, (ix, h, c) in enumerate(result_blocks):
        output[f'indices_{k}'] = ix; output[f'h_{k}'] = h; output[f'c_{k}'] = c
    np.testing.assert_array_equal(output['deperturbed_cm'], reference['deperturbed_cm'])
    return output, dict(added_edges=len(accepted), affected_components=len(components),
        rediagonalized_states=checked, diagonal_recomputed_states=0,
        maximum_eigenproblem_residual_cm=max_residual,
        maximum_energy_change_cm=float(np.max(abs(output['energies_cm']-reference['energies_cm'])))), accepted


def missing_two_two_candidates(states, frequencies, *, window_cm=100., four_distinct_only=True):
    """Enumerate 2:2 edges of the supplied polynomial model.

    The default selects four-distinct edges omitted by a semidiagonal stencil.
    Set ``four_distinct_only=False`` to include overtone/combination partners.

    Bucket endpoints by their unchanged spectator occupation. This includes
    near-degenerate exchanges between distinct frequency multiplets without
    relying on a numerical degeneracy tolerance. The caller evaluates the
    available effective coupling and applies its declared resonance policy.
    No transitive polyad closure or missing electronic coefficient is inferred.
    """
    states = np.asarray(states); frequencies = np.asarray(frequencies)
    if (states.ndim != 2 or states.shape[1] != len(frequencies)
            or not np.all(states >= 0) or not np.all(states == np.floor(states))
            or not np.all(np.isfinite(frequencies))
            or not np.isfinite(window_cm) or window_cm < 0):
        raise ValueError('Occupation catalog, finite frequencies and nonnegative window required')
    if len({tuple(s) for s in states}) != len(states):
        raise ValueError('Duplicate occupation states')
    buckets = {}
    for index, state in enumerate(states):
        occupied = tuple(np.repeat(np.flatnonzero(state), state[state != 0].astype(int)))
        removals = list(combinations(np.flatnonzero(state), 2))
        if not four_distinct_only:
            removals.extend((int(i), int(i)) for i in np.flatnonzero(state >= 2))
        for left, right in removals:
            spectator = list(occupied); spectator.remove(left); spectator.remove(right)
            buckets.setdefault(tuple(spectator), []).append(
                (float(frequencies[left]+frequencies[right]), int(left), int(right), index))
    pairs = []
    for rows in buckets.values():
        rows.sort()
        stop = 0
        for position, (energy, a, b, i) in enumerate(rows):
            stop = max(stop, position+1)
            while stop < len(rows) and rows[stop][0]-energy <= window_cm:
                stop += 1
            for _, c, d, j in rows[position+1:stop]:
                if a != c and a != d and b != c and b != d:
                    pairs.append((min(i, j), max(i, j)))
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def select_mixing_edges(states, frequencies, edges, *, minimum_mixing, numerical_zero_cm=1e-12):
    """Select nonperturbative edges by |V|/|harmonic gap|.

    Unselected couplings remain in the perturbative field. The caller declares
    the amplitude criterion; this function never sets a transition-rate cutoff.
    Degenerate pairs with a nonzero supplied coupling are always selected,
    including physically strong couplings below a coarse absolute field screen.
    """
    states = np.asarray(states); frequencies = np.asarray(frequencies)
    edges = np.asarray(edges, float).reshape(-1, 3)
    if (states.ndim != 2 or states.shape[1] != len(frequencies)
            or not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(edges))
            or not np.isfinite(minimum_mixing) or minimum_mixing < 0
            or not np.isfinite(numerical_zero_cm) or numerical_zero_cm < 0):
        raise ValueError('Finite matching field data and nonnegative mixing controls required')
    indices = edges[:,:2].astype(np.int64)
    if (not np.array_equal(indices, edges[:,:2]) or np.any(indices < 0)
            or np.any(indices >= len(states)) or np.any(indices[:,0] == indices[:,1])):
        raise ValueError('Distinct valid integer occupation endpoints required')
    harmonic = states @ frequencies
    gap = abs(harmonic[indices[:,0]]-harmonic[indices[:,1]])
    magnitude = abs(edges[:,2])
    return edges[(magnitude > numerical_zero_cm) & (magnitude >= minimum_mixing*gap)]


def select_property_edges(states, frequencies, edges, numerators_cm, *, criteria=None,
                          denominator_tolerance_cm=1e-6, numerical_zero_cm=1e-12):
    """Apply the existing VP2TD intensity criteria to missing even channels.

    Directed numerators come from the same masked wave operator as the
    properties. A zero Hamiltonian element can still require an explicit
    model-space projector; it is retained in the returned selected rows.
    """
    from .resonance_screening import IntensityResonanceCriteria, pair_decision
    states = np.asarray(states); frequencies = np.asarray(frequencies)
    edges = np.asarray(edges, float).reshape(-1,3)
    numerators_cm = np.asarray(numerators_cm, complex)
    if (states.ndim != 2 or states.shape[1] != len(frequencies)
            or numerators_cm.shape != (len(edges),2)
            or not np.all(np.isfinite(edges)) or not np.all(np.isfinite(numerators_cm))
            or not np.all(np.isfinite(frequencies))):
        raise ValueError('Finite matching endpoints, frequencies and directed numerators required')
    indices = edges[:,:2].astype(np.int64)
    if (not np.array_equal(indices,edges[:,:2]) or np.any(indices<0)
            or np.any(indices>=len(states)) or np.any(indices[:,0]==indices[:,1])):
        raise ValueError('Distinct valid integer occupation endpoints required')
    criteria = IntensityResonanceCriteria() if criteria is None else criteria
    harmonic = states@frequencies; selected=[];decisions=[]
    for edge, (i,j), numerator in zip(edges,indices,numerators_cm):
        change=states[j]-states[i]
        if np.sum(change)%2 or np.abs(change).sum()>6:
            raise ValueError('Only second-order even resonance channels are supported')
        decision=pair_decision(kind='even-second-order',gap_cm=harmonic[j]-harmonic[i],
            coupling_cm=edge[2],numerators_cm=tuple(numerator),criteria=criteria,
            denominator_tolerance_cm=denominator_tolerance_cm,numerical_zero_cm=numerical_zero_cm)
        if decision['decision']=='accepted':selected.append(edge)
        decisions.append(decision)
    return np.asarray(selected,float).reshape(-1,3),decisions
