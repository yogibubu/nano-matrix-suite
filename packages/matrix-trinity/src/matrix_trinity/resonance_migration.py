"""Exact transition support of an even-parity resonance-mask change."""
from bisect import insort

import numpy as np


def even_mask_transition_keys(states, changed_edges, first_derivatives):
    """Return canonical pairs whose PT2/D3 orders can change.

    An even-parity mask update leaves the cubic first-order wave operator
    unchanged. Only A2 and the projected A1-adjoint A1 normalization change,
    at the supplied mask edges. In the property expansion these multiply D1
    on either side. Thus an affected pair joins one edge endpoint to a D1
    neighbour of its other endpoint. All acquired D1 entries unequal to zero
    are used, with no amplitude threshold. The separate cold-fundamental
    evaluator is conservatively included too.
    """
    states = np.asarray(states)
    edges = np.asarray(changed_edges, dtype=np.int64).reshape(-1, 2)
    first = np.asarray(first_derivatives)
    if (states.ndim != 2 or first.ndim != 2 or first.shape[1] != states.shape[1]
            or not np.all(np.isfinite(first)) or np.any(states < 0)
            or not np.all(states == np.floor(states))):
        raise ValueError('Integer occupations and finite matching D1 required')
    n = len(states)
    if n*n > np.iinfo(np.uint64).max or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError('Resonance edges outside encodable catalog')
    if len(edges) and np.any((states[edges[:, 0]].sum(1)-states[edges[:, 1]].sum(1)) % 2):
        raise ValueError('Only even-parity mask changes may use this support')
    modes = [tuple(np.repeat(np.flatnonzero(s), s[s != 0].astype(int))) for s in states]
    lookup = {key: i for i, key in enumerate(modes)}
    if len(lookup) != n:
        raise ValueError('Duplicate occupation states')
    active = np.flatnonzero(np.any(first != 0, axis=0))
    neighbours = {}

    def adjacent(index):
        if index not in neighbours:
            key = modes[index]; found = set()
            for mode in active:
                plus = list(key); insort(plus, int(mode))
                target = lookup.get(tuple(plus))
                if target is not None:
                    found.add(target)
                if mode in key:
                    minus = list(key); minus.remove(mode)
                    target = lookup.get(tuple(minus))
                    if target is not None:
                        found.add(target)
            neighbours[index] = found
        return neighbours[index]

    keys = set()
    for i, j in edges:
        for endpoint, other in ((int(i), int(j)), (int(j), int(i))):
            for target in adjacent(other):
                keys.add(min(endpoint, target)*n+max(endpoint, target))
    ground = lookup.get(())
    if ground is not None:
        for i, key in enumerate(modes):
            if len(key) == 1:
                keys.add(min(i, ground)*n+max(i, ground))
    return np.asarray(sorted(keys), dtype=np.uint64)


def pairs_in_transition_keys(pairs, keys, catalog_size):
    """Membership without a dense catalog-by-catalog array."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    encoded = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.uint64)*np.uint64(catalog_size)
    encoded += np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.uint64)
    positions = np.searchsorted(keys, encoded)
    result = positions < len(keys)
    result[result] = keys[positions[result]] == encoded[result]
    return result
