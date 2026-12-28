"""Exact degree zeros of the retained PT2/D3 bare property operator.

Orders zero and two have odd ladder parity and maximum degrees one and seven;
order one has even parity and maximum degree four. Two q=3 occupations with
disjoint occupied modes require six ladder operations and even parity. Their
three retained moments therefore vanish, including momentum and metric terms.
Mixed-state moments are still projected over every remaining bare pair.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _zeros(targets, source, q3, active):
    result = np.zeros(len(targets), np.bool_)
    if not q3[source]:
        return result
    for p in range(len(targets)):
        i = targets[p]
        if not q3[i]:
            continue
        overlap = False
        for a in range(3):
            if active[source, a] < 0:
                break
            for b in range(3):
                if active[i, b] == active[source, a]:
                    overlap = True
        result[p] = not overlap
    return result


@njit(cache=True)
def _paired_zeros(pairs, q3, active):
    result = np.zeros(len(pairs), np.bool_)
    for p in range(len(pairs)):
        i, j = pairs[p]
        if not q3[i] or not q3[j]:
            continue
        overlap = False
        for a in range(3):
            if active[j, a] < 0:
                break
            for b in range(3):
                if active[i, b] == active[j, a]:
                    overlap = True
        result[p] = not overlap
    return result


@njit(cache=True, inline='always')
def _before(values, pointers, key, energy):
    lo, hi = pointers[key], pointers[key+1]
    start = lo
    while lo < hi:
        middle = (lo+hi)//2
        if values[middle] < energy:
            lo = middle+1
        else:
            hi = middle
    return lo-start


@njit(cache=True)
def _canonical_zeros(indptr, indices, energies, activation, sectors, allowed,
                     q3, patterns, signs, pointers, times, total_ptr, total_times):
    """Inclusion-exclusion of active-mode subsets, with canonical deduplication."""
    counts = np.zeros(len(energies), np.int64)
    seen = np.zeros(len(pointers)-1, np.int64)
    stamp = np.zeros(len(seen), np.int64)
    ns = len(allowed)
    for source in range(len(energies)):
        epoch = source+1
        seen_total = np.zeros(ns, np.int64)
        total = np.zeros(ns, np.int64)
        for sector in range(ns):
            total[sector] = _before(total_times, total_ptr, sector, energies[source])
        for pos in range(indptr[source], indptr[source+1]):
            j = indices[pos]
            if not q3[j]:
                continue
            duplicate = 0
            intersects_lower = activation[j] < energies[source]
            for sector in range(ns):
                if not allowed[sector, sectors[j]]:
                    continue
                overlap = 0
                seen_overlap = 0
                for slot in range(7):
                    pattern = patterns[j, slot]
                    if pattern < 0:
                        continue
                    key = pattern*ns+sector
                    overlap += signs[slot]*_before(times, pointers, key, energies[source])
                    if intersects_lower and stamp[key] == epoch:
                        seen_overlap += signs[slot]*seen[key]
                counts[source] += total[sector]-overlap
                if intersects_lower:
                    duplicate += seen_total[sector]-seen_overlap
            counts[source] -= duplicate
            if intersects_lower:
                seen_total[sectors[j]] += 1
                for slot in range(7):
                    pattern = patterns[j, slot]
                    if pattern < 0:
                        continue
                    key = pattern*ns+sectors[j]
                    if stamp[key] != epoch:
                        stamp[key] = epoch
                        seen[key] = 0
                    seen[key] += 1
    return counts


class PT2D3DegreeSelection:
    """Conservative q3 rule; other excitation orders retain their old coverage."""

    def __init__(self, states):
        states = np.asarray(states)
        if states.ndim != 2 or states.dtype.kind not in 'iu' or np.any(states < 0):
            raise ValueError('Nonnegative integer occupations required')
        self.q3 = states.sum(axis=1) == 3
        self.active = np.full((len(states), 3), -1, np.int32)
        for i in np.flatnonzero(self.q3):
            occupied = np.flatnonzero(states[i])
            self.active[i, :len(occupied)] = occupied
        self.modes = states.shape[1]

    def zeros(self, targets, source):
        return _zeros(np.asarray(targets, np.int64), int(source), self.q3, self.active)

    def validate_moments(self, pairs, orders):
        zero = _paired_zeros(np.asarray(pairs, np.int64), self.q3, self.active)
        if np.any(np.asarray(orders)[zero]):
            raise ValueError('Nonzero saved moment contradicts exact degree selection')

    def canonical_counts(self, indptr, indices, energies, activation, sectors, allowed):
        ns = len(allowed)
        codes = np.full((len(self.q3), 7), -1, np.int64)
        signs = np.array([1, 1, -1, 1, -1, -1, 1], np.int64)
        for slot in range(7):
            bits = [bit for bit in range(3) if (slot+1) & (1 << bit)]
            selected = np.flatnonzero(self.q3 & (self.active[:, bits[-1]] >= 0))
            code = np.zeros(len(selected), np.int64)
            for bit in bits:
                code = code*(self.modes+1)+self.active[selected, bit]+1
            codes[selected, slot] = code
        valid = codes >= 0
        unique, inverse = np.unique(codes[valid], return_inverse=True)
        patterns = np.full(codes.shape, -1, np.int64)
        patterns[valid] = inverse
        rows = np.nonzero(valid)[0]
        keys = inverse*ns+sectors[rows]
        order = np.lexsort((activation[rows], keys))
        pointers = np.r_[0, np.cumsum(np.bincount(keys, minlength=len(unique)*ns))]
        times = activation[rows[order]]
        rows = np.flatnonzero(self.q3)
        order = np.lexsort((activation[rows], sectors[rows]))
        total_ptr = np.r_[0, np.cumsum(np.bincount(sectors[rows], minlength=ns))]
        return _canonical_zeros(indptr, indices, energies, activation, sectors, allowed,
                                self.q3, patterns, signs, pointers, times,
                                total_ptr, activation[rows[order]])

    def storage_arrays(self):
        return [self.q3, self.active]


def pt2_d3_selection(states):
    """Bind the rule to the implemented operator ranks, with no fitted cutoff."""
    from matrix_trinity.native_resonant_property import _DEGREES
    if tuple(_DEGREES[[2, 16, 24]]) != (1, 4, 7):
        raise ValueError('Unqualified native property degrees')
    return PT2D3DegreeSelection(states)
