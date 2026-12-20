"""Exact incremental counts of missing canonical pairs on a fixed reference.

A bare target enters the downward union at the lowest energy of any mixed
state containing it. A newly known Hermitian pair affects only sources whose
sparse supports contain one of its endpoints. No physical threshold is added.
"""
import numpy as np
from numba import njit
import sys


class SparsePairCoverage:
    """Exact computed pairs, with qualified symmetry/degree zeros implicit.

    Sorted neighbour indices are stored in both orientations for vectorized
    rectangular queries. Numerical zeros are registered just like nonzeros;
    absent allowed pairs remain unknown. Storage is O(N + P + S**2), not N**2.
    """

    def __init__(self, sectors, allowed, degree_selection=None):
        self.sectors = np.array(sectors, dtype=np.int32, copy=True)
        self.allowed = np.array(allowed, dtype=bool, copy=True)
        if self.allowed.ndim != 2 or self.allowed.shape[0] != self.allowed.shape[1]:
            raise ValueError('Square sector selection table required')
        if not np.array_equal(self.allowed, self.allowed.T):
            raise ValueError('Hermitian sector selection table required')
        if np.any(self.sectors < 0) or np.any(self.sectors >= len(self.allowed)):
            raise ValueError('Invalid symmetry sector')
        self.dtype = np.uint32 if len(self.sectors) <= 2**32 else np.uint64
        self.rows = [np.empty(0, self.dtype) for _ in self.sectors]
        self.degree_selection = degree_selection
        if degree_selection is not None and len(degree_selection.q3) != len(self.sectors):
            raise ValueError('Degree-selection catalog mismatch')

    def known(self, targets, source):
        targets = np.asarray(targets, dtype=np.int64)
        row = self.rows[int(source)]
        result = ~self.allowed[self.sectors[targets], self.sectors[source]]
        if self.degree_selection is not None:
            result |= self.degree_selection.zeros(targets, source)
        pos = np.searchsorted(row, targets)
        valid = pos < len(row)
        result[valid] |= row[pos[valid]] == targets[valid]
        return result

    def complete(self, targets, sources):
        return all(np.all(self.known(targets, int(j))) for j in sources)

    def missing_pairs(self, targets, sources):
        parts = []
        for j in sources:
            unknown = targets[~self.known(targets, int(j))]
            if len(unknown):
                parts.append(np.column_stack((np.minimum(unknown, j), np.maximum(unknown, j))))
        return (np.unique(np.concatenate(parts), axis=0) if parts
                else np.empty((0, 2), dtype=np.int64))

    def missing_prefix(self, targets, sources, maximum_pairs):
        """Return the exact sorted prefix without constructing the full union.

        For canonical row i, partners come from sources if i is a target,
        targets if i is a source, or their union if it belongs to both.
        Sorted unique rows and partners reproduce missing_pairs' ordering.
        """
        if (isinstance(maximum_pairs, bool) or not isinstance(maximum_pairs, (int, np.integer))
                or maximum_pairs < 0):
            raise ValueError('Nonnegative integer pair limit required')
        if maximum_pairs == 0:
            return np.empty((0, 2), dtype=np.int64)
        targets = np.unique(np.asarray(targets, dtype=np.int64))
        sources = np.unique(np.asarray(sources, dtype=np.int64))
        rows = np.union1d(targets, sources)
        is_target = np.isin(rows, targets, assume_unique=True)
        is_source = np.isin(rows, sources, assume_unique=True)
        parts, remaining = [], int(maximum_pairs)
        for i, target, source in zip(rows, is_target, is_source):
            partners = (sources[np.searchsorted(sources, i):] if target
                        else np.empty(0, dtype=np.int64))
            if source:
                extra = targets[np.searchsorted(targets, i):]
                partners = np.union1d(partners, extra) if target else extra
            unknown = partners[~self.known(partners, int(i))][:remaining]
            if len(unknown):
                parts.append(np.column_stack((np.full(len(unknown), i, dtype=np.int64), unknown)))
                remaining -= len(unknown)
                if remaining == 0:
                    break
        return np.concatenate(parts) if parts else np.empty((0, 2), dtype=np.int64)

    def add(self, pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if np.any(pairs < 0) or np.any(pairs >= len(self.rows)):
            raise ValueError('Pair outside reference catalog')
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        # Group queries by one endpoint; no catalog-sized rectangle is built.
        keep = np.zeros(len(pairs), bool)
        starts = np.r_[0, np.flatnonzero(np.diff(pairs[:, 0]))+1, len(pairs)] if len(pairs) else [0]
        for lo, hi in zip(starts[:-1], starts[1:]):
            keep[lo:hi] = ~self.known(pairs[lo:hi, 1], int(pairs[lo, 0]))
        new = pairs[keep]
        symmetric = np.concatenate((new, new[new[:, 0] != new[:, 1], ::-1]))
        if len(symmetric):
            symmetric = symmetric[np.argsort(symmetric[:, 0], kind='stable')]
            starts = np.r_[0, np.flatnonzero(np.diff(symmetric[:, 0]))+1, len(symmetric)]
            for lo, hi in zip(starts[:-1], starts[1:]):
                i = int(symmetric[lo, 0])
                self.rows[i] = np.union1d(self.rows[i], symmetric[lo:hi, 1].astype(self.dtype))
        return new

    def storage(self):
        arrays = [self.sectors, self.allowed, *self.rows]
        if self.degree_selection is not None:
            arrays += self.degree_selection.storage_arrays()
        return dict(representation='Sparse sorted symmetric neighbour indices; symmetry and qualified degree zeros implicit',
                    degree_selection=('PT2/D3 disjoint q3 supports, exact even degree 4'
                                      if self.degree_selection is not None else None),
                    array_bytes=sum(a.nbytes for a in arrays),
                    resident_container_bytes=sys.getsizeof(self)+sys.getsizeof(self.__dict__)
                    +sys.getsizeof(self.rows)+sum(sys.getsizeof(a) for a in arrays),
                    stored_directed_indices=sum(len(a) for a in self.rows),
                    index_bytes=np.dtype(self.dtype).itemsize,
                    dense_boolean_equivalent_bytes=len(self.rows)**2)


def coverage_complete(coverage, targets, sources):
    if isinstance(coverage, SparsePairCoverage):
        return coverage.complete(targets, sources)
    return bool(np.all(coverage[np.ix_(targets, sources)]))


def restore_pair_coverage(inventory, coverage, batches, maximum_pending_pairs=65536):
    """Replay bounded groups; use inventory=None for independent coverage only."""
    if maximum_pending_pairs <= 0:
        raise ValueError('Positive restore batch size required')
    pending, size, added = [], 0, 0
    for pairs in batches:
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        # Split unusually large archives too; transient storage stays bounded.
        for start in range(0, len(pairs), maximum_pending_pairs):
            part = pairs[start:start+maximum_pending_pairs]
            pending.append(part)
            size += len(part)
            if size >= maximum_pending_pairs:
                group = np.concatenate(pending)
                added += (len(coverage.add(group)) if inventory is None
                          else inventory.mark_known(group, coverage))
                pending, size = [], 0
    if pending:
        group = np.concatenate(pending)
        added += (len(coverage.add(group)) if inventory is None
                  else inventory.mark_known(group, coverage))
    return added


@njit(cache=True)
def _initial_counts(indptr, indices, energies, activation, sectors, allowed):
    n = len(energies)
    order = np.argsort(activation)
    sorted_activation = activation[order]
    prefix = np.zeros((len(allowed), n+1), np.int64)
    for k in range(n):
        prefix[:, k+1] = prefix[:, k]
        prefix[sectors[order[k]], k+1] += 1
    counts = np.zeros(n, np.int64)
    for source in range(n):
        cut = np.searchsorted(sorted_activation, energies[source], side='left')
        lo, hi = indptr[source], indptr[source+1]
        seen = np.zeros(len(allowed), np.int64)
        for p in range(lo, hi):
            j = indices[p]
            for sector in range(len(allowed)):
                if allowed[sector, sectors[j]]:
                    counts[source] += prefix[sector, cut]
            if activation[j] >= energies[source]:
                continue
            # Canonical pairs in the intersection of the two supports occur
            # twice in the rectangular inventory, except for the diagonal.
            for sector in range(len(allowed)):
                if allowed[sector, sectors[j]]:
                    counts[source] -= seen[sector]
            seen[sectors[j]] += 1
    return counts


@njit(cache=True)
def _decrement_counts(pairs, counts, row_ptr, row_sources, energies, activation):
    for k in range(len(pairs)):
        i, j = pairs[k, 0], pairs[k, 1]
        # Merge the sorted source lists containing either endpoint. Each
        # canonical pair reduces any affected source inventory exactly once.
        a, a_end = row_ptr[j], row_ptr[j+1]
        b, b_end = row_ptr[i], row_ptr[i+1]
        while a < a_end or b < b_end:
            sa = row_sources[a] if a < a_end else len(energies)
            sb = row_sources[b] if b < b_end else len(energies)
            source = min(sa, sb)
            needed = ((sa == source and activation[i] < energies[source]) or
                      (sb == source and activation[j] < energies[source]))
            if needed:
                counts[source] -= 1
                if counts[source] < 0:
                    raise ValueError('Negative incremental canonical pair count')
            if sa == source:
                a += 1
            if sb == source:
                b += 1


class CanonicalPairInventory:
    """Track the same inventories as explicit lower-state support unions."""

    def __init__(self, columns, energies, sectors, allowed, degree_selection=None):
        self.energies = np.asarray(energies)
        columns = columns.copy().tocsc()
        columns.eliminate_zeros()
        columns.sort_indices()
        self.indptr, self.indices = columns.indptr, columns.indices
        self.activation = np.full(len(energies), np.inf)
        np.minimum.at(self.activation, columns.indices,
                      np.repeat(self.energies, np.diff(columns.indptr)))
        rows = columns.tocsr()
        rows.sort_indices()
        self.row_ptr, self.row_sources = rows.indptr, rows.indices
        self.counts = _initial_counts(self.indptr, self.indices, self.energies,
                                      self.activation, np.asarray(sectors), np.asarray(allowed))
        if degree_selection is not None:
            self.implicit_degree_zero_counts = degree_selection.canonical_counts(
                self.indptr, self.indices, self.energies, self.activation,
                np.asarray(sectors), np.asarray(allowed))
            self.counts -= self.implicit_degree_zero_counts
            if np.any(self.counts < 0):
                raise ValueError('Invalid implicit degree-zero count')

    def mark_known(self, pairs, finite):
        """Register complete pairs and update exact sparse or dense coverage.

        Coverage must initially contain exactly the qualified implicit zeros.
        Restored journal pairs are registered through the same operation, so
        duplicates and later requests cannot decrement a count twice.
        """
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if isinstance(finite, SparsePairCoverage):
            new = finite.add(pairs)
        else:
            new = np.unique(np.sort(pairs, axis=1), axis=0)
            new = new[~finite[new[:, 0], new[:, 1]]]
            finite[new[:, 0], new[:, 1]] = True
            finite[new[:, 1], new[:, 0]] = True
        _decrement_counts(new, self.counts, self.row_ptr,
                          self.row_sources, self.energies, self.activation)
        return len(new)

    def supports(self, source):
        targets = np.flatnonzero(self.activation < self.energies[source])
        return targets, self.indices[self.indptr[source]:self.indptr[source+1]]
