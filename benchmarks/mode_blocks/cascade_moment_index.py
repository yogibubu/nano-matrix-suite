"""Incremental sparse coherent contractions of completed bare moments."""
import numpy as np
from numba import njit


@njit(cache=True)
def _lower_amplitudes(indptr, indices, data, lower, contracted):
    amplitudes = np.zeros((len(lower), contracted.shape[1]), np.complex128)
    for k in range(len(lower)):
        j = lower[k]
        for pos in range(indptr[j], indptr[j+1]):
            coefficient = data[pos].conjugate()
            row = indices[pos]
            for component in range(contracted.shape[1]):
                amplitudes[k, component] += coefficient*contracted[row, component]
    return amplitudes


class PreparedCascadeProjection:
    """Reuse sparse supports and project lower columns without copying blocks."""

    def __init__(self, columns, energies, activation=None):
        if columns.format != 'csc' or not columns.has_sorted_indices:
            raise ValueError('Sorted CSC reference columns required')
        self.columns, self.energies = columns, energies
        if activation is None:
            activation = np.full(len(energies), np.inf)
            np.minimum.at(activation, columns.indices,
                          np.repeat(energies, np.diff(columns.indptr)))
        self.activation = activation

    def targets(self, source):
        return np.flatnonzero(self.activation < self.energies[source])

    def amplitudes(self, lower, contracted):
        c = self.columns
        return _lower_amplitudes(c.indptr, c.indices, c.data, lower, contracted)


class SparseMomentIndex:
    """Index nonzero moments by the ket endpoint; retain all complex phases.

    Completed canonical pairs must be supplied once, as in the acquisition
    journal. Zero moments stay in the separate coverage inventory. Storage is
    linear in nonzero pairs and state count, with no state-pair rectangle.
    """

    def __init__(self, size):
        self.size = int(size)
        self.rows = [[] for _ in range(self.size)]

    def add(self, pairs, orders):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        orders = np.asarray(orders)
        if (orders.ndim != 3 or orders.shape[0] != len(pairs)
                or orders.shape[2] != 6):
            raise ValueError('Six-component coherent orders required')
        if np.any(pairs < 0) or np.any(pairs >= self.size) or np.any(pairs[:, 0] > pairs[:, 1]):
            raise ValueError('Canonical pairs inside the catalog required')
        # Sum perturbative orders before squaring. Cancellation is physical.
        values = orders.sum(axis=1)
        keep = np.any(values != 0, axis=1)
        i, j = pairs[keep].T
        values = values[keep]
        off = i != j
        ket = np.concatenate((j, i[off]))
        bra = np.concatenate((i, j[off]))
        moment = np.concatenate((values.conjugate(), values[off]))
        order = np.argsort(ket, kind='stable')
        ket, bra, moment = ket[order], bra[order], moment[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ket))+1, len(ket)]
        for lo, hi in zip(starts[:-1], starts[1:]):
            if hi > lo:
                self.rows[int(ket[lo])].append((bra[lo:hi].copy(), moment[lo:hi].copy()))

    def contract(self, ids, coefficients):
        result = np.zeros((self.size, 6), dtype=complex)
        for j, coefficient in zip(ids, coefficients):
            for bra, moment in self.rows[int(j)]:
                # Each journal batch contains unique canonical pairs, hence
                # each bra occurs once in a chunk. Chunks accumulate in order.
                result[bra] += coefficient*moment
        return result

    def compact(self):
        """Merge restored chunks once before a full replay, preserving rows.

        Unique canonical input pairs give unique bra indices for each ket.
        Joining chunks changes no addition order for any output amplitude.
        Subsequent acquisition batches can still be appended normally.
        """
        for ket, chunks in enumerate(self.rows):
            if len(chunks) > 1:
                self.rows[ket] = [(np.concatenate([x[0] for x in chunks]),
                                   np.concatenate([x[1] for x in chunks]))]
