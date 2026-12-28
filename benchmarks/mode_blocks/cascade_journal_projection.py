"""Independent coherent projection by scanning canonical journal batches."""
import numpy as np


class JournalMomentProjection:
    """Keep canonical moments and scan endpoints, independently of the ket index.

    Each unique canonical pair is supplied once. Storage and scans are linear
    in saved pairs; contraction never allocates a state-pair rectangle. The
    source coefficient order is retained, including complex conjugation on
    the upper triangle and diagonal.
    """

    def __init__(self, size):
        self.size = int(size)
        self.batches = []

    def add(self, pairs, orders):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        orders = np.asarray(orders)
        if orders.ndim != 3 or orders.shape[0] != len(pairs) or orders.shape[2] != 6:
            raise ValueError('Six-component coherent orders required')
        if np.any(pairs < 0) or np.any(pairs >= self.size) or np.any(pairs[:, 0] > pairs[:, 1]):
            raise ValueError('Canonical pairs inside the catalog required')
        self.batches.append((pairs.copy(), orders.sum(axis=1)))

    def contract(self, ids, coefficients):
        ids = np.asarray(ids, dtype=np.int64)
        coefficients = np.asarray(coefficients)
        if ids.ndim != 1 or coefficients.shape != ids.shape or len(np.unique(ids)) != len(ids):
            raise ValueError('Unique source indices and matching coefficients required')
        if np.any(ids < 0) or np.any(ids >= self.size):
            raise ValueError('Source indices outside catalog')
        positions = np.full(self.size, -1, dtype=np.int64)
        positions[ids] = np.arange(len(ids))
        bras, kets, moments = [], [], []
        for pairs, values in self.batches:
            a, b = pairs.T
            upper = positions[b] >= 0
            lower = (positions[a] >= 0) & (a != b)
            for bra, ket, mask, conjugate in ((a, b, upper, True), (b, a, lower, False)):
                if np.any(mask):
                    bras.append(bra[mask])
                    kets.append(positions[ket[mask]])
                    selected = values[mask]
                    moments.append(selected.conjugate() if conjugate else selected)
        result = np.zeros((self.size, 6), dtype=complex)
        if bras:
            bra = np.concatenate(bras)
            ket = np.concatenate(kets)
            moment = np.concatenate(moments)
            order = np.argsort(ket, kind='stable')
            np.add.at(result, bra[order], coefficients[ket[order], None]*moment[order])
        return result
