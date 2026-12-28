"""Exact first-hit propagation without constructing spectra for scheduling."""
import numpy as np
from numba import njit
from numba.typed import List


@njit(cache=True)
def _propagate_frontier(energies, descending, initial, lower, first, second, totals, known):
    visits = np.empty((2, len(energies)))
    visits[0] = initial
    visits[1] = initial
    frontier = np.zeros_like(visits)
    for source in descending:
        if energies[source] <= 1e-9:
            continue
        if not known[source]:
            frontier[:, source] = visits[:, source]
            continue
        for m in range(2):
            total = totals[m, source]
            if total <= 0:
                continue
            row = first[source] if m == 0 else second[source]
            for j in range(len(lower[source])):
                # Same multiplication/division order as the full NumPy replay.
                flow = visits[m, source]*row[j]/total
                visits[m, lower[source][j]] += flow
    return frontier, visits


class FrontierOnlyPropagation:
    def __init__(self, energies, initial, acquired):
        self.energies = np.asarray(energies)
        self.descending = np.argsort(energies)[::-1].copy()
        self.initial = np.asarray(initial)
        self.known = np.zeros(len(energies), bool)
        self.totals = np.zeros((2, len(energies)))
        self.lower, self.first, self.second = List(), List(), List()
        for _ in energies:
            self.lower.append(np.empty(0, np.int64))
            self.first.append(np.empty(0, np.float64))
            self.second.append(np.empty(0, np.float64))
        for source, (lower, rates) in acquired.items():
            self.add(source, lower, rates)

    def add(self, source, lower, rates):
        lower = np.ascontiguousarray(lower, dtype=np.int64)
        rates = np.asarray(rates, dtype=np.float64)
        if rates.shape != (2, len(lower)) or np.any(rates < 0) or not np.all(np.isfinite(rates)):
            raise ValueError('Finite nonnegative complete source rates required')
        if np.any(self.energies[lower] >= self.energies[source]):
            raise ValueError('Strictly downward rates required')
        self.lower[source] = lower
        self.first[source] = np.ascontiguousarray(rates[0])
        self.second[source] = np.ascontiguousarray(rates[1])
        # NumPy summation exactly matches the full replay, including its reduction order.
        self.totals[:, source] = [rates[m].sum() for m in range(2)]
        self.known[source] = True

    def propagate(self):
        return _propagate_frontier(self.energies, self.descending, self.initial,
            self.lower, self.first, self.second, self.totals, self.known)
