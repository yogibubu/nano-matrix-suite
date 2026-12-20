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


@njit(cache=True)
def _extend_frontier(source, energies, descending, positions, lower, first,
                     second, totals, known, frontier, visits):
    """Propagate only mass released by one previously unresolved source."""
    delta=np.zeros_like(visits)
    delta[:,source]=visits[:,source]
    frontier[:,source]=0.
    for index in range(positions[source],len(descending)):
        j=descending[index]
        if j!=source:
            visits[:,j]+=delta[:,j]
        if energies[j]<=1e-9:
            continue
        if not known[j]:
            frontier[:,j]+=delta[:,j]
            continue
        for m in range(2):
            weight=delta[m,j]
            total=totals[m,j]
            if weight==0. or total<=0.:
                continue
            row=first[j] if m==0 else second[j]
            for k in range(len(lower[j])):
                delta[m,lower[j][k]]+=weight*row[k]/total


class IncrementalFrontierPropagation(FrontierOnlyPropagation):
    """Maintain exact DAG first-hit flow as newly completed columns arrive.

    Initial restoration and replacements use the full predecessor replay.
    New columns propagate only newly released mass through known descendants.
    Floating-point summation may differ from a full replay; independent final
    probability/energy checks remain mandatory. Returned arrays are snapshots.
    """
    def __init__(self,energies,initial,acquired):
        self._frontier=None
        self._visits=None
        super().__init__(energies,initial,acquired)
        self.positions=np.empty(len(energies),np.int64)
        self.positions[self.descending]=np.arange(len(energies))

    def add(self,source,lower,rates):
        replacement=bool(self.known[source])
        super().add(source,lower,rates)
        if replacement:
            self._frontier=None
            self._visits=None
        elif self._frontier is not None and np.any(self._visits[:,source]):
            _extend_frontier(source,self.energies,self.descending,self.positions,
                self.lower,self.first,self.second,self.totals,self.known,
                self._frontier,self._visits)

    def propagate(self):
        if self._frontier is None:
            self._frontier,self._visits=super().propagate()
        return self._frontier.copy(),self._visits.copy()
