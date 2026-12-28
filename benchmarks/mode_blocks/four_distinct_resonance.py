"""Exact quartic couplings without building unrelated rank-four monomials."""
from itertools import combinations
import numpy as np
from spectator_effective_operator import ladder_factor


def four_distinct_direct(operator, a, b):
    """Supplied q^4 and divergence-form p q q p terms for four changed modes."""
    a = np.asarray(a, np.int64); b = np.asarray(b, np.int64)
    shift = b-a; modes = np.flatnonzero(shift)
    if len(modes) != 4 or not np.all(abs(shift[modes]) == 1):
        raise ValueError('Four distinct singly changed modes required')
    value = operator.f4[tuple(modes)]
    for left, right in combinations(range(4), 2):
        rest = [i for i in range(4) if i not in (left, right)]
        i, j, k, l = modes[[left, right, *rest]]
        value -= operator.g2[i, j, k, l]*shift[i]*shift[j]
    return value*ladder_factor(a, shift)/4


def four_distinct_coupling(operator, a, b):
    """Same supplied-polynomial DD element, with exact virtual-path screening."""
    return four_distinct_direct(operator, a, b)+operator.second_order(tuple(a), tuple(b)).real
