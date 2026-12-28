"""Exact second-order moments at net ladder degree seven.

At this degree every step is monotone. Only two cubic Hamiltonian steps
and one linear dipole step can contribute. Reuse the same signed partitions
for the two wave terms, the normalization and the dipole sandwich.
"""
from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.typed import Dict

from matrix_trinity.native_resonant_property import (
    _bare, _find_code, _hash, _internal_code, _same_ints, _weight,
)


Tables = namedtuple('Tables', 'lookup reverse gaps')


@njit(cache=True, inline='always')
def _code(a, b, c, radix):
    # The caller preserves token order.
    return (a*radix+b)*radix+c


@njit(cache=True)
def prepare(data):
    radix = 2*len(data.omega)+1
    if radix**3 > 2**22:
        raise ValueError('Degree-seven lookup exceeds the workspace limit')
    lookup = np.full(radix**3, -1, np.int32)
    reverse = np.full(data.offsets[1], -1, np.int64)
    gaps = np.empty(data.offsets[1], np.float64)
    for g in range(data.offsets[1]):
        shift = data.shifts[g].astype(np.int64)
        if np.abs(shift).sum() != 3:
            continue
        tokens = np.empty(3, np.int64)
        k = 0
        for mode, value in enumerate(shift):
            for _ in range(abs(value)):
                tokens[k] = 2*mode+1+(value > 0)
                k += 1
        lookup[_code(tokens[0], tokens[1], tokens[2], radix)] = g
        reverse[g] = _find_code(0, -shift, np.uint64(0)-data.hashes[g], data)
        if reverse[g] < 0:
            raise ValueError('Degree-seven kernel requires Hermitian cubic support')
        gaps[g] = -np.dot(data.omega, shift.astype(np.float64))
    return Tables(lookup, reverse, gaps)


def workspace():
    return Dict.empty(key_type=types.uint64,
                      value_type=types.Tuple((types.int64[::1], types.int64[:, ::1])))


@njit(cache=True)
def _plan(shift, code, data, tables, cache):
    if code in cache:
        row, plan = cache[code]
        if _same_ints(row, shift):
            return plan
    tokens = np.empty(6, np.int64)
    complement = np.empty(3, np.int64)
    rows = np.empty((140, 3), np.int64)  # at most 7 times binomial(6,3)
    count = 0
    radix = 2*len(shift)+1
    for d in range(data.offsets[2], data.offsets[3]):
        k = 0
        for mode, value in enumerate(shift-data.shifts[d]):
            if k+abs(value) > 6:
                k = -1
                break
            for _ in range(abs(value)):
                tokens[k] = 2*mode+1+(value > 0)
                k += 1
        if k != 6:
            continue
        start = count
        for a in range(4):
            for b in range(a+1, 5):
                for c in range(b+1, 6):
                    g = tables.lookup[_code(tokens[a], tokens[b], tokens[c], radix)]
                    if g < 0:
                        continue
                    duplicate = False
                    for i in range(start, count):
                        duplicate |= rows[i, 1] == g
                    if duplicate:
                        continue
                    k = 0
                    for i in range(6):
                        if i != a and i != b and i != c:
                            complement[k] = tokens[i]
                            k += 1
                    h = tables.lookup[_code(complement[0], complement[1], complement[2], radix)]
                    if h >= 0:
                        rows[count, 0], rows[count, 1], rows[count, 2] = d, g, h
                        count += 1
    plan = rows[:count].copy()
    if len(cache) < 32768:
        cache[code] = (shift, plan)
    return plan


@njit(cache=True)
def _cubic(g, n, ncode, data, tables, wave_needed=True):
    if g < 0:
        return 0j, 0j, 0j
    term = data.terms[g]
    value = 0j
    for i in range(term, data.terms[g+1]):
        value += _weight(i, n, data)*data.hamiltonian_coefficients[i]
    if not wave_needed:
        return value, 0j, 0j
    if _internal_code(n, data.shifts[g].astype(np.int64), ncode, data):
        return value, 0j, value
    if abs(value) <= 1e-12:
        return value, 0j, 0j
    gap = tables.gaps[g]
    if abs(gap) <= data.tolerance:
        raise ValueError('unresolved native resonant property denominator')
    return value, value/gap, 0j


@njit(cache=True)
def _wave(n, code, change, data, tables, plan, reverse):
    if _internal_code(n, change, code, data):
        return 0j
    c_w = 0j
    w_c = 0j
    for row in plan:
        g, h = row[1], row[2]
        if reverse:
            g, h = tables.reverse[g], tables.reverse[h]
        if g < 0 or h < 0:
            continue
        _, w, internal = _cubic(g, n, code, data, tables)
        if w != 0 or internal != 0:
            c, next_w, _ = _cubic(h, n+data.shifts[g],
                                  np.uint64(code+data.hashes[g]), data, tables, internal != 0)
            c_w += c*w
            w_c += next_w*internal
    value = c_w-w_c
    if abs(value) <= 1e-12:
        return 0j
    gap = -np.dot(data.omega, change.astype(np.float64))
    if abs(gap) <= data.tolerance:
        raise ValueError('unresolved native resonant property denominator')
    return value/gap


@njit(cache=True)
def _norm(n, end, code, endcode, change, data, tables, plan):
    if not _internal_code(n, change, code, data):
        return 0j
    value = 0j
    for row in plan:
        _, w, _ = _cubic(row[1], n, code, data, tables)
        if w != 0:
            _, adj, _ = _cubic(tables.reverse[row[2]], end, endcode, data, tables)
            value += adj.conjugate()*w
    return value


@njit(nogil=True, cache=True)
def saturated_moments(initial, final, data, tables, cache):
    if np.isfinite(data.support_wave_limit):
        raise ValueError('Use native support checks when a finite limit is active')
    result = np.zeros((len(initial), data.coefficients.shape[1]), np.complex128)
    for i, (n, m) in enumerate(zip(initial, final)):
        shift = m-n
        if np.abs(shift).sum() != 7:
            raise ValueError('Expected a seven-quantum pair')
        ncode, mcode = _hash(n, data.weights), _hash(m, data.weights)
        plan = _plan(shift, np.uint64(mcode-ncode), data, tables, cache)
        first = 0
        while first < len(plan):
            d = plan[first, 0]
            last = first+1
            while last < len(plan) and plan[last, 0] == d:
                last += 1
            group = plan[first:last]
            ds, dc = data.shifts[d], data.hashes[d]
            change = shift-ds
            forward = _wave(n, ncode, change, data, tables, group, False)
            backward = _wave(m, mcode, -change, data, tables, group, True).conjugate()
            right = _norm(n, m-ds, ncode, np.uint64(mcode-dc), change, data, tables, group)
            left = _norm(n+ds, m, np.uint64(ncode+dc), mcode, change, data, tables, group)
            result[i] += _bare(d, m-ds, data)*(forward-.5*right)
            result[i] += _bare(d, n, data)*(backward-.5*left)
            for row in group:
                g, h = row[1], row[2]
                _, w, _ = _cubic(g, n, ncode, data, tables)
                if w != 0:
                    _, adj, _ = _cubic(tables.reverse[h], m, mcode, data, tables)
                    if adj != 0:
                        result[i] += _bare(d, n+data.shifts[g], data)*(adj.conjugate()*w)
            first = last
    return result
