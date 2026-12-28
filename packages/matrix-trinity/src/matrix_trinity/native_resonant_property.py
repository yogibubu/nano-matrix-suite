"""Native occupation-masked PT2 properties from finite tensor-shift convolutions.

No virtual-state cutoff is used. The normalized wave operator and its direct
resonance exclusions are those of reduced_resonant_transitions. Scalar field
contractions are shared by all property components. Hashes accelerate lookup;
every candidate is checked against the full integer shift, so collisions cannot
alter a coefficient and there is no packed-word limit on the number of modes.
"""
from collections import namedtuple, OrderedDict
from copy import copy
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import os
import sys
from pathlib import Path
from threading import Lock, local

import numpy as np
from numba import njit, types
from numba.typed import Dict
from scipy.sparse.linalg import LinearOperator

from .reduced_resonant_transitions import PairReducedField, PairReducedProperty, _gf2_reduce

_FieldCache = namedtuple('_FieldCache', 'kinds occupations shifts values statistics joins join_used join_limit join_statistics shared_joins')

_Data = namedtuple('_Data', 'omega shifts hashes weights offsets terms modes annih creation coefficients hamiltonian_coefficients property_term_start mask_states mask_hashes mask_offsets mask_targets tolerance include_electrical fermi_groups fermi_zero support_wave_limit fuse_wave_products', defaults=(np.inf, False))


@njit(cache=True)
def _hash(row, weights):
    value = np.uint64(0)
    for i in range(len(row)):
        value += np.uint64(row[i])*weights[i]
    return value


@njit(cache=True, inline='always')
def _same_ints(left, right):
    # Internal arrays have validated compatible lengths. Stop at the first
    # mismatch without allocating an elementwise comparison array.
    for i in range(len(right)):
        if left[i] != right[i]:
            return False
    return True


@njit(cache=True, inline='always')
def _same_target(target, n, shift):
    for i in range(len(n)):
        if target[i] != n[i]+shift[i]:
            return False
    return True


@njit(cache=True)
def _find(kind, shift, data):
    return _find_code(kind, shift, _hash(shift, data.weights), data)


@njit(cache=True)
def _find_code(kind, shift, code, data):
    first, last = data.offsets[kind], data.offsets[kind+1]
    lo, hi = first, last
    while lo < hi:
        mid = (lo+hi)//2
        if data.hashes[mid] < code:
            lo = mid+1
        else:
            hi = mid
    while lo < last and data.hashes[lo] == code:
        if _same_ints(data.shifts[lo], shift):
            return lo
        lo += 1
    return -1


@njit(cache=True)
def _find_difference(kind, total, part, code, data):
    """Lookup a shift difference without allocating or hashing its vector."""
    lo, last = data.offsets[kind], data.offsets[kind+1]
    hi = last
    while lo < hi:
        mid = (lo+hi)//2
        if data.hashes[mid] < code:
            lo = mid+1
        else:
            hi = mid
    while lo < last and data.hashes[lo] == code:
        same = True
        for i in range(len(total)):
            if data.shifts[lo, i] != total[i]-part[i]:
                same = False
                break
        if same:
            return lo
        lo += 1
    return -1


@njit(cache=True, inline='always')
def _valid_difference_step(n, total, part):
    for i in range(len(n)):
        if n[i]+total[i]-part[i] < 0:
            return False
    return True


@njit(cache=True)
def _internal(n, shift, data):
    return _internal_code(n, shift, _hash(n, data.weights), data)


@njit(cache=True)
def _internal_code(n, shift, code, data):
    if not np.any(shift):
        return True
    if len(data.fermi_groups) and np.sum(shift) % 2:
        group = _find(0, shift, data)
        if group >= 0 and data.fermi_groups[group]:
            value = 0j
            for term in range(data.terms[group], data.terms[group+1]):
                value += _weight(term, n, data)*data.hamiltonian_coefficients[term]
            if abs(value) >= data.fermi_zero:
                return True
    lo, hi = 0, len(data.mask_states)
    while lo < hi:
        mid = (lo+hi)//2
        if data.mask_hashes[mid] < code:
            lo = mid+1
        else:
            hi = mid
    while lo < len(data.mask_states) and data.mask_hashes[lo] == code:
        if _same_ints(data.mask_states[lo], n):
            # Partner states are lexicographically sorted at preparation.
            # Compare the virtual target n+shift without allocating its vector.
            first, last = data.mask_offsets[lo], data.mask_offsets[lo+1]
            end = last
            while first < last:
                mid = (first+last)//2
                before = False
                for mode in range(len(n)):
                    target = n[mode]+shift[mode]
                    if data.mask_targets[mid, mode] != target:
                        before = data.mask_targets[mid, mode] < target
                        break
                if before:
                    first = mid+1
                else:
                    last = mid
            if first < end and _same_target(data.mask_targets[first], n, shift):
                return True
        lo += 1
    return False


@njit(cache=True, inline='always')
def _weight(term, n, data):
    weight = 1.
    for j in range(data.modes.shape[1]):
        mode = data.modes[term, j]
        if mode < 0:
            break
        occ = n[mode]
        a, b = data.creation[term, j], data.annih[term, j]
        if occ < b:
            return 0.
        for k in range(b):
            weight *= np.sqrt(occ-k)
        for k in range(a):
            weight *= np.sqrt(occ-b+k+1)
    return weight


@njit(cache=True)
def _bare(group, n, data):
    result = np.zeros(data.coefficients.shape[1], np.complex128)
    if group >= 0:
        for term in range(data.terms[group], data.terms[group+1]):
            weight = _weight(term, n, data)
            if weight:
                if term<data.property_term_start:result += weight*data.hamiltonian_coefficients[term]
                else:result += weight*data.coefficients[term-data.property_term_start]
    return result


@njit(cache=True, inline='always')
def _cache_slot(kind, n, shift, data, cache):
    if not len(cache.kinds):
        return -1
    code = (_hash(n, data.weights)*np.uint64(0x9e3779b97f4a7c15)
            ^ _hash(shift, data.weights) ^ np.uint64(kind*104729))
    return np.int64(code & np.uint64(len(cache.kinds)-1))


@njit(cache=True, inline='always')
def _remember(slot, kind, n, shift, value, cache):
    if slot >= 0:
        if cache.occupations.itemsize == 1:
            # An out-of-range request remains fully evaluated, but must never
            # leave a truncated key that could alias a later small occupation.
            cache.kinds[slot] = -1
            for i in range(len(n)):
                if n[i] < -128 or n[i] > 127 or shift[i] < -128 or shift[i] > 127:
                    return value
                cache.occupations[slot, i] = n[i]
                cache.shifts[slot, i] = shift[i]
            cache.values[slot] = value
            cache.kinds[slot] = kind
            return value
        cache.kinds[slot] = kind
        cache.occupations[slot] = n
        cache.shifts[slot] = shift
        cache.values[slot] = value
    return value


@njit(cache=True, inline='always')
def _admissible(n, shift, degree):
    changed = 0
    for i in range(len(n)):
        if n[i] < 0 or n[i]+shift[i] < 0:
            return False
        changed += abs(shift[i])
        if changed > degree:
            return False
    return True


@njit(cache=True, inline='always')
def _valid_step(n, shift):
    for i in range(len(n)):
        if n[i]+shift[i] < 0:
            return False
    return True


# Products refer only to lower nodes except normalization's product node;
# that branch immediately descends to first-order wave operators.
_PRODUCTS = np.array([
    [8, 0, 5, 0, 1], [9, 5, 6, 0, 1], [13, 7, 5, 0, 1],
    [14, 2, 5, 2, 0], [15, 7, 2, 2, 1],
    [17, 7, 3, 3, 1], [18, 3, 5, 3, 0],
    [19, 11, 2, 2, 1], [20, 2, 10, 2, 0],
    [21, 7, 14, 0, 0], [22, 12, 2, 2, 1], [23, 2, 12, 2, 0]], dtype=np.int64)

# Exact tensor degrees, not excitation cutoffs: a product cannot change more
# oscillator quanta than the sum of the ranks of its factors.
_DEGREES = np.array([3, 4, 1, 2, 3, 3, 3, 3, 6, 6, 6, 6, 6, 6,
                     4, 4, 4, 5, 5, 7, 7, 7, 7, 7, 7], dtype=np.int64)


_SUM_NODES = np.array([[3, 15, 14, -1, -1, -1, -1, -1],
                       [4, 17, 18, 19, 20, 21, 22, 23]], dtype=np.int64)


@njit(cache=True, inline='always')
def _difference_within_degree(total, part, degree):
    changed = 0
    for i in range(len(total)):
        changed += abs(total[i]-part[i])
        if changed > degree:
            return False
    return True


@njit
def _add_cubic_join(candidate, shift, shift_code, data, found):
    left, right = 0, 0
    for mode in range(len(shift)):
        left += abs(candidate[mode])
        right += abs(candidate[mode]-shift[mode])
        if left > 3 or right > 3:
            return
    if left % 2 != 1 or right % 2 != 1:
        return
    group = _find(0, candidate, data)
    if group >= 0 and _find_difference(0, shift, candidate, np.uint64(shift_code-data.hashes[group]), data) >= 0:
        found.add(group)


@njit
def _cubic_join_groups(shift, data):
    """Exact changed-quanta splits and at most two cancelling pairs.

    Called only at net degree two, four or six. Sorted group indices retain
    the original hash-ordered support traversal, including hash collisions.
    """
    degree = np.abs(shift).sum()
    shift_code = _hash(shift, data.weights)
    active = np.flatnonzero(shift)
    radices = np.abs(shift[active])+1
    count = 1
    for radix in radices:
        count *= radix
    found = set([np.int64(-1)])
    found.remove(np.int64(-1))
    for code in range(count):
        base = np.zeros(len(shift), np.int64)
        value, left = code, 0
        for k in range(len(active)):
            amount = value % radices[k]
            value //= radices[k]
            base[active[k]] = amount if shift[active[k]] > 0 else -amount
            left += amount
        right = degree-left
        if left > 3 or right > 3:
            continue
        spare = min(3-left, 3-right)
        _add_cubic_join(base, shift, shift_code, data, found)
        if spare >= 1:
            for i in range(len(shift)):
                for sign_i in (-1, 1):
                    base[i] += sign_i
                    _add_cubic_join(base, shift, shift_code, data, found)
                    base[i] -= sign_i
        if spare >= 2:
            for i in range(len(shift)):
                for j in range(i, len(shift)):
                    for sign_i in (-1, 1):
                        for sign_j in (-1, 1):
                            base[i] += sign_i
                            base[j] += sign_j
                            _add_cubic_join(base, shift, shift_code, data, found)
                            base[i] -= sign_i
                            base[j] -= sign_j
    result = np.empty(len(found), np.int64)
    for k, group in enumerate(found):
        result[k] = group
    return np.sort(result)


@njit(cache=True)
def _saturated_product_groups(support, other, shift, data):
    """Enumerate exact rank-saturated joins without scanning primitive tables.

    At maximum net degree no opposite-signed ladder changes can cancel.
    Every factor is a signed allocation of the changed quanta. Sorting the
    resulting support indices preserves the predecessor summation order.
    """
    active=np.flatnonzero(shift)
    radices=np.abs(shift[active])+1
    count=1
    for radix in radices:count*=radix
    found=np.empty(count,np.int64);size=0
    shift_code=_hash(shift,data.weights)
    for code in range(count):
        candidate=np.zeros(len(shift),np.int64)
        rest=code;degree=0;candidate_code=np.uint64(0)
        for k in range(len(active)):
            amount=rest%radices[k];rest//=radices[k];degree+=amount
            mode=active[k];value=amount if shift[mode]>0 else -amount
            candidate[mode]=value
            candidate_code+=np.uint64(value)*data.weights[mode]
        if degree!=_DEGREES[support]:continue
        group=_find_code(support,candidate,candidate_code,data)
        if group>=0 and _find_difference(other,shift,candidate,np.uint64(shift_code-candidate_code),data)>=0:
            found[size]=group;size+=1
    return np.sort(found[:size])


@njit
def _product_groups(support, other, shift, data, memo):
    """Exact primitive-support joins, independent of oscillator occupations.

    Each worker owns its bounded dictionary. Hash collisions are checked against
    the complete integer shift and can only evict an entry, never change a join.
    Candidate order is identical to the original primitive-group traversal.
    """
    shift_code = _hash(shift, data.weights)
    code = shift_code ^ np.uint64((support+1)*104729+(other+1)*1000003)
    if len(memo.shared_joins) and code in memo.shared_joins:
        stored_shift, groups = memo.shared_joins[code]
        if (stored_shift[-2] == support and stored_shift[-1] == other
                and _same_ints(stored_shift, shift)):
            memo.join_statistics[0] += 1
            return groups
    if code in memo.joins:
        stored_shift, groups = memo.joins[code]
        if (stored_shift[-2] == support and stored_shift[-1] == other
                and _same_ints(stored_shift, shift)):
            memo.join_statistics[0] += 1
            return groups
    memo.join_statistics[1] += 1
    degree = np.abs(shift).sum()
    cubic_groups = data.offsets[1]-data.offsets[0]
    # At distance two, cancellation enumeration pays off only for larger
    # supports. This switches exact algorithms, never numerical cutoffs.
    support_count = data.offsets[support+1]-data.offsets[support]
    other_count = data.offsets[other+1]-data.offsets[other]
    if degree == _DEGREES[support]+_DEGREES[other]:
        groups = _saturated_product_groups(support, other, shift, data)
    elif other_count < support_count:
        # Enumerate the smaller factor and look up its complement in the
        # larger one. Distinct shifts have distinct complements. Sort the
        # resulting support indices to retain the original summation order.
        groups = np.empty(other_count, np.int64)
        count = 0
        for candidate in range(data.offsets[other], data.offsets[other+1]):
            if not _difference_within_degree(shift, data.shifts[candidate], _DEGREES[support]):
                continue
            group = _find_difference(support, shift, data.shifts[candidate],
                                     np.uint64(shift_code-data.hashes[candidate]), data)
            if group >= 0:
                groups[count] = group
                count += 1
        groups = np.sort(groups[:count])
    elif (support == 0 and other == 0
            and ((degree in (4, 6) and cubic_groups > 10000)
                 or (degree == 2 and cubic_groups > 100000))):
        groups = _cubic_join_groups(shift, data)
    else:
        groups = np.empty(data.offsets[support+1]-data.offsets[support], np.int64)
        count = 0
        for group in range(data.offsets[support], data.offsets[support+1]):
            # A rank-r primitive has no shift with more than r oscillator quanta.
            # Check this exact degree bound before subtraction allocation and lookup.
            if not _difference_within_degree(shift, data.shifts[group], _DEGREES[other]):
                continue
            if _find_difference(other, shift, data.shifts[group], np.uint64(shift_code-data.hashes[group]), data) >= 0:
                groups[count] = group
                count += 1
        groups = groups[:count].copy()
    # Include conservative container/array overhead in the declared byte budget.
    size = 256+8*(len(shift)+2+len(groups))
    if size <= memo.join_limit:
        if code in memo.joins or memo.join_used[0]+size > memo.join_limit:
            memo.joins.clear()
            memo.join_used[0] = 0
        key = np.empty(len(shift)+2, np.int64)
        key[:-2] = shift
        key[-2], key[-1] = support, other
        memo.joins[code] = (key, groups)
        memo.join_used[0] += size
    return groups


@njit
def _sandwich_groups(shift, data, memo):
    """Ordered cubic/linear/cubic joins for the A1-adjoint D1 A1 term.

    Enumerate the linear shift first and reuse the exact cubic/cubic join.
    Encoded pairs are then sorted by left cubic and linear group to preserve
    the original nested sum, including its intermediate partial sums.
    """
    # These joins depend only on shifts, not oscillator occupations. Keep the
    # complete ordered list under a distinct, fully checked structural key.
    code = _hash(shift, data.weights) ^ np.uint64(6*104729+6*1000003)
    if len(memo.shared_joins) and code in memo.shared_joins:
        stored_shift, groups = memo.shared_joins[code]
        if (stored_shift[-2] == 5 and stored_shift[-1] == 5
                and _same_ints(stored_shift, shift)):
            memo.join_statistics[0] += 1
            return groups
    if code in memo.joins:
        stored_shift, groups = memo.joins[code]
        if (stored_shift[-2] == 5 and stored_shift[-1] == 5
                and _same_ints(stored_shift, shift)):
            memo.join_statistics[0] += 1
            return groups
    memo.join_statistics[1] += 1
    width = data.offsets[3]-data.offsets[2]
    found = []
    for linear in range(data.offsets[2], data.offsets[3]):
        residual = shift-data.shifts[linear]
        if np.abs(residual).sum() > 6:
            continue
        for left in _product_groups(0, 0, residual, data, memo):
            found.append(left*width+linear-data.offsets[2])
    groups = np.sort(np.asarray(found, dtype=np.int64))
    size = 256+8*(len(shift)+2+len(groups))
    if size <= memo.join_limit:
        if code in memo.joins or memo.join_used[0]+size > memo.join_limit:
            memo.joins.clear()
            memo.join_used[0] = 0
        key = np.empty(len(shift)+2, np.int64)
        key[:-2] = shift
        key[-2], key[-1] = 5, 5
        memo.joins[code] = (key, groups)
        memo.join_used[0] += size
    return groups


# Recursive dispatchers are intentionally compiled per process: persisting
# recursive LLVM addresses in a disk cache is unsafe across interpreters.
@njit
def _field_value(kind, n, shift, data, counter, maximum_work, memo):
    # The hash is linear modulo 2**64. Carry its exact codes through internal
    # shifts; full integer cache keys still validate every hit and collision.
    return _field_value_hashed(kind, n, shift, data, counter, maximum_work, memo,
                               _hash(n, data.weights), _hash(shift, data.weights))


@njit
def _field_value_hashed(kind, n, shift, data, counter, maximum_work, memo, n_code, shift_code):
    slot = -1
    if len(memo.kinds):
        code = (n_code*np.uint64(0x9e3779b97f4a7c15)
                ^ shift_code ^ np.uint64(kind*104729))
        slot = np.int64(code & np.uint64(len(memo.kinds)-1))
    if (slot >= 0 and memo.kinds[slot] == kind
            and _same_ints(memo.occupations[slot], n)
            and _same_ints(memo.shifts[slot], shift)):
        memo.statistics[0] += 1
        return memo.values[slot]
    memo.statistics[1] += 1
    counter[0] += 1
    if counter[0] > maximum_work:
        raise MemoryError('native resonant property work budget exceeded')
    if not _admissible(n, shift, _DEGREES[kind]):
        return _remember(slot, kind, n, shift, 0j, memo)
    if kind in (0, 1):
        group = _find_code(kind, shift, shift_code, data)
        value = 0j
        if group >= 0:
            for term in range(data.terms[group], data.terms[group+1]):
                value += _weight(term, n, data)*data.hamiltonian_coefficients[term]
        return _remember(slot, kind, n, shift, value, memo)
    if kind in (5, 6):
        if _internal_code(n, shift, n_code, data) != (kind == 6):
            return _remember(slot, kind, n, shift, 0j, memo)
        value = _field_value_hashed(0, n, shift, data, counter, maximum_work, memo, n_code, shift_code)
        if kind == 6:
            return _remember(slot, kind, n, shift, value, memo)
    elif kind in (7, 11):
        return _remember(slot, kind, n, shift, np.conjugate(_field_value_hashed(5 if kind == 7 else 10, n+shift, -shift, data, counter, maximum_work, memo, np.uint64(n_code+shift_code), np.uint64(0)-shift_code)), memo)
    elif kind == 10:
        if _internal_code(n, shift, n_code, data):
            return _remember(slot, kind, n, shift, 0j, memo)
        value = _field_value_hashed(1, n, shift, data, counter, maximum_work, memo, n_code, shift_code)
        if data.fuse_wave_products:
            # W1 and the internal cubic block have disjoint support on each
            # occupation edge. Traverse the common partitions once, retaining
            # the separate summation order before the numerator floor.
            cw = 0j
            wc = 0j
            for group in _product_groups(0, 0, shift, data, memo):
                part = data.shifts[group]
                if not _valid_step(n, part):
                    continue
                dr = part.astype(np.int64)
                rc = data.hashes[group]
                rv = _field_value_hashed(5, n, dr, data, counter, maximum_work, memo, n_code, rc)
                left = 0
                if rv == 0:
                    rv = _field_value_hashed(6, n, dr, data, counter, maximum_work, memo, n_code, rc)
                    if rv == 0:
                        continue
                    left = 5
                lv = _field_value_hashed(left, n+dr, shift-dr, data, counter, maximum_work, memo,
                                         np.uint64(n_code+rc), np.uint64(shift_code-rc))
                if left == 0:
                    cw += lv*rv
                else:
                    wc += lv*rv
            value = value+cw-wc
        else:
            value = (value+_field_value_hashed(8, n, shift, data, counter, maximum_work, memo, n_code, shift_code)
                     -_field_value_hashed(9, n, shift, data, counter, maximum_work, memo, n_code, shift_code))
    elif kind == 12:
        if not _internal_code(n, shift, n_code, data):
            return _remember(slot, kind, n, shift, 0j, memo)
        return _remember(slot, kind, n, shift, _field_value_hashed(13, n, shift, data, counter, maximum_work, memo, n_code, shift_code), memo)
    else:
        left, right = (0, 5) if kind == 8 else ((5, 6) if kind == 9 else (7, 5))
        value = 0j
        for group in _product_groups(0, 0, shift, data, memo):
            stored_shift = data.shifts[group]
            if not _valid_step(n, stored_shift):
                continue
            # Compact stored rows feed full-width occupation arithmetic and
            # one recursive numerical signature, independent of storage dtype.
            dr = stored_shift.astype(np.int64)
            dl = shift-dr
            middle = n+dr
            rv = _field_value_hashed(right, n, dr, data, counter, maximum_work, memo, n_code, data.hashes[group])
            if rv != 0:
                value += _field_value_hashed(left, middle, dl, data, counter, maximum_work, memo, np.uint64(n_code+data.hashes[group]), np.uint64(shift_code-data.hashes[group]))*rv
        return _remember(slot, kind, n, shift, value, memo)
    if abs(value) <= 1e-12:
        return _remember(slot, kind, n, shift, 0j, memo)
    denominator = -np.dot(data.omega, shift.astype(np.float64))
    if (kind == 10 and np.isfinite(data.support_wave_limit)
            and (abs(denominator) <= data.tolerance
                 or abs(value) > data.support_wave_limit*abs(denominator))):
        for endpoint in range(2):
            target = n.astype(np.int64)
            if endpoint == 1:
                target += shift
            target_code = n_code if endpoint == 0 else np.uint64(n_code+shift_code)
            first = np.searchsorted(data.mask_hashes, target_code)
            present = False
            while first < len(data.mask_hashes) and data.mask_hashes[first] == target_code:
                if _same_ints(data.mask_states[first],target):
                    present = True
                    break
                first += 1
            if not present:
                # Box real scalars separately: complex exception payloads are
                # not reliable numerical returns in supported Numba versions.
                raise ValueError('resonant support required', n.copy(), shift.copy(),
                                 float(value.real), float(value.imag), float(denominator))
    if abs(denominator) <= data.tolerance:
        raise ValueError('unresolved native resonant property denominator')
    return _remember(slot, kind, n, shift, value/denominator, memo)


@njit
def _value(kind, n, shift, data, counter, maximum_work, memo, scratch, depth):
    _value_hashed(kind, n, shift, data, counter, maximum_work, memo, scratch, depth,
                  _hash(n, data.weights), _hash(shift, data.weights))


@njit
def _value_hashed(kind, n, shift, data, counter, maximum_work, memo, scratch, depth, n_code, shift_code):
    counter[0] += 1
    if counter[0] > maximum_work:
        raise MemoryError('native resonant property work budget exceeded')
    result = scratch[depth]
    result[:] = 0.
    if not _admissible(n, shift, _DEGREES[kind]):
        return
    if kind in (2, 3, 4):
        if kind in (3, 4) and not data.include_electrical:
            return
        group = _find_code(kind, shift, shift_code, data)
        if group >= 0:
            for term in range(data.terms[group], data.terms[group+1]):
                weight = _weight(term, n, data)
                if weight:
                    for component in range(len(result)):
                        result[component] += weight*data.coefficients[term-data.property_term_start, component]
        return
    if kind in (16, 24):
        for node in _SUM_NODES[0 if kind == 16 else 1]:
            if node < 0:
                break
            _value_hashed(node, n, shift, data, counter, maximum_work, memo, scratch, depth+1, n_code, shift_code)
            for component in range(len(result)):
                if kind == 24 and node in (22, 23):
                    result[component] -= .5*scratch[depth+1, component]
                else:
                    result[component] += scratch[depth+1, component]
        return
    if kind == 21 and np.abs(shift).sum() >= 3 and data.offsets[1]-data.offsets[0] > data.offsets[3]-data.offsets[2]:
        # The original loop scans the whole cubic support, then searches the
        # linear support for each surviving intermediate. Build those same
        # ordered pairs through complementary cubic joins instead. No operator
        # is commuted and the inner partial sum remains separate.
        width = data.offsets[3]-data.offsets[2]
        if not width:
            return
        pairs = _sandwich_groups(shift, data, memo)
        first = 0
        while first < len(pairs):
            left_group = pairs[first]//width
            last = first+1
            while last < len(pairs) and pairs[last]//width == left_group:
                last += 1
            dl = data.shifts[left_group]
            dr = shift-dl
            if _valid_step(n, dr):
                dl_code = data.hashes[left_group]
                dr_code = np.uint64(shift_code-dl_code)
                scalar = _field_value_hashed(7, n+dr, dl.astype(np.int64), data, counter, maximum_work, memo, np.uint64(n_code+dr_code), dl_code)
                if scalar != 0:
                    partial = scratch[depth+1]
                    partial[:] = 0.
                    for index in range(first, last):
                        linear = data.offsets[2]+pairs[index]%width
                        linear_shift = data.shifts[linear]
                        right_shift = dr-linear_shift
                        if not _valid_step(n, right_shift):
                            continue
                        right_code = np.uint64(dr_code-data.hashes[linear])
                        right = _field_value_hashed(5, n, right_shift, data, counter, maximum_work, memo, n_code, right_code)
                        if right != 0:
                            _value_hashed(2, n+right_shift, linear_shift.astype(np.int64), data, counter,
                                          maximum_work, memo, scratch, depth+2, np.uint64(n_code+right_code), data.hashes[linear])
                            for component in range(len(result)):
                                partial[component] += right*scratch[depth+2, component]
                    for component in range(len(result)):
                        result[component] += scalar*partial[component]
            first = last
        return
    for row in _PRODUCTS:
        if row[0] != kind:
            continue
        left, right, support, right_side = row[1:]
        left_field = left in (0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13)
        other = left if right_side else right
        primitive = -1
        if other in (2, 3, 4):
            primitive = other
        elif other in (0, 5, 6, 7):
            primitive = 0
        groups = data.terms[:0]
        if primitive >= 0:
            groups = _product_groups(support, primitive, shift, data, memo)
            count = len(groups)
        else:
            count = data.offsets[support+1]-data.offsets[support]
        for index in range(count):
            group = groups[index] if primitive >= 0 else data.offsets[support]+index
            part = data.shifts[group]
            if right_side:
                if not _valid_step(n, part):
                    continue
                dr = part.astype(np.int64)
                dr_code = data.hashes[group]
            else:
                if not _valid_difference_step(n, shift, part):
                    continue
                dr = shift-part
                dr_code = np.uint64(shift_code-data.hashes[group])
            dl = shift-dr
            middle = n+dr
            middle_code = np.uint64(n_code+dr_code)
            dl_code = np.uint64(shift_code-dr_code)
            # Scalar mechanical contractions are evaluated once, shared across
            # every property component; no field-vector temporaries are made.
            if left_field:
                if right_side:
                    _value_hashed(right, n, dr, data, counter, maximum_work, memo, scratch, depth+1, n_code, dr_code)
                    property_value = scratch[depth+1]
                    if not np.any(property_value):
                        continue
                    scalar = _field_value_hashed(left, middle, dl, data, counter, maximum_work, memo, middle_code, dl_code)
                else:
                    scalar = _field_value_hashed(left, middle, dl, data, counter, maximum_work, memo, middle_code, dl_code)
                    if scalar == 0:
                        continue
                    _value_hashed(right, n, dr, data, counter, maximum_work, memo, scratch, depth+1, n_code, dr_code)
                    property_value = scratch[depth+1]
            else:
                if right_side:
                    scalar = _field_value_hashed(right, n, dr, data, counter, maximum_work, memo, n_code, dr_code)
                    if scalar == 0:
                        continue
                    _value_hashed(left, middle, dl, data, counter, maximum_work, memo, scratch, depth+1, middle_code, dl_code)
                    property_value = scratch[depth+1]
                else:
                    _value_hashed(left, middle, dl, data, counter, maximum_work, memo, scratch, depth+1, middle_code, dl_code)
                    property_value = scratch[depth+1]
                    if not np.any(property_value):
                        continue
                    scalar = _field_value_hashed(right, n, dr, data, counter, maximum_work, memo, n_code, dr_code)
            for component in range(len(result)):
                result[component] += scalar*property_value[component]
        return
    raise ValueError('unknown native property node')


@njit(nogil=True)
def _orders(initials, finals, data, maximum_work, memo):
    values = np.zeros((len(initials), 3, data.coefficients.shape[1]), np.complex128)
    work = np.zeros(len(initials), np.int64)
    # Acyclic property nodes need at most one row per node. Each recursive
    # child owns the next row; siblings and successive pairs reuse storage.
    scratch = np.empty((len(_DEGREES), data.coefficients.shape[1]), np.complex128)
    for i in range(len(initials)):
        counter = np.zeros(1, np.int64)
        shift = finals[i]-initials[i]
        n_code, shift_code = _hash(initials[i], data.weights), _hash(shift, data.weights)
        for rank, node in enumerate((2, 16, 24)):
            if (np.sum(shift)-rank-1) % 2 == 0:
                _value_hashed(node, initials[i], shift, data, counter, maximum_work, memo, scratch, 0, n_code, shift_code)
                values[i, rank] = scratch[0]
        work[i] = counter[0]
    return values, work


@njit(nogil=True)
def _lower_orders(initials, finals, data, maximum_work, memo):
    """Evaluate the complete cheap control without constructing order two."""
    values=np.zeros((len(initials),2,data.coefficients.shape[1]),np.complex128)
    work=np.zeros(len(initials),np.int64)
    scratch=np.empty((len(_DEGREES),data.coefficients.shape[1]),np.complex128)
    for i in range(len(initials)):
        counter=np.zeros(1,np.int64);shift=finals[i]-initials[i]
        for rank,node in enumerate((2,16)):
            if (np.sum(shift)-rank-1)%2==0:
                _value(node,initials[i],shift,data,counter,maximum_work,memo,scratch,0)
                values[i,rank]=scratch[0]
        work[i]=counter[0]
    return values,work


@njit(cache=True)
def _pack_powers(powers, modes, creation, annih):
    """Write sparse ladder indices into preallocated primitive-term arrays."""
    width = 0
    for term in range(len(powers)):
        active = 0
        for mode in range(powers.shape[2]):
            u, v = powers[term, 0, mode], powers[term, 1, mode]
            if u or v:
                modes[term, active] = mode
                creation[term, active] = u
                annih[term, active] = v
                active += 1
        width = max(width, active)
    return width


def _pack(reduced, *, compact_primitives=True):
    field = reduced.field
    rng = np.random.default_rng(9371)
    count = len(field.frequencies)
    weights = rng.integers(1, np.iinfo(np.uint64).max, size=count, dtype=np.uint64)
    def code(row):
        if isinstance(row, bytes):
            row = np.frombuffer(row, dtype=np.int8)
        return int(np.asarray(row, np.int64).astype(np.uint64)@weights)
    tables = [field.base['c'], field.base['h'], *(reduced.base[f'p{k}'] for k in range(3))]
    group_count = sum(map(len, tables))
    term_count = sum(len(polynomial) for table in tables for polynomial in table.values())
    # Primitive Hamiltonian/property ranks are at most four. Allocate once,
    # rather than retaining Python lists and one coefficient ndarray per term
    # while constructing a second complete numerical copy.
    width = min(4, count)
    # Primitive ranks are at most four: every shift component lies in [-4,4].
    # Exact signed-byte storage reduces the largest prepared table eightfold.
    shifts = np.empty((group_count, count), np.int8)
    hashes = np.empty(group_count, np.uint64)
    offsets, terms = [0], np.empty(group_count+1, np.int64)
    terms[0] = 0
    mode_dtype=np.int16 if compact_primitives and count<=np.iinfo(np.int16).max else np.int64
    power_dtype=np.uint8 if compact_primitives else np.int64
    modes = np.full((term_count, width), -1, mode_dtype)
    annih = np.zeros((term_count, width), power_dtype)
    creation = np.zeros((term_count, width), power_dtype)
    hamiltonian_terms=sum(len(poly) for table in tables[:2] for poly in table.values())
    hamiltonian_coefficients=np.empty(hamiltonian_terms,complex)
    coefficients = np.empty((term_count-hamiltonian_terms, reduced.components), complex)
    group, start, used_width = 0, 0, 0
    for table_index, table in enumerate(tables):
        keys = list(table)
        table_hashes = np.empty(len(keys), np.uint64)
        chunk_size = 8192
        for first in range(0, len(keys), chunk_size):
            selected = keys[first:first+chunk_size]
            raw = (np.frombuffer(b''.join(selected), dtype=np.int8).reshape(-1, count)
                   if isinstance(selected[0], bytes) else np.asarray(selected, np.int64))
            if np.any(raw < -4) or np.any(raw > 4):
                raise ValueError('Primitive shifts exceed the supported rank-four range')
            table_hashes[first:first+len(selected)] = raw.astype(np.uint64) @ weights
        # Stable sorting keeps the predecessor's group order even when hashes
        # collide. Each hash is computed only once, in bounded numerical chunks.
        order = np.argsort(table_hashes, kind='stable')
        for first in range(0, len(order), chunk_size):
            take = order[first:first+chunk_size]
            selected = [keys[i] for i in take]
            polynomials = [table[key] for key in selected]
            lengths = np.fromiter((len(poly) for poly in polynomials), np.int64,
                                  count=len(polynomials))
            cumulative = np.cumsum(lengths)
            stop = start+int(cumulative[-1])
            last_group = group+len(selected)
            shifts[group:last_group] = (np.frombuffer(b''.join(selected), dtype=np.int8).reshape(-1, count)
                                       if isinstance(selected[0], bytes) else selected)
            hashes[group:last_group] = table_hashes[take]
            powers = np.frombuffer(b''.join(power for poly in polynomials for key in poly for power in key),
                                   dtype=np.uint8).reshape(-1, 2, count)
            used_width = max(used_width, _pack_powers(powers, modes[start:stop],
                                                      creation[start:stop], annih[start:stop]))
            values = np.asarray([value for poly in polynomials for value in poly.values()], complex)
            if table_index < 2:hamiltonian_coefficients[start:stop]=values
            else:coefficients[start-hamiltonian_terms:stop-hamiltonian_terms]=values
            terms[group+1:last_group+1] = start+cumulative
            start, group = stop, last_group
        offsets.append(group)
    if used_width != width:
        modes = modes[:, :used_width].copy()
        annih = annih[:, :used_width].copy()
        creation = creation[:, :used_width].copy()
    mask = {n: tuple(p for p in partners if p != n) for n, partners in field.exclusions.items()}
    # Keep singleton occupations as empty rows: they belong to the finite
    # support even when no direct resonance edge leaves them.
    mask_states = sorted(mask, key=code)
    mask_offsets, targets = [0], []
    for n in mask_states:
        targets.extend(sorted(mask[n])); mask_offsets.append(len(targets))
    data = _Data(np.asarray(field.frequencies, float), shifts, hashes, weights,
        np.asarray(offsets, np.int64), terms, modes, annih, creation, coefficients, hamiltonian_coefficients, hamiltonian_terms,
        np.asarray(mask_states, np.int64).reshape(-1, count), np.asarray([code(s) for s in mask_states], np.uint64),
        np.asarray(mask_offsets, np.int64), np.asarray(targets, np.int64).reshape(-1, count), field.tolerance, True,
        np.empty(0, np.bool_), getattr(field,'fermi_numerical_zero_cm',.01))
    if getattr(field,'fermi_shifts',()):
        flags = np.zeros(len(shifts), np.bool_)
        for shift in field.fermi_shifts:
            group = _find(0, np.asarray(shift, np.int64), data)
            if group >= 0:
                flags[group] = True
        data = data._replace(fermi_groups=flags)
    return data


def _preparation_digest(arrays):
    """Hash complete numerical inputs with bounded byte views."""
    digest = hashlib.sha256()
    for value in arrays:
        array = np.asarray(value)
        digest.update(repr((array.dtype.str, array.shape)).encode())
        if not array.size:
            continue
        raw = memoryview(np.ascontiguousarray(array)).cast('B')
        for first in range(0, len(raw), 16*1024**2):
            digest.update(raw[first:first+16*1024**2])
    return digest.hexdigest()


_PRIMITIVE_FIELDS = ('omega', 'shifts', 'hashes', 'weights', 'offsets', 'terms',
    'modes', 'annih', 'creation', 'coefficients', 'hamiltonian_coefficients',
    'property_term_start', 'tolerance')


def _rebind_partition(data, exclusions, partition, support_wave_limit):
    """Replace only direct masks and Fermi selection on fixed primitive tables."""
    count = len(data.omega)
    mask = {tuple(n): frozenset(map(tuple, partners)) for n, partners in exclusions.items()}
    if any(n not in mask.get(p, ()) for n, partners in mask.items() for p in partners if p != n):
        raise ValueError('reciprocal direct resonance exclusions required')
    def code(row):
        return int(np.asarray(row, np.int64).astype(np.uint64) @ data.weights)
    states = sorted(mask, key=code); offsets = [0]; targets = []
    for n in states:
        targets.extend(sorted(p for p in mask[n] if p != n)); offsets.append(len(targets))
    zero = partition.get('fermi_numerical_zero_cm', .01)
    if not np.isfinite(zero) or zero < 0:
        raise ValueError('finite nonnegative Fermi amplitude tolerance required')
    patterns = set()
    for raw in partition.get('fermi_shifts', ()):
        shift = np.asarray(raw)
        if (shift.shape != (count,) or not np.all(np.isfinite(shift))
                or not np.all(shift == np.floor(shift))
                or {int(shift[shift>0].sum()), int(-shift[shift<0].sum())} != {1, 2}):
            raise ValueError('integer Fermi 1:2 shifts matching the modes required')
        key = tuple(map(int, shift)); patterns.add(key); patterns.add(tuple(-v for v in key))
    flags = np.zeros(len(data.shifts) if patterns else 0, np.bool_)
    for shift in patterns:
        group = _find(0, np.asarray(shift, np.int64), data)
        if group >= 0:
            flags[group] = True
    return data._replace(mask_states=np.asarray(states, np.int64).reshape(-1, count),
        mask_hashes=np.asarray([code(s) for s in states], np.uint64),
        mask_offsets=np.asarray(offsets, np.int64),
        mask_targets=np.asarray(targets, np.int64).reshape(-1, count),
        fermi_groups=flags, fermi_zero=float(zero), include_electrical=True,
        support_wave_limit=float(support_wave_limit))


def _packed_parities(shifts, chunk_size=16384):
    """Exact arbitrary-width integer masks from bounded numerical batches."""
    for first in range(0, len(shifts), chunk_size):
        packed = np.packbits(shifts[first:first+chunk_size] & 1, axis=1, bitorder='little')
        for row in np.unique(packed, axis=0):
            yield int.from_bytes(row.tobytes(), 'little')


def _hamiltonian_parity_basis(shifts):
    """Same echelon basis, stopping once its finite bit space is spanned."""
    basis = {}
    for mask in _packed_parities(shifts):
        value = int(mask)
        while value:
            pivot = value.bit_length()-1
            if pivot not in basis:
                basis[pivot] = value
                break
            value ^= basis[pivot]
        if len(basis) == shifts.shape[1]:
            break
    return tuple(basis[pivot] for pivot in sorted(basis, reverse=True))


class NativeResonantProperty:
    """Compiled masked tensor-convolution action, with arbitrary property axes.

    The primitive tensor data and masks are retained once. No transition matrix
    or virtual oscillator basis is stored. Work is bounded per endpoint and
    packet actions consider only exact nonzero input components. Completed
    field contractions use at most ``field_cache_bytes`` of numerical buffers
    per executing thread; complete complex orders share a bounded
    ``moment_cache_bytes`` cache across packet bases. Either cache can be
    disabled with zero. Primitive-support joins use at most ``structural_cache_bytes``
    per worker and retain exact integer shifts. An optional immutable snapshot
    shares warmed structural joins within one additional bounded allocation.
    Work counters count newly evaluated contraction nodes.
    """
    def __init__(self, field, first, second, third, *, momentum=False, maximum_work=100000000,
                 field_cache_bytes=8*1024**2, moment_cache_bytes=32*1024**2,
                 structural_cache_bytes=8*1024**2, compact_field_cache=True,
                 support_wave_limit=np.inf,compact_primitives=True):
        if not isinstance(field, PairReducedField):
            raise TypeError('a reduced field with direct resonance exclusions is required')
        if isinstance(maximum_work, bool) or not isinstance(maximum_work, int) or maximum_work < 1:
            raise ValueError('positive integer work budget required')
        if (isinstance(field_cache_bytes, bool) or not isinstance(field_cache_bytes, int)
                or field_cache_bytes < 0):
            raise ValueError('nonnegative integer field cache budget required')
        if (isinstance(moment_cache_bytes, bool) or not isinstance(moment_cache_bytes, int)
                or moment_cache_bytes < 0):
            raise ValueError('nonnegative integer moment cache budget required')
        if (isinstance(structural_cache_bytes, bool) or not isinstance(structural_cache_bytes, int)
                or structural_cache_bytes < 0):
            raise ValueError('nonnegative integer structural cache budget required')
        self.structural_cache_bytes = structural_cache_bytes
        if not isinstance(compact_field_cache, bool):
            raise ValueError('boolean compact field-cache control required')
        self.compact_field_cache = compact_field_cache
        if not isinstance(compact_primitives,bool):raise ValueError('Boolean primitive storage control required')
        self.moment_cache_bytes = moment_cache_bytes
        self._moment_cache = OrderedDict()
        self._moment_cache_lock = Lock()
        self._moment_cache_size = 0
        self.field_cache_bytes = field_cache_bytes
        count = len(field.frequencies)
        arrays = tuple(np.asarray(v) for v in (first, second, third))
        components = arrays[0].shape[0] if arrays[0].ndim == 2 else 0
        if (not count or np.any(np.asarray(field.frequencies) <= 0)
                or not np.all(np.isfinite(field.frequencies)) or not components
                or any(a.shape != (components,)+(count,)*rank or not np.all(np.isfinite(a))
                       for rank, a in enumerate(arrays, 1))):
            raise ValueError('positive frequencies and complete finite property derivatives required')
        if any(n not in field.exclusions.get(p, ()) for n, partners in field.exclusions.items()
               for p in partners if p != n):
            raise ValueError('reciprocal direct resonance exclusions required')
        reduced = PairReducedProperty(field, first, second, third, momentum=momentum,
                                      prepare_codes=False, prepare_symmetry=False)
        if np.isnan(support_wave_limit) or support_wave_limit <= 0:
            raise ValueError('Positive support wave-coefficient limit required')
        self.data = _pack(reduced,compact_primitives=compact_primitives)._replace(support_wave_limit=float(support_wave_limit))
        self.components = reduced.components
        h_stop = self.data.offsets[2]
        self.h_symmetry_basis = _hamiltonian_parity_basis(self.data.shifts[:h_stop])
        if len(self.h_symmetry_basis) == count:
            # Every property parity reduces to zero in the full binary space.
            self.allowed_property_cosets = frozenset((0,)) if h_stop < len(self.data.shifts) else frozenset()
        else:
            self.allowed_property_cosets = frozenset(
                _gf2_reduce(mask, self.h_symmetry_basis)
                for mask in _packed_parities(self.data.shifts[h_stop:]))
        self.maximum_work = maximum_work
        self._local = local()
        self.last_work = np.array([], np.int64)
        self._cold_correction = None

    def _field_cache(self):
        # Each worker owns a bounded direct-mapped cache. Full integer keys
        # validate every hit; hash collisions only replace entries.
        shared = getattr(self, '_shared_structural_joins', None)
        if shared is None or getattr(self, '_shared_structural_data', None) is not self.data:
            with self._moment_cache_lock:
                shared = getattr(self, '_shared_structural_joins', None)
                if shared is None or getattr(self, '_shared_structural_data', None) is not self.data:
                    shared = Dict.empty(key_type=types.uint64,
                                        value_type=types.Tuple((types.int64[::1], types.int64[::1])))
                    self._shared_structural_joins = shared
                    self._shared_structural_data = self.data
        stored = getattr(self._local, 'field_cache', None)
        if stored is None or stored[0] is not self.data:
            modes = len(self.data.omega)
            key_dtype = np.int8 if getattr(self, 'compact_field_cache', True) else np.int64
            per_entry = 2*modes*np.dtype(key_dtype).itemsize+np.dtype(np.int64).itemsize+np.dtype(complex).itemsize
            entries = self.field_cache_bytes//per_entry
            entries = 0 if not entries else 1 << (entries.bit_length()-1)
            cache = _FieldCache(np.full(entries, -1, np.int64),
                np.empty((entries, modes), key_dtype), np.empty((entries, modes), key_dtype),
                np.empty(entries, complex), np.zeros(2, np.int64),
                Dict.empty(key_type=types.uint64,
                           value_type=types.Tuple((types.int64[::1], types.int64[::1]))),
                np.zeros(1, np.int64), self.structural_cache_bytes, np.zeros(2, np.int64), shared)
            self._local.field_cache = self.data, cache, shared
        elif stored[2] is not shared:
            self._local.field_cache = self.data, stored[1]._replace(shared_joins=shared), shared
        return self._local.field_cache[1]

    def share_structural_cache(self):
        """Publish a bounded read-only snapshot of this thread's support joins.

        Only primitive indices and complete checked integer shifts are shared.
        Occupation-dependent contractions remain private to each worker. New
        snapshots replace the dictionary; dictionaries already being read by
        workers are never mutated. Call after warming representative hot pairs.
        """
        cache = self._field_cache()
        shared = Dict.empty(key_type=types.uint64,
                            value_type=types.Tuple((types.int64[::1], types.int64[::1])))
        used = 0
        for raw_code in cache.joins:
            code = np.uint64(raw_code)
            shift, groups = cache.joins[code]
            size = 256+shift.nbytes+groups.nbytes
            if used+size > self.structural_cache_bytes:
                continue
            shared[code] = (shift.copy(), groups.copy())
            used += size
        self._shared_structural_joins = shared
        self._shared_structural_data = self.data
        return dict(entries=len(shared), accounted_bytes=used,
                    maximum_bytes=self.structural_cache_bytes)

    @property
    def last_work(self):
        return getattr(self._local, 'work', np.array([], np.int64))

    @last_work.setter
    def last_work(self, value):
        self._local.work = value

    @classmethod
    def from_gvpt2(cls, result, field, derivatives, *, modalized=None, prepared=None, **controls):
        """Use the existing direct exclusions and pole-first cold fundamentals.

        The mode reference, normalized wave operator and rectilinear finite
        remainder are shared with the established selected-moment provider.
        Optional result.virtual_fermi_shifts and virtual_fermi_zero_cm carry
        the Hamiltonian's declared Fermi partition into every virtual state.
        It is never inferred from transitive membership of a finite polyad.
        ``prepared`` shares primitive tables from a prior factory result after
        exact input and table hashes agree. Other controls must agree, except
        the support guard. Masks, workspaces and cold corrections remain local.
        """
        from .gvpt2_spectroscopy import (
            _modalize_sonic_field, _direct_polyad_exclusions,
            _rectilinear_dvpt2_fundamental_mechanical,
            _hamiltonian_mode_components, _separable_fundamental,
        )
        omega, _, f3, f4, g1, g2 = _modalize_sonic_field(field) if modalized is None else modalized
        if not np.allclose(result.frequencies_cm, omega, rtol=1e-9, atol=1e-6):
            raise ValueError('GVPT2 and property force-field frequencies disagree')
        tensors = (f3, f4, g1, g2)
        if not all(np.all(np.isfinite(t)) for t in tensors):
            raise ValueError('finite force and metric tensors required')
        if not all(np.allclose(t, t.swapaxes(a, b), atol=1e-10, rtol=1e-12)
                   for t, a, b in ((f3, 0, 1), (f3, 1, 2), (f4, 0, 1), (f4, 1, 2),
                                   (f4, 2, 3), (g1, 0, 1), (g2, 0, 1), (g2, 2, 3))):
            raise ValueError('symmetric force and metric tensors required')
        arrays = (derivatives.first, derivatives.second, derivatives.third)
        count = len(arrays[0])
        if any(np.asarray(t).shape != (count,)+(len(omega),)*rank or not np.all(np.isfinite(t))
               for rank, t in enumerate(arrays, 1)):
            raise ValueError('complete finite property derivatives through rank three required')
        exclusions = _direct_polyad_exclusions(result)
        from .gvpt2_operator import property_fermi_partition
        partition = property_fermi_partition(result, field, modalized=modalized)
        key = (_preparation_digest((omega, *tensors, *arrays)),
            repr(sorted((k, v) for k, v in controls.items() if k != 'support_wave_limit')))
        if prepared is None:
            obj = cls(PairReducedField(omega, *tensors, exclusions, prepare_codes=False,
                                      **partition), *arrays, **controls)
        else:
            if not isinstance(prepared, cls) or getattr(prepared, '_preparation_key', None) != key:
                raise ValueError('Prepared property inputs or controls differ')
            source = prepared._preparation_data
            if _preparation_digest(getattr(source, k) for k in _PRIMITIVE_FIELDS) != prepared._preparation_digest:
                raise ValueError('Prepared primitive tables changed')
            limit = controls.get('support_wave_limit', np.inf)
            if np.isnan(limit) or limit <= 0:
                raise ValueError('Positive support wave-coefficient limit required')
            obj = copy(prepared)
            obj.data = _rebind_partition(source, exclusions, partition, limit)
            obj.components = count
            for name, value in prepared._preparation_controls:
                setattr(obj, name, value)
            obj.h_symmetry_basis, obj.allowed_property_cosets = prepared._preparation_symmetry
            obj._moment_cache = OrderedDict(); obj._moment_cache_lock = Lock(); obj._moment_cache_size = 0
            obj._local = local(); obj.last_work = np.array([], np.int64); obj._cold_correction = None
            obj.__dict__.pop('_shared_structural_joins', None)
            obj.__dict__.pop('_shared_structural_data', None)
        if not controls.get('momentum', False) and np.max(abs(g1)) <= 1e-14:
            potential = None
            corrections = {}
            mode_components = None
            # A multi-property calculation can already contain the pure
            # mechanical channel for the same first derivative. Reuse that
            # exact order instead of contracting it a second time.
            electrical_free = [j for j in range(count)
                               if not np.any(arrays[1][j]) and not np.any(arrays[2][j])]
            mechanical_rows = []
            for row in arrays[0]:
                mechanical_rows.append(next((j for j in electrical_free
                                             if np.array_equal(row, arrays[0][j])),
                                            -2 if not np.any(row) else -1))
            def cold(initial, final, values):
                nonlocal potential, mode_components
                for i, (n, f) in enumerate(zip(initial, final)):
                    ordinary_cold=not np.sum(n) and np.sum(f)==1
                    if ordinary_cold:
                        mode=int(np.argmax(f));reverse=False
                    else:
                        if mode_components is None:
                            mode_components=_hamiltonian_mode_components(*tensors)
                        transition=_separable_fundamental(n,f,mode_components)
                        if transition is None:continue
                        mode,reverse=transition
                    ground=np.zeros(len(omega),np.int64);fundamental=ground.copy();fundamental[mode]=1
                    if len(exclusions.get(tuple(fundamental),()))<=1:continue
                    if mode not in corrections:
                        if not np.any(g2):
                            if ordinary_cold and -1 not in mechanical_rows:
                                generic = np.array([0j if j == -2 else values[i, 2, j]
                                                    for j in mechanical_rows])
                            else:
                                generic_values, calls = _orders(ground[None, :], fundamental[None, :],
                                    obj.data._replace(include_electrical=False), obj.maximum_work, obj._field_cache())
                                generic = generic_values[0, 2]
                                obj.last_work[i] += int(calls[0])
                        else:
                            if potential is None:
                                potential = cls(PairReducedField(omega, f3, f4, g1, np.zeros_like(g2), exclusions,
                                                                prepare_codes=False, **partition),
                                                arrays[0], np.zeros_like(arrays[1]), np.zeros_like(arrays[2]),
                                                maximum_work=obj.maximum_work)
                            generic = potential.moments(ground[None, :], fundamental[None, :])[0, 2]
                            obj.last_work[i] += int(potential.last_work.sum())
                        if obj.last_work[i] > obj.maximum_work:
                            raise MemoryError('native resonant property work budget exceeded including cold correction')
                        collected = _rectilinear_dvpt2_fundamental_mechanical(omega, f3, f4, arrays[0], mode, exclusions)
                        corrections[mode] = collected-generic
                    values[i, 2] += corrections[mode].conjugate() if reverse else corrections[mode]
            obj._cold_correction = cold
        obj._preparation_key = key
        obj._preparation_data = obj.data
        obj._preparation_symmetry = (tuple(obj.h_symmetry_basis), obj.allowed_property_cosets)
        obj._preparation_controls = tuple((name, getattr(obj, name)) for name in (
            'maximum_work', 'field_cache_bytes', 'moment_cache_bytes',
            'structural_cache_bytes', 'compact_field_cache'))
        obj._preparation_digest = (prepared._preparation_digest if prepared is not None else
            _preparation_digest(getattr(obj.data, k) for k in _PRIMITIVE_FIELDS))
        return obj

    def moments(self, initial, final):
        """Reuse completed complex orders across distinct packet bases.

        Keys contain both complete occupations. Entries are never inferred from
        rates, and the bounded cache belongs to this immutable molecular model.
        """
        if not self.moment_cache_bytes:
            return self._uncached_moments(initial, final)
        initial, final = np.asarray(initial), np.asarray(final)
        if (initial.ndim != 2 or initial.shape != final.shape or initial.shape[1] != len(self.data.omega)
                or initial.dtype.kind not in 'iu' or final.dtype.kind not in 'iu'
                or np.any(initial < 0) or np.any(final < 0)):
            raise ValueError('paired nonnegative integer occupations required')
        initial, final = initial.astype(np.int64), final.astype(np.int64)
        keys = [n.tobytes()+f.tobytes() for n, f in zip(initial, final)]
        values = np.zeros((len(initial), 3, self.components), complex)
        work = np.zeros(len(initial), np.int64)
        missing = []
        with self._moment_cache_lock:
            for i, key in enumerate(keys):
                if key in self._moment_cache:
                    values[i] = self._moment_cache[key]
                    self._moment_cache.move_to_end(key)
                else:
                    missing.append(i)
        if missing:
            fresh = self._uncached_moments(initial[missing], final[missing])
            values[missing] = fresh
            work[missing] = self.last_work
            with self._moment_cache_lock:
                for i, value in zip(missing, fresh):
                    key = keys[i]
                    if key in self._moment_cache:
                        continue
                    # Include ndarray and bytes object storage and a conservative
                    # allowance for the ordered dictionary entry.
                    value = value.copy()
                    size = sys.getsizeof(key)+sys.getsizeof(value)+256
                    if size > self.moment_cache_bytes:
                        continue
                    self._moment_cache[key] = value
                    self._moment_cache_size += size
                    while self._moment_cache_size > self.moment_cache_bytes:
                        old_key, old_value = self._moment_cache.popitem(last=False)
                        self._moment_cache_size -= sys.getsizeof(old_key)+sys.getsizeof(old_value)+256
        self.last_work = work
        return values

    def contract_moments(self, initial, final, initial_coefficients, final_coefficients,
                         *, batch_size=64, workers=1):
        """Coherently contract two sparse mixed-state supports in bounded tiles.

        Coefficients multiply ket-to-bra moments as ``ci * conj(cf)``. Every
        exactly nonzero coefficient is retained, including arbitrarily small
        admixtures. Tiles share the ordinary bounded moment cache and scalar
        field intermediates; no Cartesian table of endpoint pairs is retained.
        Returned axes are perturbative order and property component.
        """
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (batch_size, workers)):
            raise ValueError('positive integer batch size and worker count required')
        initial, final = np.asarray(initial), np.asarray(final)
        ci, cf = np.asarray(initial_coefficients), np.asarray(final_coefficients)
        modes = len(self.data.omega)
        if (initial.ndim != 2 or final.ndim != 2 or initial.shape[1] != modes
                or final.shape[1] != modes or initial.dtype.kind not in 'iu'
                or final.dtype.kind not in 'iu' or np.any(initial < 0) or np.any(final < 0)
                or ci.shape != (len(initial),) or cf.shape != (len(final),)
                or ci.dtype.kind not in 'biufc' or cf.dtype.kind not in 'biufc'
                or not np.all(np.isfinite(ci)) or not np.all(np.isfinite(cf))):
            raise ValueError('integer supports and matching finite mixing coefficients required')
        initial, ci = initial[ci != 0], ci[ci != 0]
        final, cf = final[cf != 0], cf[cf != 0]
        total = np.zeros((3, self.components), complex)
        work = 0
        def tile(n, coefficient, first):
            f = final[first:first+batch_size]
            values = self.moments(np.repeat(n[None, :], len(f), axis=0), f)
            weights = coefficient*cf[first:first+batch_size].conjugate()
            return np.sum(values*weights[:, None, None], axis=0), int(self.last_work.sum())
        executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            for n, coefficient in zip(initial, ci):
                for first in range(0, len(final), batch_size*workers):
                    starts = range(first, min(len(final), first+batch_size*workers), batch_size)
                    results = ([executor.submit(tile, n, coefficient, k) for k in starts]
                               if executor is not None else [tile(n, coefficient, k) for k in starts])
                    for result in results:
                        value, calls = result.result() if executor is not None else result
                        total += value
                        work += calls
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
        self.last_work = np.array([work], np.int64)
        return total

    def lower_order_moments(self, initial, final):
        """Return only coherent orders zero and one, never a complete moment.

        The two-order shape cannot be mistaken for a complete journal entry.
        Partial controls never populate the completed-moment cache. The cold
        pole-first remainder belongs to order two and is deliberately excluded.
        """
        initial,final=np.asarray(initial),np.asarray(final)
        if (initial.ndim!=2 or initial.shape!=final.shape or initial.shape[1]!=len(self.data.omega)
                or initial.dtype.kind not in 'iu' or final.dtype.kind not in 'iu'
                or np.any(initial<0) or np.any(final<0)):
            raise ValueError('Paired nonnegative integer occupations required')
        parity=np.packbits((initial^final)&1,axis=1,bitorder='little')
        selected=np.asarray([_gf2_reduce(int.from_bytes(row.tobytes(),'little'),self.h_symmetry_basis)
            in self.allowed_property_cosets for row in parity],bool)
        values=np.zeros((len(initial),2,self.components),complex)
        self.last_work=np.zeros(len(initial),np.int64)
        if np.any(selected):
            values[selected],self.last_work[selected]=_lower_orders(np.asarray(initial[selected],np.int64),
                np.asarray(final[selected],np.int64),self.data,self.maximum_work,self._field_cache())
        return values

    def _uncached_moments(self, initial, final):
        initial, final = np.asarray(initial), np.asarray(final)
        if (initial.ndim != 2 or initial.shape != final.shape or initial.shape[1] != len(self.data.omega)
                or initial.dtype.kind not in 'iu' or final.dtype.kind not in 'iu'
                or np.any(initial < 0) or np.any(final < 0)):
            raise ValueError('paired nonnegative integer occupations required')
        parity = np.packbits((initial ^ final) & 1, axis=1, bitorder='little')
        selected = np.asarray([_gf2_reduce(int.from_bytes(row.tobytes(), 'little'), self.h_symmetry_basis)
                               in self.allowed_property_cosets for row in parity], bool)
        values = np.zeros((len(initial), 3, self.components), complex)
        self.last_work = np.zeros(len(initial), np.int64)
        if np.any(selected):
            values[selected], self.last_work[selected] = _orders(np.asarray(initial[selected], np.int64),
                np.asarray(final[selected], np.int64), self.data, self.maximum_work, self._field_cache())
        if self._cold_correction is not None:
            self._cold_correction(initial, final, values)
        return values

    def operators(self, basis, *, coordinate_id, cached_columns=32, maximum_column_work=1000000000,
                  maximum_workspace_bytes=256*1024**2, maximum_input_sources=128,
                  workers=1, cache_directory=None, progress=None,
                  known_moments=None, reference_id=None):
        basis = np.asarray(basis)
        if (basis.ndim != 2 or not len(basis) or basis.shape[1] != len(self.data.omega) or basis.dtype.kind not in 'iu'
                or np.any(basis < 0) or len(np.unique(basis, axis=0)) != len(basis)
                or not isinstance(coordinate_id, str) or not coordinate_id.strip()):
            raise ValueError('unique nonnegative basis and coordinate identity required')
        basis = basis.copy()
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in
               (cached_columns, maximum_column_work, maximum_workspace_bytes, maximum_input_sources, workers)):
            raise ValueError('positive integer column cache and work budgets required')
        if progress is not None and not callable(progress):
            raise ValueError('callable column progress observer required')
        if known_moments is not None and (not isinstance(reference_id, str) or not reference_id.strip()):
            raise ValueError('a provenance identity is required for supplied bare reference moments')
        column_bytes = len(basis)*self.components*np.dtype(complex).itemsize
        if column_bytes*2 > maximum_workspace_bytes:
            raise MemoryError('native property source packet exceeds workspace budget')
        cached_columns = min(cached_columns, max(1, maximum_workspace_bytes//(2*column_bytes)))
        directory = None
        identity = hashlib.sha256()
        for value in (*self.data, basis, coordinate_id, self._cold_correction is not None, reference_id or ''):
            array = np.ascontiguousarray(value)
            identity.update(str((array.shape, array.dtype)).encode())
            identity.update(array.tobytes())
        for name in ('native_resonant_property.py', 'gvpt2_spectroscopy.py',
                     'reduced_transition_polynomials.py', 'reduced_resonant_transitions.py'):
            identity.update(Path(__file__).with_name(name).read_bytes())
        digest = identity.hexdigest()
        if cache_directory is not None:
            directory = Path(cache_directory)/digest
            directory.mkdir(parents=True, exist_ok=True)
        def save(path, values, completed, work):
            temporary = path.with_name(f'.{path.name}.{os.getpid()}.pending.npz')
            np.savez(temporary, identity=digest, values=values, completed=completed, work=work)
            temporary.replace(path)
        def restore(path):
            with np.load(path, allow_pickle=False) as stored:
                values = stored['values'].copy()
                completed, work = int(stored['completed']), int(stored['work'])
                if (str(stored['identity']) != digest or values.shape != (len(basis), self.components)
                        or not np.all(np.isfinite(values)) or not 0 <= completed <= len(basis) or work < 0):
                    raise ValueError('inconsistent native property column checkpoint')
            return values, completed, work
        cache, pending, lock = OrderedDict(), {}, Lock()
        def column(source, adjoint):
            key = source
            with lock:
                if key in cache:
                    cache.move_to_end(key)
                    return cache[key]
                owner = key not in pending
                if owner:
                    pending[key] = Future()
                future = pending[key]
            if not owner:
                return future.result()
            try:
                values = np.zeros((len(basis), self.components), complex)
                work, completed = 0, 0
                final_path = None if directory is None else directory/f'column_{source:09d}.npz'
                partial_path = None if directory is None else directory/f'partial_{source:09d}.npz'
                if final_path is not None and final_path.exists():
                    values, completed, work = restore(final_path)
                    if completed != len(basis):
                        raise ValueError('incomplete final native property column')
                elif partial_path is not None and partial_path.exists():
                    values, completed, work = restore(partial_path)
                if work > maximum_column_work:
                    raise MemoryError('native dipole source-column work budget exceeded')
                if progress is not None:
                    progress(dict(source=int(source), completed=completed, total=len(basis), work=work,
                                  restored=completed > 0))
                for first in range(completed, len(basis), 16):
                    final = basis[first:first+16]
                    initial = np.repeat(basis[source:source+1], len(final), axis=0)
                    # The less excited endpoint convention is shared with the
                    # acquired Hermitian bare-moment archive, including the
                    # pole-first cold fundamental convention.
                    reverse = np.array([(sum(f), first+j) < (sum(n), source)
                                        for j, (n, f) in enumerate(zip(initial, final))])
                    n, f = initial.copy(), final.copy()
                    n[reverse], f[reverse] = final[reverse], initial[reverse]
                    block = np.zeros((len(final), self.components), complex)
                    missing = []
                    for j in range(len(final)):
                        target = first+j
                        saved = None if known_moments is None else known_moments.get((min(source, target), max(source, target)))
                        if saved is None:
                            missing.append(j)
                            continue
                        saved = np.asarray(saved)
                        if saved.shape != (3, self.components) or not np.all(np.isfinite(saved)):
                            raise ValueError('compatible finite reference moment orders required')
                        # Archive entries are indexed by increasing basis index;
                        # n/f above use the less-excited-endpoint convention.
                        value = saved.sum(axis=0)
                        native_source = target if reverse[j] else source
                        native_target = source if reverse[j] else target
                        block[j] = value if native_source <= native_target else value.conjugate()
                    if missing:
                        block[missing] = self.moments(n[missing], f[missing]).sum(axis=1)
                        work += int(self.last_work.sum())
                    if work > maximum_column_work:
                        raise MemoryError('native dipole source-column work budget exceeded')
                    block[reverse] = block[reverse].conjugate()
                    values[first:first+len(final)] = block
                    completed = first+len(final)
                    if partial_path is not None:
                        save(partial_path, values, completed, work)
                    if progress is not None:
                        progress(dict(source=int(source), completed=completed, total=len(basis), work=work,
                                      restored=False))
                if final_path is not None:
                    save(final_path, values, len(basis), work)
                    partial_path.unlink(missing_ok=True)
                # Canonical Hermitian completion is explicit; no probabilities
                # are converted back into phases.
                if adjoint:
                    values = values.copy()
                values.setflags(write=False)
                with lock:
                    cache[key] = values
                    while len(cache) > cached_columns:
                        cache.popitem(last=False)
                    pending.pop(key)
                    future.set_result(values)
                return values
            except BaseException as error:
                with lock:
                    pending.pop(key, None)
                    future.set_exception(error)
                raise
        packet_cache = {'input': None, 'value': None}
        packet_lock = Lock()
        def action(x, component, adjoint=False):
            x = np.asarray(x).reshape(len(basis), -1)
            sources = np.flatnonzero(np.any(x != 0, axis=1))
            if (len(sources) > maximum_input_sources
                    or x.nbytes*2+column_bytes*(x.shape[1]+1) > maximum_workspace_bytes//2):
                raise MemoryError('native property packet action exceeds source or workspace budget')
            with packet_lock:
                previous = packet_cache['input']
                if previous is not None and previous.shape == x.shape and np.array_equal(previous, x):
                    return packet_cache['value'][:, component, :]
            # Accumulate all property components together. Subsequent dipole
            # axes reuse this packet even when its input has more occupied
            # columns than the bounded column cache can retain.
            result = np.zeros((len(basis), self.components, x.shape[1]), complex)
            if workers == 1 or len(sources) < 2:
                for source in sources:
                    result += column(source, adjoint)[:, :, None]*x[source]
            else:
                # Bound queued/completed columns by available memory, allowing
                # free workers to advance while an earlier column is costly.
                # Accumulate in input order for reproducible reductions.
                buffered_columns = max(1, maximum_workspace_bytes//(4*column_bytes))
                active_workers = min(workers, buffered_columns)
                with ThreadPoolExecutor(max_workers=active_workers) as executor:
                    for first in range(0, len(sources), buffered_columns):
                        selected = sources[first:first+buffered_columns]
                        for source, values in zip(selected, executor.map(lambda s: column(s, adjoint), selected)):
                            result += values[:, :, None]*x[source]
            result.setflags(write=False)
            with packet_lock:
                packet_cache['input'] = x.copy()
                packet_cache['value'] = result
            return result[:, component, :]
        operators = []
        for component in range(self.components):
            op = LinearOperator((len(basis), len(basis)),
                matvec=lambda x, k=component: action(x, k)[:, 0],
                matmat=lambda x, k=component: action(x, k),
                rmatvec=lambda x, k=component: action(x, k, True)[:, 0], dtype=complex)
            op.coordinate_id = coordinate_id
            operators.append(op)
        return tuple(operators)
