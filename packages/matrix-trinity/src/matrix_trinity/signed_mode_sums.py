"""Explicit signed-mode PT2 transition equations, alongside retained backends.

Each q/p word is expanded with its literal signed square-root factors. Paths
with the same occupation endpoints are collected before testing a mechanical
numerator or dividing by a harmonic gap. The seven double-cubic terms are
evaluated by sparse joins of these finite supports; there is no oscillator
basis cutoff, normal-ordered polynomial, or call to a retained property engine.
Inputs use dimensionless modes and mechanical coefficients in cm^-1.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from math import sqrt
from itertools import combinations_with_replacement, permutations, product
from types import MappingProxyType

import numpy as np


class SignedModeWorkLimitError(RuntimeError):
    """The explicit evaluation reached its declared work budget."""


def _occupation(value, modes):
    state = tuple(value)
    if len(state) != modes or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0
        for v in state
    ):
        raise ValueError("occupations must be nonnegative integer vectors of the mode count")
    return tuple(map(int, state))


def _array(values, shape, *, real=False):
    raw = np.asarray(values)
    if raw.shape != shape or not np.all(np.isfinite(raw)):
        raise ValueError(f"finite tensor of shape {shape} required")
    if real and np.iscomplexobj(raw) and np.any(raw.imag):
        raise ValueError("the mechanical tensors must be real")
    result = np.array(raw.real if real else raw, dtype=float if real else complex, copy=True)
    result.setflags(write=False)
    return result


def _remember(cache, key, build, size):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = build()
    cache[key] = value
    while len(cache) > size:
        cache.popitem(last=False)
    return value


class SignedModeField:
    """Frozen molecular vertices and direct-pair masks for the explicit sums.

    ``exclusions`` maps each occupation to its directly retained neighbours;
    diagonal links are always excluded and supplied pairs are symmetrized.
    ``virtual_fermi_partition`` optionally supplies the existing reduced-field
    selector for virtual occupations. Only its partition is shared; all
    transition contractions remain explicit signed-mode sums.
    Cache bounds limit storage, never the vibrational intermediate support.
    ``maximum_word_paths`` optionally sets a per-moment work limit; exceeding
    it raises an exception, with no truncation or silent fallback. The default
    is unrestricted. Instances are reusable
    serially; independent instances should be used by concurrent workers.
    """

    def __init__(self, frequencies, f3, f4, g1, g2, exclusions=None, *,
                 tolerance=1e-6, numerator_tolerance=1e-12,
                 maximum_word_paths=None, cache_size=512,
                 virtual_fermi_partition=None):
        omega = np.asarray(frequencies)
        if omega.ndim != 1 or not len(omega) or np.iscomplexobj(omega):
            raise ValueError("positive finite harmonic wavenumbers required")
        self.omega = _array(omega, omega.shape, real=True)
        if np.any(self.omega <= 0):
            raise ValueError("positive finite harmonic wavenumbers required")
        self.modes = n = len(omega)
        tensors = [_array(t, (n,) * rank, real=True)
                   for t, rank in ((f3, 3), (f4, 4), (g1, 3), (g2, 4))]
        f3, f4, g1, g2 = tensors
        if not all(np.allclose(t, t.swapaxes(a, b), atol=1e-10, rtol=1e-12)
                   for t, a, b in ((f3, 0, 1), (f3, 1, 2),
                                    (f4, 0, 1), (f4, 1, 2), (f4, 2, 3),
                                    (g1, 0, 1), (g2, 0, 1), (g2, 2, 3))):
            raise ValueError("symmetric force tensors and kinetic/derivative metric pairs required")
        for value in (tolerance, numerator_tolerance):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("positive finite denominator and numerator tolerances required")
        if ((maximum_word_paths is not None and
             (isinstance(maximum_word_paths, bool) or not isinstance(maximum_word_paths, int)
              or maximum_word_paths < 1)) or isinstance(cache_size, bool)
                or not isinstance(cache_size, int) or cache_size < 1):
            raise ValueError("positive integer work limit and cache size required")
        self.tolerance = float(tolerance)
        self.numerator_tolerance = float(numerator_tolerance)
        self.maximum_word_paths = maximum_word_paths
        self.cache_size = cache_size
        self._work = 0
        self._cache = OrderedDict()
        pairs = {}
        if exclusions is not None:
            if not isinstance(exclusions, Mapping):
                raise ValueError("exclusions must map occupations to direct neighbours")
            for source, targets in exclusions.items():
                source = _occupation(source, n)
                for target in targets:
                    target = _occupation(target, n)
                    pairs.setdefault(source, set()).add(target)
                    pairs.setdefault(target, set()).add(source)
        self.exclusions = MappingProxyType({key: frozenset(values) for key, values in pairs.items()})
        if virtual_fermi_partition is not None:
            from .reduced_resonant_transitions import PairReducedField
            if (not isinstance(virtual_fermi_partition, PairReducedField)
                    or not np.array_equal(virtual_fermi_partition.frequencies, self.omega)):
                raise ValueError("virtual Fermi partition must match the signed-mode frequencies")
        self._virtual_fermi_partition = virtual_fermi_partition
        self._tensors = (f3, f4, g1, g2)
        self._path_cache = OrderedDict()
        self._has_cubic = bool(np.any(f3) or np.any(g1))
        self._has_quartic = bool(np.any(f4) or np.any(g2))
        cubic = []
        for tensor, factor, destination, kinetic in (
            (f3, 1 / 6, cubic, False), (g1, 1 / 2, cubic, True),
        ):
            for index in zip(*np.nonzero(tensor), strict=True):
                index = tuple(map(int, index))
                if kinetic:
                    word = ((index[0], 1), *((i, 0) for i in index[2:]), (index[1], 1))
                else:
                    word = tuple((i, 0) for i in index)
                destination.append((word, factor * tensor[index]))
        self._terms = tuple(cubic)

    def internal(self, target, source):
        if target == source or target in self.exclusions.get(source, ()):
            return True
        if self._virtual_fermi_partition is None:
            return False
        shift = tuple(t - s for t, s in zip(target, source))
        return self._virtual_fermi_partition.internal(source, shift)

    def _word(self, source, word):
        self._work += 2 ** len(word)
        if self.maximum_word_paths is not None and self._work > self.maximum_word_paths:
            raise SignedModeWorkLimitError("explicit signed-mode word-path budget exceeded")
        paths = {source: 1.0 + 0j}
        for mode, momentum in reversed(word):
            next_paths = {}
            for state, value in paths.items():
                for sign in (-1, 1):
                    if state[mode] + sign < 0:
                        continue
                    factor = sqrt((state[mode] + (1 + sign) / 2) / 2)
                    if momentum:
                        factor *= 1j * sign
                    target = list(state)
                    target[mode] += sign
                    target = tuple(target)
                    next_paths[target] = next_paths.get(target, 0j) + factor * value
            paths = next_paths
        return paths

    def _cubic(self, source):
        def build():
            values = {}
            for word, coefficient in self._terms:
                for target, value in self._word(source, word).items():
                    values[target] = values.get(target, 0j) + coefficient * value
            return MappingProxyType({s: v for s, v in values.items() if v != 0})
        return _remember(self._cache, ("cubic", source), build, self.cache_size)

    def _element(self, source, target, rank):
        """Bare cubic/quartic sum for one exact endpoint, with no dense Q vertex.

        A word reaching a shift contains abs(shift) mandatory indices and zero,
        one or two cancelling mode pairs. This enumerates every possible word
        once, retaining its raw metric ordering and signed occupation factors.
        """
        if not (self._has_cubic if rank == 3 else self._has_quartic):
            return 0j
        if rank == 3 and ("cubic", source) in self._cache:
            return self._cache[("cubic", source)].get(target, 0j)
        delta = tuple(t - n for n, t in zip(source, target, strict=True))
        degree = sum(abs(v) for v in delta)
        if degree > rank or (rank - degree) % 2:
            return 0j
        def build():
            mandatory = tuple(i for i, count in enumerate(delta) for _ in range(abs(count)))
            terms = []
            f3, f4, g1, g2 = self._tensors
            for pairs in combinations_with_replacement(range(self.modes), (rank - degree) // 2):
                indices = mandatory + tuple(i for i in pairs for _ in range(2))
                for order in sorted(set(permutations(indices))):
                    for signs in product((-1, 1), repeat=rank):
                        shift = [0] * self.modes
                        for i, sign in zip(order, signs, strict=True):
                            shift[i] += sign
                        if tuple(shift) != delta:
                            continue
                        if rank == 3:
                            i, j, k = order
                            coefficient = f3[order] / 6 - signs[0] * signs[2] * g1[i, k, j] / 2
                        else:
                            i, j, k, ell = order
                            coefficient = f4[order] / 24 - signs[0] * signs[3] * g2[i, ell, j, k] / 4
                        if coefficient != 0:
                            terms.append((order, signs, coefficient * 2 ** (-rank / 2)))
            return tuple(terms)
        paths = _remember(self._path_cache, (rank, delta), build, self.cache_size)
        self._work += len(paths)
        if self.maximum_word_paths is not None and self._work > self.maximum_word_paths:
            raise SignedModeWorkLimitError("explicit signed-mode word-path budget exceeded")
        value = 0j
        for order, signs, coefficient in paths:
            state = list(source)
            amplitude = coefficient
            for mode, sign in reversed(tuple(zip(order, signs, strict=True))):
                if state[mode] + sign < 0:
                    break
                amplitude *= sqrt(state[mode] + (1 + sign) / 2)
                state[mode] += sign
            else:
                value += amplitude
        return value

    def _divide(self, source, values):
        result = {}
        for target, numerator in values.items():
            if self.internal(target, source) or abs(numerator) <= self.numerator_tolerance:
                continue
            gap = float(np.dot(self.omega, np.subtract(source, target)))
            if abs(gap) <= self.tolerance:
                raise ValueError(f"unresolved signed-mode denominator for {source}, {target}")
            result[target] = numerator / gap
        return MappingProxyType(result)

    def _first(self, source):
        return _remember(self._cache, ("first", source),
                         lambda: self._divide(source, self._cubic(source)), self.cache_size)

    def _second(self, source, targets):
        # Only endpoints multiplied by a nonzero linear property are needed.
        # All external cubic intermediates remain in the contraction.
        targets = tuple(sorted(t for t in targets if not self.internal(t, source)))
        if not targets:
            return {}
        def build():
            numerator = {}
            external = self._first(source)
            internal = {u: c for u, c in self._cubic(source).items()
                        if self.internal(u, source)}
            for target in targets:
                value = self._element(source, target, 4)
                for middle, right in external.items():
                    value += self._element(middle, target, 3) * right
                for middle, right in internal.items():
                    left = self._divide(middle, {target: self._element(middle, target, 3)})
                    value -= left.get(target, 0j) * right
                numerator[target] = value
            return self._divide(source, numerator)
        return _remember(self._cache, ("second", source, targets), build, self.cache_size)

    def _overlap(self, left, right):
        a, b = self._first(left), self._first(right)
        return sum(value.conjugate() * b.get(state, 0j) for state, value in a.items())


class SignedModeProperty:
    """Order-resolved coordinate or symmetric magnetic transition moments.

    ``moment(initial, final)`` returns a complex array with shape
    ``(3, components)``. All supplied derivative arrays are copied and frozen.
    This is the direct signed-mode formulation; prescribed Cartesian pole-first
    corrections and two-sided polyad mixing belong to the spectrum entry point.
    """

    def __init__(self, field, first, second, third, *, momentum=False):
        if not isinstance(field, SignedModeField):
            raise TypeError("SignedModeField required")
        self.field = field
        n = field.modes
        raw = np.asarray(first)
        if raw.ndim != 2 or not raw.shape[0]:
            raise ValueError("property derivatives must have a nonempty component axis")
        self.components = raw.shape[0]
        arrays = [_array(t, (self.components,) + (n,) * rank)
                  for rank, t in enumerate((first, second, third), 1)]
        terms = []
        for rank, tensor in enumerate(arrays, 1):
            current = []
            for index in zip(*np.nonzero(np.any(tensor != 0, axis=0)), strict=True):
                index = tuple(map(int, index))
                values = tensor[(slice(None), *index)]
                if not momentum:
                    words = (tuple((i, 0) for i in index),)
                    factor = (1.0, 0.5, 1 / 6)[rank - 1]
                elif rank == 1:
                    words, factor = (((index[0], 1),),), 1.0
                else:
                    words = (((index[0], 1), *((i, 0) for i in index[1:])),
                             (*((i, 0) for i in index[1:]), (index[0], 1)))
                    factor = 0.5 if rank == 2 else 0.25
                current.extend((word, factor * values) for word in words)
            terms.append(tuple(current))
        self._terms = tuple(terms)
        self._cache = OrderedDict()

    def _property(self, source, rank):
        def build():
            values = {}
            for word, coefficient in self._terms[rank]:
                for target, value in self.field._word(source, word).items():
                    values[target] = values.get(target, 0) + coefficient * value
            for value in values.values():
                value.setflags(write=False)
            return MappingProxyType(values)
        return _remember(self._cache, (rank, source), build, self.field.cache_size)

    def moment(self, initial, final):
        f = self.field
        initial = _occupation(initial, f.modes)
        final = _occupation(final, f.modes)
        f._work = 0
        zero = np.zeros(self.components, dtype=complex)
        p0, p1, p2 = (self._property(initial, rank) for rank in range(3))
        ai, af = f._first(initial), f._first(final)
        bi = f._second(initial, self._property(final, 0))
        bf = f._second(final, p0)
        result = np.array((p0.get(final, zero), p1.get(final, zero), p2.get(final, zero)))
        for middle, value in af.items():
            result[1] += value.conjugate() * p0.get(middle, zero)
            result[2] += value.conjugate() * p1.get(middle, zero)
        for middle, value in ai.items():
            result[1] += self._property(middle, 0).get(final, zero) * value
            result[2] += self._property(middle, 1).get(final, zero) * value
            for left, amplitude in self._property(middle, 0).items():
                result[2] += af.get(left, 0j).conjugate() * amplitude * value
        for middle, value in bf.items():
            result[2] += value.conjugate() * p0.get(middle, zero)
        for middle, value in bi.items():
            result[2] += self._property(middle, 0).get(final, zero) * value
        for state in {final, *f.exclusions.get(final, ())}:
            if state in p0:
                result[2] -= 0.5 * f._overlap(final, state) * p0[state]
        for state in {initial, *f.exclusions.get(initial, ())}:
            value = self._property(state, 0).get(final)
            if value is not None:
                result[2] -= 0.5 * value * f._overlap(state, initial)
        return result
