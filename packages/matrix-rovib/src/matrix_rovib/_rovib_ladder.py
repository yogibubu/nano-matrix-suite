"""Normal-ordered operators and occupation-dependent transition amplitudes.

This algebra evaluates supplied operators; it does not infer an HDC wave
operator from scalar energies. No state-specific eigenvectors are constructed.
"""
from dataclasses import dataclass
from itertools import product
from math import comb, factorial, sqrt
from types import MappingProxyType

import numpy as np


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class LadderPolynomial:
    """Sum C[r,s] product_i (a_i^dagger)^r_i a_i^s_i, with no hidden factorial.

    Coefficients are scalar complex numbers. Use one polynomial per property
    component. All mode axes refer to the explicit coordinate_id.
    """
    mode_count: int
    terms: dict
    coordinate_id: str

    def __post_init__(self):
        n = _integer(self.mode_count, "mode_count", 1)
        if not isinstance(self.coordinate_id, str) or not self.coordinate_id.strip():
            raise ValueError("nonempty coordinate_id required")
        cleaned = {}
        for key, value in self.terms.items():
            if len(key) != 2 or any(len(powers) != n for powers in key):
                raise ValueError("each key must contain creation and annihilation exponent vectors")
            r, s = (tuple(_integer(k, "exponent") for k in powers) for powers in key)
            if max((*r, *s)) > np.iinfo(np.int64).max // 4:
                raise ValueError("exponents exceed safe integer range")
            c = complex(value)
            if not np.isfinite(c):
                raise ValueError("finite scalar coefficients required")
            if c != 0:
                cleaned[r, s] = c
        object.__setattr__(self, "terms", MappingProxyType(cleaned))

    def _compatible(self, other):
        if not isinstance(other, LadderPolynomial):
            raise TypeError("LadderPolynomial required")
        if (self.mode_count, self.coordinate_id) != (other.mode_count, other.coordinate_id):
            raise ValueError("operators must share mode count and coordinate_id")

    def scaled(self, coefficient):
        return LadderPolynomial(self.mode_count,
            {key: coefficient * value for key, value in self.terms.items()}, self.coordinate_id)

    def __add__(self, other):
        self._compatible(other)
        terms = dict(self.terms)
        for key, value in other.terms.items():
            terms[key] = terms.get(key, 0j) + value
        return LadderPolynomial(self.mode_count, terms, self.coordinate_id)

    def adjoint(self):
        return LadderPolynomial(self.mode_count,
            {(s, r): c.conjugate() for (r, s), c in self.terms.items()}, self.coordinate_id)

    def compose(self, other, *, maximum_terms=100000, maximum_contractions=1000000):
        """Exact boson contractions; caps raise instead of dropping terms.

        a^s (a^dagger)^u = sum_k binom(s,k) binom(u,k) k!
                                  (a^dagger)^(u-k) a^(s-k).
        """
        self._compatible(other)
        _integer(maximum_terms, "maximum_terms", 1)
        _integer(maximum_contractions, "maximum_contractions", 1)
        result = {}; actions = 0
        for (r, s), left in self.terms.items():
            for (u, v), right in other.terms.items():
                ranges = [range(min(a, b) + 1) for a, b in zip(s, u)]
                count = 1
                for choices in ranges:
                    count *= len(choices)
                actions += count
                if actions > maximum_contractions:
                    raise MemoryError("normal-order contraction budget exceeded")
                for k in product(*ranges):
                    factor = _factor(s, u, k)
                    key = (tuple(a+b-c for a, b, c in zip(r, u, k)),
                           tuple(a+b-c for a, b, c in zip(s, v, k)))
                    value = result.get(key, 0j) + left * right * factor
                    if value == 0:
                        result.pop(key, None)
                    else:
                        result[key] = value
                    if len(result) > maximum_terms:
                        raise MemoryError("normal-ordered term budget exceeded")
        return LadderPolynomial(self.mode_count, result, self.coordinate_id)

    def commutator(self, other, **budgets):
        return self.compose(other, **budgets) + other.compose(self, **budgets).scaled(-1)


def ladder_polynomial_from_qp(mode_count, terms, *, coordinate_id,
                              maximum_terms=100000, maximum_contractions=1000000):
    """Convert ordered (coefficient, ((kind, mode), ...)) q/p monomials.

    q=(a^dagger+a)/sqrt(2), p=i(a^dagger-a)/sqrt(2). The order of
    noncommuting q/p factors is preserved. Input coefficients include the Taylor multiplicity factorials.
    """
    n = _integer(mode_count, "mode_count", 1)
    zero = (0,) * n
    # Accumulate already validated normal-ordered terms, then validate the
    # complete polynomial once. Rebuilding it after every input word made
    # a twelve-mode quartic field quadratic in the number of coefficients.
    result = {}
    budgets = dict(maximum_terms=maximum_terms, maximum_contractions=maximum_contractions)
    for coefficient, operators in terms:
        term = LadderPolynomial(n, {(zero, zero): coefficient}, coordinate_id)
        for kind, mode in operators:
            mode = _integer(mode, "mode")
            if mode >= n or kind not in ("q", "p"):
                raise ValueError("q/p kind and a valid mode index required")
            factor = LadderPolynomial(n, _operator(n, kind, mode), coordinate_id)
            term = term.compose(factor, **budgets)
        for key, value in term.terms.items():
            total = result.get(key, 0j) + value
            if total:
                result[key] = total
            else:
                result.pop(key, None)
        if len(result) > maximum_terms:
            raise MemoryError("normal-ordered property term budget exceeded")
    return LadderPolynomial(n, result, coordinate_id)



def _factor(
    annihilators: tuple[int, ...], creators: tuple[int, ...],
    contraction: tuple[int, ...],
) -> int:
    value = 1
    for b, c, h in zip(annihilators, creators, contraction):
        if h < 0 or h > min(b, c):
            return 0
        value *= comb(b, h) * comb(c, h) * factorial(h)
    return value


def _operator(n: int, kind: str, mode: int) -> dict:
    unit = tuple(int(i == mode) for i in range(n))
    zero = (0,) * n
    if kind == "q":
        return {(unit, zero): 1 / sqrt(2), (zero, unit): 1 / sqrt(2)}
    return {(unit, zero): 1j / sqrt(2), (zero, unit): -1j / sqrt(2)}
