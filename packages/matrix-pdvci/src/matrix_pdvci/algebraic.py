"""Algebraic VP2TD followed by selected, perturbative-grade-preserving VCI.

The harmonic Liouvillian is inverted on normal-ordered coefficients, once.
Promotion reverses only the selected-space part of that transformation.
The bulk transformation uses operator coefficients. An optional finite-domain
restriction subtracts cached boundary paths consistently for H and properties.
The numerical residual-coupling solver in ``selection`` is a separate method.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import comb, factorial, sqrt, hypot
from time import perf_counter
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np
from scipy import sparse

State = tuple[int, ...]
Monomial = tuple[State, State]  # creators, annihilators


def _state(values: Iterable[int], size: int) -> State:
    raw = tuple(values)
    if len(raw) != size or any(isinstance(v, (bool, np.bool_)) or
                              not isinstance(v, (int, np.integer)) or v < 0 for v in raw):
        raise ValueError("occupations must be nonnegative integers of the mode dimension")
    return tuple(int(v) for v in raw)


@dataclass(frozen=True)
class BosonPolynomial:
    """Finite normally ordered oscillator polynomial, without modal cutoffs.

    A coefficient key ``(alpha, beta)`` means ``(a†)**alpha a**beta``.
    Operators q and p are dimensionless; frequencies and Hamiltonian
    coefficients are in cm^-1. Perturbative order is supplied separately.
    """

    nmodes: int
    coefficients: Mapping[Monomial, complex]

    def __post_init__(self) -> None:
        if isinstance(self.nmodes, bool) or not isinstance(self.nmodes, int) or self.nmodes < 1:
            raise ValueError("nmodes must be a positive integer")
        checked: dict[Monomial, complex] = {}
        for (alpha, beta), value in self.coefficients.items():
            key = (_state(alpha, self.nmodes), _state(beta, self.nmodes))
            value = complex(value)
            if not np.isfinite(value):
                raise ValueError("polynomial coefficients must be finite")
            if value != 0:
                checked[key] = value
        object.__setattr__(self, "coefficients", MappingProxyType(checked))

    @classmethod
    def _from_internal_coefficients(cls, nmodes, coefficients):
        """Reuse validated supports produced by the closed operator algebra.

        External inputs always pass through __post_init__. Internal sums,
        scalings and boson contractions create valid nonnegative supports
        by construction; rechecking every mode of every term is redundant.
        New numerical coefficients still receive the finite-value check.
        """
        checked={key:complex(value) for key,value in coefficients.items() if value != 0}
        values=np.fromiter(checked.values(),dtype=complex,count=len(checked))
        if not np.all(np.isfinite(values)):
            raise ValueError("polynomial coefficients must be finite")
        result=object.__new__(cls)
        object.__setattr__(result,"nmodes",nmodes)
        object.__setattr__(result,"coefficients",MappingProxyType(checked))
        return result

    @classmethod
    def zero(cls, nmodes: int) -> BosonPolynomial:
        return cls(nmodes, {})

    @classmethod
    def identity(cls, nmodes: int) -> BosonPolynomial:
        zeros = (0,) * nmodes
        return cls(nmodes, {(zeros, zeros): 1.0})

    def __add__(self, other: BosonPolynomial) -> BosonPolynomial:
        if self.nmodes != other.nmodes:
            raise ValueError("polynomial mode dimensions differ")
        if not other.coefficients:return self
        if not self.coefficients:return other
        out = dict(self.coefficients)
        for key, value in other.coefficients.items():
            out[key] = out.get(key, 0.0) + value
        return BosonPolynomial._from_internal_coefficients(self.nmodes, out)

    def __sub__(self, other: BosonPolynomial) -> BosonPolynomial:
        return self + (-1.0) * other

    def __rmul__(self, value: complex) -> BosonPolynomial:
        if value==1:return self
        if value==0:return BosonPolynomial.zero(self.nmodes)
        return BosonPolynomial._from_internal_coefficients(self.nmodes, {k: value * v for k, v in self.coefficients.items()})

    def __matmul__(self, other: BosonPolynomial) -> BosonPolynomial:
        """Exact boson contractions, with no intermediate-state enumeration."""
        if self.nmodes != other.nmodes:
            raise ValueError("polynomial mode dimensions differ")
        out: dict[Monomial, complex] = {}
        for (alpha, beta), left in self.coefficients.items():
            for (gamma, delta), right in other.coefficients.items():
                active = [i for i in range(self.nmodes) if min(beta[i], gamma[i])]
                for counts in product(*(range(min(beta[i], gamma[i]) + 1) for i in active)):
                    aa = [a + g for a, g in zip(alpha, gamma)]
                    bb = [b + d for b, d in zip(beta, delta)]
                    factor = 1
                    for i, h in zip(active, counts):
                        aa[i] -= h
                        bb[i] -= h
                        factor *= comb(beta[i], h) * comb(gamma[i], h) * factorial(h)
                    key = (tuple(aa), tuple(bb))
                    out[key] = out.get(key, 0.0) + left * right * factor
        return BosonPolynomial._from_internal_coefficients(self.nmodes, out)

    def adjoint(self) -> BosonPolynomial:
        return BosonPolynomial._from_internal_coefficients(self.nmodes, {(b, a): v.conjugate()
                                            for (a, b), v in self.coefficients.items()})

    def commutator(self, other: BosonPolynomial) -> BosonPolynomial:
        if self.nmodes != other.nmodes:
            raise ValueError("polynomial mode dimensions differ")
        if not self.coefficients or not other.coefficients:return BosonPolynomial.zero(self.nmodes)
        if (self.nmodes <= 63 and
            len(self.coefficients) * len(other.coefficients) >= 10000 and
            self._maximum_degree <= 4 and other._maximum_degree <= 4 and
            self._maximum_degree + other._maximum_degree <= 6):
            from .boson_native import compact_commutator
            return BosonPolynomial._from_internal_coefficients(self.nmodes, compact_commutator(self, other))
        # The zero-contraction products cancel identically. Omit them before
        # floating-point accumulation, so cubic commutators stay quartic.
        if self.nmodes != other.nmodes:
            raise ValueError("polynomial mode dimensions differ")
        out: dict[Monomial, complex] = {}
        from .contraction_index import contraction_pairs
        left_terms=tuple(self.coefficients.items());right_terms=tuple(other.coefficients.items())
        for i,j in contraction_pairs(self.coefficients,other.coefficients):
                (alpha,beta),left=left_terms[i];(gamma,delta),right=right_terms[j]
                for a, b, g, d, sign in ((alpha, beta, gamma, delta, 1),
                                          (gamma, delta, alpha, beta, -1)):
                    active = [i for i in range(self.nmodes) if min(b[i], g[i])]
                    if not active:
                        continue
                    for counts in product(*(range(min(b[i], g[i]) + 1) for i in active)):
                        if not any(counts):
                            continue
                        aa = [x + y for x, y in zip(a, g)]
                        bb = [x + y for x, y in zip(b, d)]
                        factor = sign
                        for i, h in zip(active, counts):
                            aa[i] -= h
                            bb[i] -= h
                            factor *= comb(b[i], h) * comb(g[i], h) * factorial(h)
                        key = (tuple(aa), tuple(bb))
                        out[key] = out.get(key, 0.0) + left * right * factor
        return BosonPolynomial._from_internal_coefficients(self.nmodes, out)

    def _assert_adjoint(self, sign: int = 1) -> None:
        # Coefficients are immutable. Reuse a successful check for this sign;
        # the opposite adjoint symmetry remains an independent requirement.
        checked=self.__dict__.get('_validated_adjoint_signs',frozenset())
        if sign in checked:return
        if hasattr(self.coefficients,'assert_adjoint'):
            self.coefficients.assert_adjoint(sign)
            object.__setattr__(self,'_validated_adjoint_signs',checked|{sign})
            return
        # Check the coefficient map directly: constructing the adjoint,
        # difference and scaled copies would repeatedly validate the same
        # large occupation tuples without adding a mathematical check.
        scale = max((abs(v) for v in self.coefficients.values()), default=1.0)
        error = max((abs(v-sign*self.coefficients.get((b,a),0j).conjugate())
                     for (a,b),v in self.coefficients.items()),default=0.0)
        if error > 1e-10 * max(1.0,scale):
            raise ValueError("operator does not have the required adjoint symmetry")
        object.__setattr__(self,'_validated_adjoint_signs',checked|{sign})

    @cached_property
    def _maximum_degree(self):
        packed=self.__dict__.get('_grouped_native')
        if packed is not None:return int(packed[-1])
        return max((sum(a)+sum(b) for a,b in self.coefficients),default=0)

    @cached_property
    def _grouped_native(self):
        from .boson_native import grouped_polynomial
        return grouped_polynomial(self)

    @cached_property
    def _compact_native(self):
        from .boson_native import prepare_compact_polynomial
        return prepare_compact_polynomial(self)

    @cached_property
    def _adjoint_native(self):
        from .boson_native import adjoint_grouped_polynomial
        packed = self._grouped_native
        return None if packed is None else adjoint_grouped_polynomial(*packed)

    def connected_column(self, right: State) -> dict[State, complex]:
        right = _state(right, self.nmodes)
        if len(self.coefficients)>=64:
            from .boson_native import grouped_column
            native=grouped_column(self,right)
            if native is not None:return native
        out: dict[State, complex] = {}
        for (alpha, beta), coefficient in self.coefficients.items():
            if any(n < b for n, b in zip(right, beta)):
                continue
            left = tuple(n - b + a for n, a, b in zip(right, alpha, beta))
            amplitude = coefficient
            for n, a, b in zip(right, alpha, beta):
                for k in range(b):
                    amplitude *= sqrt(n - k)
                for k in range(a):
                    amplitude *= sqrt(n - b + k + 1)
            out[left] = out.get(left, 0.0) + amplitude
        return {state: value for state, value in out.items() if value != 0}

    def matrix(self, states: Iterable[State]) -> sparse.csr_matrix:
        states = tuple(_state(n, self.nmodes) for n in states)
        if len(set(states)) != len(states):
            raise ValueError("selected products must be unique")
        if len(self.coefficients)*len(states)>20000 or len(states)>=256:
            from .boson_native import rectangular_normal_matrix
            native=rectangular_normal_matrix(self,states,states)
            if native is not None:return native
        index = {n: i for i, n in enumerate(states)}
        rows, cols, data = [], [], []
        for j, n in enumerate(states):
            for left, value in self.connected_column(n).items():
                i = index.get(left)
                if i is not None:
                    rows.append(i)
                    cols.append(j)
                    data.append(value)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(states), len(states)), dtype=complex)


def coordinate_polynomial(nmodes: int, mode: int, word: str) -> BosonPolynomial:
    """Ordered q/p word, e.g. ``p_q_q_p``; multiplication precedes projection."""
    if isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode < nmodes:
        raise ValueError("invalid coordinate index")
    unit = tuple(1 if i == mode else 0 for i in range(nmodes))
    zeros = (0,) * nmodes
    q = BosonPolynomial(nmodes, {(unit, zeros): 1 / sqrt(2), (zeros, unit): 1 / sqrt(2)})
    p = BosonPolynomial(nmodes, {(unit, zeros): 1j / sqrt(2), (zeros, unit): -1j / sqrt(2)})
    out = BosonPolynomial.identity(nmodes)
    for token in word.split("_"):
        if token not in ("q", "p"):
            raise ValueError("coordinate words contain only q and p separated by underscores")
        out = out @ (q if token == "q" else p)
    return out


def coordinate_terms(nmodes: int, terms: Iterable[tuple[complex, Iterable[tuple[int, str]]]]) -> BosonPolynomial:
    """Build from coefficients and ordered coordinate factors.

    Derivative factorials, metric prefactors, units and perturbative grades
    belong to the input. Curvilinear words such as p_i q_j q_k p_l retain
    their order. This function does not infer grade from polynomial degree.
    """
    terms = [(c,tuple(f)) for c,f in terms]
    if len(terms)>=64:
        from .boson_native import compact_coordinate_terms
        native = compact_coordinate_terms(nmodes,terms)
        if native is not None:
            return BosonPolynomial(nmodes,native)
    coefficients = {}
    words = {}
    for coefficient, factors in terms:
        term = BosonPolynomial.identity(nmodes)
        for mode, word in factors:
            key=(mode,word)
            if key not in words:
                words[key]=coordinate_polynomial(nmodes,mode,word)
            term = term @ words[key]
        for key, value in term.coefficients.items():
            coefficients[key] = coefficients.get(key, 0j) + coefficient * value
    return BosonPolynomial(nmodes, coefficients)



@dataclass(frozen=True)
class GradedBosonOperator:
    zero: BosonPolynomial
    first: BosonPolynomial
    second: BosonPolynomial

    def __post_init__(self) -> None:
        if len({self.zero.nmodes, self.first.nmodes, self.second.nmodes}) != 1:
            raise ValueError("all grades must have the same mode dimension")
        for component in (self.zero, self.first, self.second):
            component._assert_adjoint()

    @property
    def components(self) -> tuple[BosonPolynomial, ...]:
        return self.zero, self.first, self.second


def _split_liouvillian(operator: BosonPolynomial, frequencies: np.ndarray, window: float, shift: float = 0., diagonal_window=None,mixing_threshold=None,occupation_bound=3):
    retained, generator = {}, {}
    for (alpha, beta), coefficient in operator.coefficients.items():
        gap = float(np.dot(frequencies, np.subtract(alpha, beta)))
        cutoff=window if diagonal_window is None or sum(bool(a or b)for a,b in zip(alpha,beta))>1 else diagonal_window
        keep=abs(gap)<=cutoff
        if keep and mixing_threshold is not None and abs(gap)>1e-8:
            # Existing normal-ordered ladder algebra bounds the contact on
            # the declared low-occupation target domain. Weak near-window
            # terms stay perturbative; they are never discarded.
            from math import factorial
            bounds=[]
            for left,right in ((alpha,beta),(beta,alpha)):
                bound=1.
                for a,b in zip(left,right):
                    n=max(occupation_bound,b)
                    bound*=np.sqrt(factorial(n)*factorial(n-b+a))/factorial(n-b)
                bounds.append(bound)
            bound=max(bounds) # one decision for an adjoint pair
            keep=abs(coefficient)*bound/abs(gap)>=mixing_threshold
        if keep:
            retained[(alpha, beta)] = coefficient
        else:
            if not shift:
                generator[(alpha, beta)] = -coefficient / gap
            else:
                length = hypot(gap, shift)
                inverse = (gap / length) / length
                generator[(alpha, beta)] = -coefficient * inverse
                retained[(alpha, beta)] = coefficient * (1. - gap * inverse)
    return (BosonPolynomial._from_internal_coefficients(operator.nmodes, retained),
            BosonPolynomial._from_internal_coefficients(operator.nmodes, generator))


def _forward(operator: GradedBosonOperator, s1: BosonPolynomial, s2: BosonPolynomial) -> GradedBosonOperator:
    o0, o1, o2 = operator.components
    c01 = o0.commutator(s1)
    return GradedBosonOperator(o0, o1 + c01,
                              o2 + o1.commutator(s1) + o0.commutator(s2)
                              + 0.5 * c01.commutator(s1))


def _retained_neighbors(reference, operators, state, coupling_tolerance_cm,
                        mixing_threshold=None):
    """Membership only: preserve all saved operator coefficients and X."""
    if mixing_threshold is not None and (not np.isfinite(mixing_threshold) or mixing_threshold <= 0):
        raise ValueError('Resonance membership threshold must be positive and finite')
    neighbors = {}
    for operator in operators:
        for partner, value in operator.connected_column(state).items():
            if partner == state:continue
            if mixing_threshold is None:
                if abs(value) > coupling_tolerance_cm:neighbors[partner] = value
            else:neighbors[partner] = neighbors.get(partner, 0) + value
    if mixing_threshold is None or not neighbors:return neighbors
    states = tuple(neighbors)
    gaps = abs(reference.energy_values(states) - reference.energy_values((state,))[0])
    return {n:neighbors[n] for n,gap in zip(states,gaps)
            if abs(neighbors[n]) > coupling_tolerance_cm and
            (gap <= max(coupling_tolerance_cm, 1e-8) or abs(neighbors[n]) >= mixing_threshold*gap)}


class DeferredPropertyTransformations(Mapping):
    """Exact coefficient transformations evaluated only when requested.

    Physical wave-map continuation evaluates every property with its common
    isometry; constructing unused coefficient forms would duplicate that work.
    Accessing a property here evaluates the unchanged graded BCH formulas.
    """
    def __init__(self,properties,s1,s2,*,increment=None):
        self._bare=MappingProxyType(dict(properties));self._s1=s1;self._s2=s2
        self._ready={};self._increment=increment

    def __iter__(self):return iter(self._bare)
    def __len__(self):return len(self._bare)
    def __getitem__(self,name):
        if name not in self._bare:raise KeyError(name)
        if name not in self._ready:
            if self._increment is None:
                self._ready[name]=_forward(self._bare[name],self._s1,self._s2)
            else:
                previous,old_s1,ds1,ds2=self._increment
                old=previous[name];bare=self._bare[name]
                d1=bare.zero.commutator(ds1)
                d2=(bare.zero.commutator(ds2)
                    +.5*(old.first+bare.first).commutator(ds1)
                    +.5*d1.commutator(old_s1)+.5*d1.commutator(ds1))
                self._ready[name]=GradedBosonOperator(old.zero,old.first+d1,old.second+d2)
        return self._ready[name]

    @property
    def materialized_names(self):return frozenset(self._ready)


@dataclass(frozen=True)
class AlgebraicVP2TDReference:
    """Reusable coefficient-level normal form on the complete oscillator basis.

    ``resonance_window_cm`` classifies harmonic frequency combinations, not
    individual matrix elements. Selected spaces must contain complete
    connected components of the retained first- and second-order operators.
    A finite occupation cutoff does NOT truncate the algebraic virtual space.
    """
    frequencies_cm: tuple[float, ...]
    bare: GradedBosonOperator
    transformed: GradedBosonOperator
    generator_first: BosonPolynomial
    generator_second: BosonPolynomial
    properties: Mapping[str, GradedBosonOperator]
    resonance_window_cm: float
    preparation_seconds: float
    bare_properties: Mapping[str, GradedBosonOperator]
    regularization_cm: float = 0.

    @property
    def partition_name(self):
        return "harmonic-regularized-bch-fixed" if self.regularization_cm else "harmonic-vpt2-fixed"

    @property
    def state_dimension(self):return len(self.frequencies_cm)

    def energy_values(self,states):
        if not states:return np.empty(0)
        return (np.asarray(states,dtype=float)+.5)@np.asarray(self.frequencies_cm)

    @cached_property
    def partition_signature(self) -> str:
        import hashlib
        payload = (self.frequencies_cm, self.resonance_window_cm,
                   tuple(tuple(sorted(p.coefficients.items())) for p in self.bare.components),
                   tuple((name, tuple(tuple(sorted(p.coefficients.items())) for p in grades.components))
                         for name, grades in sorted(self.bare_properties.items())))
        if self.regularization_cm:
            payload += (("liouvillian-regularization-cm", self.regularization_cm),)
        return hashlib.sha256(repr(payload).encode()).hexdigest()

    @cached_property
    def retained_resonance_operators(self):
        operators = (self.transformed.first, self.transformed.second)
        if not self.regularization_cm:
            return operators
        # Smooth residual couplings are not mandatory resonant partners.
        # Filter once per coefficient reference, rather than once per promotion.
        w = np.asarray(self.frequencies_cm)
        return tuple(BosonPolynomial(self.state_dimension, {key: value
            for key, value in op.coefficients.items()
            if abs(np.dot(w, np.subtract(*key))) <= self.resonance_window_cm})
            for op in operators)

    def resonance_closure(self, states: Iterable[State], *, max_states: int = 10000, allowed_states=None, coupling_tolerance_cm=0., mixing_threshold=None) -> tuple[State, ...]:
        size = len(self.frequencies_cm)
        initial = tuple(dict.fromkeys(_state(n, size) for n in states))
        if not initial or len(initial) > max_states:
            raise ValueError("a nonempty selected space within max_states is required")
        allowed = None if allowed_states is None else frozenset(_state(n, size) for n in allowed_states)
        if allowed is not None and not set(initial) <= allowed:
            raise ValueError("initial states must belong to the finite resonance domain")
        seen = set(initial)
        ordered = list(initial)
        pos = 0
        closure_operators = self.retained_resonance_operators
        while pos < len(ordered):
            n = ordered[pos]
            for partner in _retained_neighbors(self, closure_operators, n, coupling_tolerance_cm, mixing_threshold):
                if partner not in seen and (allowed is None or partner in allowed):
                    if len(ordered) == max_states:
                        raise ValueError("resonance closure exceeds max_states; revise the window or enlarge the limit")
                    seen.add(partner)
                    ordered.append(partner)
            pos += 1
        return tuple(ordered)


def algebraic_vp2td_reference(
    frequencies_cm: Iterable[float], first: BosonPolynomial, second: BosonPolynomial, *,
    properties: Mapping[str, GradedBosonOperator] | None = None,
    resonance_window_cm: float = 1e-8,
    regularization_cm: float = 0.,
    defer_properties: bool = False,
    compact_preparation: bool = True,
    diagonal_resonance_window_cm: float | None = None,
    resonance_mixing_threshold: float | None = None,
    resonance_occupation_bound: int = 3,
) -> AlgebraicVP2TDReference:
    """Eliminate nonresonant monomials algebraically through VPT order two.

    H1 contains cubic/first-metric terms; H2 quartic/second-metric/geometric
    terms. H1-H2 and H2-H2 contractions never enter external second order.
    An explicit diagonal_resonance_window_cm keeps isolated-mode contacts
    analytic even when a broad intermode polyad window exceeds a soft frequency.
    An optional resonance_mixing_threshold screens near-window contacts using
    a ladder-amplitude bound at resonance_occupation_bound; rejected contacts
    remain in the analytic generator. Defaults preserve the original partition.
    Coefficients are prepared once, independently of subsequent P growth.
    The denominators remain those of the supplied harmonic reference.
    A positive regularization_cm uses Delta/(Delta**2+eta**2) for both
    generators and retains the full BCH residual in every operator grade.
    Its scale is fixed during promotion, and is never inferred from reference
    VCI results. Zero recovers the original unregularized coefficients.
    With defer_properties=True, coefficient property forms are built exactly
    on first access. Wave-map physical continuation uses bare properties in
    the common isometry and needs no duplicate coefficient transformation.
    preparation_seconds then excludes transformations not yet requested.
    compact_preparation=True keeps low-degree normal monomials in compiled
    arrays throughout preparation. Ordinary occupation keys materialize on
    demand; unsupported degrees/mode counts retain the general path.
    """
    started = perf_counter()
    if not isinstance(defer_properties,bool):raise ValueError('defer_properties must be boolean')
    if not isinstance(compact_preparation,bool):raise ValueError('compact_preparation must be boolean')
    frequencies = np.asarray(tuple(frequencies_cm), dtype=float)
    nmodes = len(frequencies)
    if frequencies.ndim != 1 or nmodes < 1 or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0):
        raise ValueError("positive finite harmonic frequencies are required")
    if first.nmodes != nmodes or second.nmodes != nmodes:
        raise ValueError("force-field mode dimensions differ from frequencies")
    if not np.isfinite(resonance_window_cm) or resonance_window_cm < 0:
        raise ValueError("resonance window must be finite and nonnegative")
    if not np.isfinite(regularization_cm) or regularization_cm < 0:
        raise ValueError("regularization must be finite and nonnegative")
    if diagonal_resonance_window_cm is not None and (not np.isfinite(diagonal_resonance_window_cm) or diagonal_resonance_window_cm<0):
        raise ValueError('diagonal resonance window must be finite and nonnegative')
    if resonance_mixing_threshold is not None and (not np.isfinite(resonance_mixing_threshold)or resonance_mixing_threshold<=0):
        raise ValueError('Resonance mixing threshold must be finite and positive')
    if isinstance(resonance_occupation_bound,bool)or not isinstance(resonance_occupation_bound,int)or resonance_occupation_bound<0:
        raise ValueError('Nonnegative integer occupation bound required')
    zeros = (0,) * nmodes
    terms: dict[Monomial, complex] = {(zeros, zeros): 0.5 * float(np.sum(frequencies))}
    for i, frequency in enumerate(frequencies):
        unit = tuple(int(k == i) for k in range(nmodes))
        terms[(unit, unit)] = frequency
    h0 = BosonPolynomial(nmodes, terms)
    bare = GradedBosonOperator(h0, first, second)
    from importlib.util import find_spec
    if (compact_preparation and diagonal_resonance_window_cm is None and resonance_mixing_threshold is None and nmodes<=63 and first._maximum_degree<=3 and second._maximum_degree<=4
            and find_spec(__package__+'.compact_reference') is not None):
        from .compact_reference import compact_generators
        r1,s1,r2,s2=compact_generators(first,second,frequencies,resonance_window_cm,regularization_cm)
    else:
        r1, s1 = _split_liouvillian(first, frequencies, resonance_window_cm, regularization_cm,diagonal_resonance_window_cm,resonance_mixing_threshold,resonance_occupation_bound)
        # K2 = H2 + [R1,S1] + 1/2 [H1-R1,S1]. Only H1 enters twice.
        k2 = second + r1.commutator(s1) + 0.5 * (first - r1).commutator(s1)
        r2, s2 = _split_liouvillian(k2, frequencies, resonance_window_cm, regularization_cm,diagonal_resonance_window_cm,resonance_mixing_threshold,resonance_occupation_bound)
    s1._assert_adjoint(-1)
    s2._assert_adjoint(-1)
    transformed = GradedBosonOperator(h0, r1, r2)
    transformed_properties = {}
    for name, operator in (properties or {}).items():
        if not name or operator.zero.nmodes != nmodes:
            raise ValueError("property names and dimensions must be valid")
        if not defer_properties:transformed_properties[name] = _forward(operator, s1, s2)
    property_map=(DeferredPropertyTransformations(properties or {},s1,s2)
                  if defer_properties else MappingProxyType(transformed_properties))
    return AlgebraicVP2TDReference(tuple(float(w) for w in frequencies), bare, transformed,
                                 s1, s2, property_map, float(resonance_window_cm),
                                 perf_counter() - started, MappingProxyType(dict(properties or {})), float(regularization_cm))


def _comm(left, right):
    return left @ right - right @ left


def _reverse(components, a1, a2):
    b0, b1, b2 = components
    c10 = _comm(a1, b0)
    return (b0, b1 + c10, b2 + _comm(a1, b1) + _comm(a2, b0) + 0.5 * _comm(a1, c10))


def protect_diagonal_stretches(reference, stretch_modes):
    """Keep pure one-stretch contact transformations outside every promotion.

    ``stretch_modes`` indexes harmonic SAM factors (not the leading finite
    LAM state). The complete saved normal form and its X coefficients remain
    unchanged. Only the generators available for internal cancellation are
    restricted. The partially dressed reference frame and every property
    are obtained with the existing inverse graded BCH transformation, once.
    No virtual-state sums or perturbative denominators are recomputed.

    Matrix coefficients are separated into their identity and traceless LAM
    parts. Only the identity part of a one-stretch generator is protected;
    LAM-dependent fluctuations remain promotable. This also handles a pure
    diagonal and a mixed coupling sharing the same normally ordered key.
    """
    from dataclasses import replace
    modes = tuple(sorted(set(stretch_modes)))
    size = len(reference.frequencies_cm)
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
           or not 0 <= i < size for i in modes):
        raise ValueError('protected stretches must be valid harmonic SAM indices')
    previous = tuple(getattr(reference, 'protected_stretch_modes', ()))
    if previous:
        if not set(previous).issubset(modes):
            raise ValueError('stretch protection is fixed; reuse the original reference to change it')
        if modes == previous and getattr(reference, 'diagonal_protection_version', None) == 'identity-split-bch.v1':
            return reference
    if not modes:
        return reference
    started = perf_counter()
    def allowed(poly):
        coefficients = {}
        mixed = hasattr(poly, 'lam_dimension')
        factorized = hasattr(poly, 'finite_dimensions')
        for key, value in poly.coefficients.items():
            if len(key) not in (2,3) or (len(key)==3 and not factorized):
                raise ValueError('stretch protection requires scalar or mixed SAM/LAM coefficients')
            a, b = key[:2]
            support = tuple(i for i, (na, nb) in enumerate(zip(a, b)) if na or nb)
            pure = len(support) == 1 and support[0] in modes
            if pure and (mixed or factorized):
                # Checking only whether the entire matrix is proportional
                # to I would miss a pure diagonal merged with a LAM coupling.
                dimension=value.shape[0]
                remainder = value - np.trace(value)/dimension * np.eye(dimension)
                if np.any(remainder):
                    coefficients[key] = remainder
                continue
            if not pure:
                coefficients[key] = value
        if factorized:
            return type(poly)(poly.sam_modes,poly.finite_dimensions,coefficients)
        return (type(poly)(poly.sam_modes, poly.lam_dimension, coefficients) if mixed
                else BosonPolynomial(poly.nmodes, coefficients))
    s1 = allowed(reference.generator_first)
    s2 = allowed(reference.generator_second)
    s1._assert_adjoint(-1); s2._assert_adjoint(-1)
    # Compose the protected contact with the existing physical input. This
    # equals inverse-transforming the complete normal form with s1/s2, but
    # avoids expanding and cancelling the large mixed second-order operator.
    # The half-commutator is required by the BCH composition at grade two.
    d1 = reference.generator_first - s1
    d2 = reference.generator_second - s2 + .5 * reference.generator_first.commutator(d1)
    bare = _forward(reference.bare, d1, d2)
    properties = MappingProxyType({name: _forward(op, d1, d2)
                                  for name, op in reference.bare_properties.items()})
    protected = replace(reference, bare=bare, generator_first=s1,
                        generator_second=s2, bare_properties=properties,
                        preparation_seconds=reference.preparation_seconds + perf_counter() - started)
    object.__setattr__(protected, 'protected_stretch_modes', modes)
    object.__setattr__(protected, 'diagonal_protection_version', 'identity-split-bch.v1')
    return protected


class SelectedPropertyActions(Mapping):
    """Existing inverse contact transformation applied to requested vectors.

    Full graded matrices remain available lazily through the Mapping API.
    Target moments reuse reverse_actions, avoiding unused N-by-N property
    commutators. This is an exact change of evaluation order.
    """
    def __init__(self,projected,a1,a2):
        self.projected=projected;self.a1=sparse.csr_matrix(a1);self.a2=sparse.csr_matrix(a2);self._ready={}

    def __iter__(self):return iter(self.projected)
    def __len__(self):return len(self.projected)
    def __getitem__(self,name):
        if name not in self._ready:
            self._ready[name]=tuple(sparse.csr_matrix(p)for p in _reverse(self.projected[name],self.a1,self.a2))
        return self._ready[name]

    def transition(self,name,left,right):
        from .targeted_algebraic import reverse_actions
        components=self.projected[name]
        if left.shape[1]<=right.shape[1]:
            acted=sum(reverse_actions(tuple(p.getH()for p in components),self.a1,self.a2,left))
            return acted.conj().T@right
        return left.conj().T@sum(reverse_actions(components,self.a1,self.a2,right))


@dataclass(frozen=True)
class AlgebraicSelectedResult:
    states: tuple[State, ...]
    energies_cm: np.ndarray
    vectors: np.ndarray
    hamiltonian_grades: tuple[sparse.csr_matrix, ...]
    property_grades: Mapping[str, tuple[sparse.csr_matrix, ...]]
    diagnostics: Mapping[str, object]
    property_vectors: np.ndarray | None = None

    def transition_moments(self, name: str, *, bra_roots=None, ket_roots=None) -> np.ndarray:
        """Complete order-two amplitude between eigenvectors of dressed H."""
        vectors = self.vectors if self.property_vectors is None else self.property_vectors
        left=vectors if bra_roots is None else vectors[:,tuple(bra_roots)]
        right=vectors if ket_roots is None else vectors[:,tuple(ket_roots)]
        if isinstance(self.property_grades,SelectedPropertyActions):return self.property_grades.transition(name,left,right)
        operator = sum(self.property_grades[name][1:], self.property_grades[name][0])
        if left.shape[1]<=right.shape[1]:
            return (operator.getH()@left).conj().T@right
        return left.conj().T@(operator@right)

    def inelastic_strength_sum(self,name,initial_root=0):
        """Sum over the selected eigenbasis without computing its other roots."""
        vector=self.vectors[:,[initial_root]]
        if isinstance(self.property_grades,SelectedPropertyActions):
            from .targeted_algebraic import reverse_actions
            p=self.property_grades
            image=sum(reverse_actions(p.projected[name],p.a1,p.a2,vector))
        else:image=sum(self.property_grades[name][1:],self.property_grades[name][0])@vector
        return float(max(0.,np.linalg.norm(image)**2-abs((vector.conj().T@image)[0,0])**2))


class PDVCI:
    """Selected-space continuation reusing an algebraic VP2TD reference.

    Initialize with the target products plus the VP2TD polyads. ``promote``
    adds products and their retained resonant partners transactionally.
    ``solve`` reuses the coefficient-level normal form and its fixed
    denominators. A finite reference domain adds sparse cached boundary
    counterterms. Target-root contraction retains selected-complement paths.
    With ``promoted_contact_pairs``, product membership and promotion are
    separate. An empty list preserves the saved perturbative polyads. Each
    pair enables a single Hermitian interaction and its inverse contact in
    both saved generators; all other generator entries remain inactive in
    the selected update. This option uses the assembled solver.
    This harmonic-reference backend is separate from the general numerical
    residual-coupling driver and its archived finite-domain benchmarks.
    """

    def __init__(self, reference: AlgebraicVP2TDReference, initial_states: Iterable[State], *,
                 max_states: int = 10000, evaluation: str = "algebraic",
                 maximum_sos_elements: int = 5_000_000,
                 finite_domain: Iterable[State] | None = None,
                 incremental_cache_bytes: int = 0, recycle_subspace: bool = True,
                 configuration_symmetry=None, protected_stretch_modes=(), resonance_domain=None,resonance_coupling_tolerance_cm=0.,fixed_normal_form_states=(),resonance_membership_threshold=None,resonance_expansion="recursive",resonance_seed_states=None,
                 promoted_contact_pairs=None):
        if isinstance(max_states, bool) or not isinstance(max_states, int) or max_states < 1:
            raise ValueError("max_states must be a positive integer")
        if evaluation not in {"algebraic", "sum_over_states"}:
            raise ValueError("evaluation must be algebraic or sum_over_states")
        if isinstance(maximum_sos_elements, bool) or not isinstance(maximum_sos_elements, int) or maximum_sos_elements < 1:
            raise ValueError("maximum_sos_elements must be a positive integer")
        reference = protect_diagonal_stretches(reference, protected_stretch_modes) if protected_stretch_modes else reference
        if (getattr(reference, 'protected_stretch_modes', ())
                and getattr(reference, 'diagonal_protection_version', None) != 'identity-split-bch.v1'):
            raise ValueError('Upgrade saved stretch protection explicitly before selected-space continuation')
        fixed=tuple(sorted({_state(n,reference.state_dimension)for n in fixed_normal_form_states}))
        if fixed and (evaluation!='algebraic' or finite_domain is not None):
            raise ValueError('Fixed normal-form states require the algebraic infinite reference')
        for state in fixed:
            for poly in reference.transformed.components[1:]:
                cache=poly.__dict__.get('_fixed_reference_state_columns')
                if cache is None:cache={};object.__setattr__(poly,'_fixed_reference_state_columns',cache)
                if state not in cache:cache[state]=poly.connected_column(state)
                if any(abs(value)>1e-8 for other,value in cache[state].items()if other!=state):
                    raise ValueError('A coupled normal-form state must be treated in its reference polyad')
        self.fixed_normal_form_states=fixed
        self.reference = reference
        self.evaluation = evaluation
        self.maximum_sos_elements = maximum_sos_elements
        self.max_states = max_states
        if not np.isfinite(resonance_coupling_tolerance_cm) or resonance_coupling_tolerance_cm<0:raise ValueError("Resonance numerical tolerance must be finite and nonnegative")
        self.resonance_coupling_tolerance_cm=float(resonance_coupling_tolerance_cm)
        if resonance_membership_threshold is not None and (not np.isfinite(resonance_membership_threshold) or resonance_membership_threshold <= 0):
            raise ValueError('Resonance membership threshold must be positive and finite')
        self.resonance_membership_threshold=resonance_membership_threshold
        if resonance_expansion not in ('recursive','targeted'):
            raise ValueError('Resonance expansion must be recursive or targeted')
        self.resonance_expansion=resonance_expansion
        self.resonance_seed_states=(None if resonance_seed_states is None else
            tuple(_state(n,reference.state_dimension) for n in resonance_seed_states))
        self.configuration_symmetry=configuration_symmetry
        # This bounds only resonance membership, never the virtual dressing.
        self.resonance_domain = (None if resonance_domain is None else
            frozenset(_state(n,reference.state_dimension) for n in resonance_domain))
        self.finite_domain = (None if finite_domain is None else
                              frozenset(_state(n,reference.state_dimension) for n in finite_domain))
        self.states = self._close_states(initial_states, seed=True)
        if configuration_symmetry is not None:self.states=self._complete_symmetry(self.states)
        self.promoted_contact_pairs = None
        if promoted_contact_pairs is not None:
            if evaluation != "algebraic" or finite_domain is not None or configuration_symmetry is not None:
                raise ValueError('Explicit contacts require algebraic promotion on an unprojected reference')
            contacts = set()
            selected = set(self.states)
            for a, b in promoted_contact_pairs:
                left, right = (_state(n, reference.state_dimension) for n in (a, b))
                if left == right or left not in selected or right not in selected:
                    raise ValueError('A promoted contact must connect two distinct selected products')
                if left in fixed or right in fixed:
                    raise ValueError('A promoted contact cannot touch a fixed normal-form state')
                contacts.add(tuple(sorted((left, right))))
            self.promoted_contact_pairs = tuple(sorted(contacts))
        if self.finite_domain is not None and not set(self.states) <= self.finite_domain:
            raise ValueError("finite domain must contain the selected resonance closure")
        from .column_cache import ColumnCache
        self._column_cache = ColumnCache()
        self._connected_neighbor_cache = None
        self._compiled_projectors = {}
        self._projection_cache = {}
        self._projection_states = self.states
        if not isinstance(recycle_subspace,bool):raise ValueError('recycle_subspace must be boolean')
        from .recycled_roots import RecycledRoots
        self.recycle_subspace=recycle_subspace
        self._recycled_roots=RecycledRoots()
        if isinstance(incremental_cache_bytes,bool) or not isinstance(incremental_cache_bytes,int) or incremental_cache_bytes<0:
            raise ValueError('incremental_cache_bytes must be a nonnegative integer')
        if incremental_cache_bytes and self.finite_domain is None:
            raise ValueError('incremental projections require a fixed finite domain')
        self._finite_projection_cache=None
        if incremental_cache_bytes:
            from .incremental_projection import FiniteProjectionCache
            self._finite_projection_cache=FiniteProjectionCache(reference,self.finite_domain,maximum_bytes=incremental_cache_bytes,
                minimum_terms=32 if len(self.finite_domain)>10000 else 0)

    def _close_states(self, states, *, seed=False):
        if self.resonance_expansion == 'recursive':
            return self.reference.resonance_closure(states, max_states=self.max_states,
                allowed_states=self.resonance_domain, coupling_tolerance_cm=self.resonance_coupling_tolerance_cm,
                mixing_threshold=self.resonance_membership_threshold)
        ordered = list(dict.fromkeys(_state(n,self.reference.state_dimension) for n in states))
        if not ordered or self.resonance_domain is not None and not set(ordered)<=self.resonance_domain:
            raise ValueError('Targeted states must belong to the declared candidate domain')
        if seed:
            operators=getattr(self.reference,'retained_resonance_operators',None)
            if operators is None:operators=getattr(self.reference,'_retained_closure_operators',
                (self.reference.transformed.first,self.reference.transformed.second))
            direct=set()
            anchors=ordered if self.resonance_seed_states is None else self.resonance_seed_states
            if not set(anchors)<=set(ordered):raise ValueError('Resonance anchors must belong to the selected seed')
            for n in anchors:
                direct.update(_retained_neighbors(self.reference,operators,n,
                    self.resonance_coupling_tolerance_cm,self.resonance_membership_threshold))
            if self.resonance_domain is not None:direct.intersection_update(self.resonance_domain)
            ordered.extend(sorted(direct-set(ordered)))
        if len(ordered)>self.max_states:
            raise ValueError('Targeted selected space exceeds its resource budget')
        return tuple(ordered)

    @cached_property
    def partition_signature(self) -> str:
        """Identify harmonic coefficients and the optional finite domain."""
        if self.finite_domain is None and not self.fixed_normal_form_states and self.promoted_contact_pairs is None:
            return self.reference.partition_signature
        import hashlib
        digest = hashlib.sha256(self.reference.partition_signature.encode())
        if self.fixed_normal_form_states:
            digest.update(repr(self.fixed_normal_form_states).encode())
        if self.promoted_contact_pairs is not None:
            digest.update(repr(self.promoted_contact_pairs).encode())
        ordered = sorted(self.finite_domain or ())
        for start in range(0,len(ordered),4096):
            digest.update(np.asarray(ordered[start:start+4096],dtype="<i8").tobytes())
        return digest.hexdigest()

    @classmethod
    def from_polyads(cls, reference: AlgebraicVP2TDReference, target_states: Iterable[State],
                     polyads: Iterable[Iterable[State]], *, max_states: int = 10000,
                     evaluation: str = "algebraic", maximum_sos_elements: int = 5_000_000,
                     finite_domain: Iterable[State] | None = None, configuration_symmetry=None):
        """Use connected VP2TD product-state polyads as the selected seed.

        Only membership is imported: equality to a separate GVPT2 calculation
        is not imposed. The reference supplies the reusable algebraic energy
        and property transformation for the same frequencies and mode order.
        """
        size = reference.state_dimension
        targets = tuple(dict.fromkeys(_state(n, size) for n in target_states))
        groups = [tuple(_state(n, size) for n in block) for block in polyads]
        selected = set(targets)
        changed = True
        while changed:
            changed = False
            for group in groups:
                if selected.intersection(group) and not selected.issuperset(group):
                    selected.update(group)
                    changed = True
        ordered = targets + tuple(sorted(selected - set(targets)))
        return cls(reference, ordered, max_states=max_states, evaluation=evaluation,
                   maximum_sos_elements=maximum_sos_elements,finite_domain=finite_domain,configuration_symmetry=configuration_symmetry)

    def promote(self, states: Iterable[State]) -> tuple[State, ...]:
        updated = self._close_states((*self.states, *states))
        if self.configuration_symmetry is not None:updated=self._complete_symmetry(updated)
        if self.finite_domain is not None and not set(updated) <= self.finite_domain:
            raise ValueError("finite domain must contain the selected resonance closure")
        previous = set(self.states)
        added = tuple(n for n in updated if n not in previous)
        self.states = updated
        return added

    def _complete_symmetry(self,states):
        while True:
            updated=self._close_states(self.configuration_symmetry.closure(states,max_states=self.max_states))
            if set(updated)==set(states):return updated
            states=updated

    def _project(self, polynomial: BosonPolynomial) -> sparse.csr_matrix:
        budget=getattr(self,'projected_operator_cache_bytes',0)
        if budget:
            from collections import OrderedDict
            if not hasattr(self,'_incremental_projected_cache'):
                self._incremental_projected_cache=OrderedDict();self._incremental_projected_bytes=0
            cache=self._incremental_projected_cache;key=id(polynomial);old=cache.pop(key,None)
            if old is not None:self._incremental_projected_bytes-=old[4]
            sign=None if old is None else old[3]
            if sign is None:
                for value in (1,-1):
                    try:polynomial._assert_adjoint(value);sign=value;break
                    except ValueError:pass
            if old is not None and old[1]==self.states:
                matrix=old[2]
            elif old is not None and self.states[:len(old[1])]==old[1]:
                previous=old[1];added=self.states[len(previous):]
                columns=self._project_rectangle(polynomial,self.states,added)
                cross=(sign*columns[:len(previous)].getH() if sign is not None else
                    self._project_rectangle(polynomial,added,previous))
                matrix=sparse.bmat([[old[2],columns[:len(previous)]],[cross,columns[len(previous):]]],format='csr')
            else:matrix=self._project_uncached(polynomial)
            size=matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes+len(self.states)*polynomial.nmodes*8
            while cache and self._incremental_projected_bytes+size>budget:
                _,discarded=cache.popitem(last=False);self._incremental_projected_bytes-=discarded[4]
            if size<=budget:
                cache[key]=(polynomial,self.states,matrix,sign,size);self._incremental_projected_bytes+=size
            return matrix
        # Retain raw projected operators for small fixed partitions, just as
        # an explicit-state evaluation retains its raw P/Q matrices. The
        # effective operators and internal counterterms are still recomputed.
        if self._projection_states != self.states:
            self._projection_cache.clear()
            self._projection_states = self.states
        if len(self.states)<=512:
            key=id(polynomial)
            cached=self._projection_cache.get(key)
            if cached is not None:return cached[1]
            matrix=self._project_uncached(polynomial)
            self._projection_cache[key]=(polynomial,matrix)
            return matrix
        return self._project_uncached(polynomial)

    def _project_rectangle(self,polynomial,rows,cols):
        if hasattr(polynomial,'rectangular_matrix'):return polynomial.rectangular_matrix(rows,cols).tocsr()
        from .boson_native import rectangular_normal_matrix
        matrix=rectangular_normal_matrix(polynomial,rows,cols)
        if matrix is not None:return matrix.tocsr()
        lookup={state:i for i,state in enumerate(rows)};ii=[];jj=[];values=[]
        for j,state in enumerate(cols):
            for target,value in self._column_cache.get_column(polynomial,state).items():
                if target in lookup:ii.append(lookup[target]);jj.append(j);values.append(value)
        return sparse.csr_matrix((values,(ii,jj)),shape=(len(rows),len(cols)))

    def _project_uncached(self, polynomial: BosonPolynomial) -> sparse.csr_matrix:
        if not isinstance(polynomial,BosonPolynomial):
            return polynomial.matrix(self.states).tocsr()
        if not polynomial.coefficients:
            return sparse.csr_matrix((len(self.states),len(self.states)),dtype=float)
        if len(polynomial.coefficients) * len(self.states) > 20000 or len(self.states)>=256:
            from .boson_native import rectangular_normal_matrix,prepare_normal_rows
            if getattr(self,'_native_row_states',None)!=self.states:
                self._native_row_index=prepare_normal_rows(self.states,polynomial.nmodes)
                self._native_row_states=self.states
            native=rectangular_normal_matrix(polynomial,self.states,self.states,row_index=self._native_row_index)
            if native is not None:return native
            from .boson_native import normal_product_operator, project_normal_operator
            dimensions = tuple(max(n[i] for n in self.states)+1 for i in range(polynomial.nmodes))
            cached = self._compiled_projectors.get(id(polynomial))
            if cached is None or cached[0] != dimensions:
                operator = normal_product_operator(polynomial, dimensions, self.reference.frequencies_cm)
                self._compiled_projectors[id(polynomial)] = (dimensions, operator)
            else:
                operator = cached[1]
            return project_normal_operator(operator, self.states)
        index = {n: i for i, n in enumerate(self.states)}
        rows, cols, values = [], [], []
        for j, n in enumerate(self.states):
            for partner, value in self._column_cache.get_column(polynomial,n).items():
                i = index.get(partner)
                if i is not None:
                    rows.append(i)
                    cols.append(j)
                    values.append(value)
        matrix=sparse.csr_matrix((values, (rows, cols)), shape=(len(self.states), len(self.states)), dtype=complex)
        return matrix.real if not np.any(matrix.data.imag) else matrix

    def solve(self, *, roots: int | None = None, evaluation: str | None = None,
              targeted: bool = False, guard_roots: int = 8,
              matrix_free: bool | str = 'auto', residual_tolerance_cm: float = 1e-7,
              maximum_subspace: int = 96,
              maximum_operator_bytes: int = 256*1024**2,
              compression_tolerance: float | None = None,
              compression_energy_budget_cm: float = 1e-5,
              energy_window_cm=None, window_settings=None, property_names=None,tracked_vectors=None) -> AlgebraicSelectedResult:
        """Solve and retain bounded timing feedback for later promotions.

        Grades, residual criteria and perturbative denominators are unchanged.
        Only successful compatible algebraic solves contribute cost feedback.
        """
        if self.promoted_contact_pairs is not None:
            if (targeted or matrix_free not in (False, 'auto') or energy_window_cm is not None
                    or compression_tolerance is not None or evaluation not in (None, 'algebraic')):
                raise ValueError('Explicit contact promotion requires the assembled algebraic solver')
            matrix_free = False
        if tracked_vectors is not None and (matrix_free is not False or targeted or energy_window_cm is not None or compression_tolerance is not None):
            raise ValueError('Tracked eigenvectors require the assembled fixed-partition solver')
        # A property subset changes requested outputs, never the complete
        # reference or either saved generator. It avoids unused intermediate
        # selected contractions during an energy-only selection step.
        if self.fixed_normal_form_states and (targeted or matrix_free is not False or energy_window_cm is not None or compression_tolerance is not None):
            raise ValueError('Fixed normal-form states currently use the assembled algebraic solver')
        if property_names is not None and not targeted:
            raise ValueError('property subsets require the targeted contraction')
        names = tuple(self.reference.properties) if property_names is None else tuple(property_names)
        if len(set(names)) != len(names) or any(name not in self.reference.properties for name in names):
            raise ValueError('requested property is absent from the saved reference')
        self._requested_property_names = names
        if energy_window_cm is not None:
            if (targeted or (evaluation or self.evaluation)!='algebraic'
                    or self.configuration_symmetry is not None or matrix_free is False):
                raise ValueError('window roots require uncontracted algebraic actions')
            from .matrix_free import solve_algebraic_actions
            return solve_algebraic_actions(self,roots or 12,tolerance=residual_tolerance_cm,
                maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes,
                compression_tolerance=compression_tolerance,
                compression_energy_budget_cm=compression_energy_budget_cm,
                energy_window_cm=energy_window_cm,window_settings=window_settings)
        if window_settings is not None:raise ValueError('window_settings require an energy window')
        if compression_tolerance is not None:
            if (targeted or (evaluation or self.evaluation)!='algebraic'
                    or self.configuration_symmetry is not None or matrix_free is False):
                raise ValueError('compression requires uncontracted algebraic actions without symmetry projection')
            if not isinstance(matrix_free,bool) and matrix_free not in ('auto','hybrid'):
                raise ValueError('matrix_free must be boolean, auto or hybrid')
            if (not np.isfinite(compression_energy_budget_cm) or compression_energy_budget_cm<=0
                    or not isinstance(maximum_operator_bytes,int) or isinstance(maximum_operator_bytes,bool)
                    or maximum_operator_bytes<1):
                raise ValueError('positive compression energy and memory budgets required')
            size=len(self.states)
            if roots is None:roots=size
            if isinstance(roots,bool) or not isinstance(roots,int) or not 1<=roots<=size:
                raise ValueError('roots must be between one and the selected dimension')
            from .matrix_free import solve_algebraic_actions
            return solve_algebraic_actions(self,roots,tolerance=residual_tolerance_cm,
                maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes,
                compression_tolerance=compression_tolerance,
                compression_energy_budget_cm=compression_energy_budget_cm)
        from .solver_policy import feedback_context,observe_solution
        eligible=(not targeted and (evaluation or self.evaluation)=='algebraic'
                  and self.configuration_symmetry is None)
        previous=getattr(self,'_active_cost_context',None)
        if eligible:self._active_cost_context=feedback_context(self,roots,maximum_subspace,residual_tolerance_cm,operator_family='direct' if matrix_free is True else 'hybrid',maximum_operator_bytes=maximum_operator_bytes)
        started=perf_counter()
        try:
            result=self._solve(roots=roots,evaluation=evaluation,targeted=targeted,guard_roots=guard_roots,
                matrix_free=matrix_free,residual_tolerance_cm=residual_tolerance_cm,
                maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes,tracked_vectors=tracked_vectors)
            if eligible and matrix_free!='auto':observe_solution(self,result,perf_counter()-started)
            return result
        finally:
            self._active_cost_context=previous

    def save_timing_profile(self,path):
        """Atomically save compatible observations for a later local restart."""
        from .timing_profiles import save_profile
        return save_profile(self,path)

    def load_timing_profile(self,path):
        """Restore cost observations only for this reference, machine and resources."""
        from .timing_profiles import load_profile
        return load_profile(self,path)

    def clear_timing_feedback(self):
        """Discard timing history after an externally changed runtime setup."""
        self._solver_cost_history=[]
        self._representation_cost_probes={}

    def _solve(self, *, roots: int | None = None, evaluation: str | None = None,
              targeted: bool = False, guard_roots: int = 8,
              matrix_free: bool | str = 'auto', residual_tolerance_cm: float = 1e-7,
              maximum_subspace: int = 96,
              maximum_operator_bytes: int = 256*1024**2,tracked_vectors=None) -> AlgebraicSelectedResult:
        """Diagonalize the selected effective Hamiltonian, retaining grades.

        ``roots=None`` returns every selected root (dense diagonalization).
        A smaller root count uses a sparse solver for selected spaces >256.
        Properties are transformed with exactly the same finite-P rotation.
        ``targeted=True`` contracts onto requested bare selected roots plus
        ``guard_roots`` and includes all remaining selected-root paths in
        second-order properties. Returned operator grades then use that
        contracted basis; ``vectors`` still gives selected-product amplitudes.
        """
        evaluation = self.evaluation if evaluation is None else evaluation
        if evaluation not in {"algebraic", "sum_over_states"}:
            raise ValueError("evaluation must be algebraic or sum_over_states")
        size = len(self.states)
        if roots is None:
            roots = size
        if isinstance(roots, bool) or not isinstance(roots, int) or not 1 <= roots <= size:
            raise ValueError("roots must be between one and the selected dimension")
        if isinstance(maximum_operator_bytes,bool) or not isinstance(maximum_operator_bytes,int) or maximum_operator_bytes<1:
            raise ValueError('maximum_operator_bytes must be a positive integer')
        if not isinstance(matrix_free,bool) and matrix_free not in ('auto','hybrid'):raise ValueError('matrix_free must be boolean, auto or hybrid')
        if matrix_free=='auto':
            from dataclasses import replace
            from .solver_policy import choose_representation
            choice=choose_representation(self,roots,evaluation=evaluation,targeted=targeted,
                maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes)
            result=self.solve(roots=roots,evaluation=evaluation,targeted=targeted,guard_roots=guard_roots,
                matrix_free='hybrid' if choice.representation=='actions' else False,residual_tolerance_cm=residual_tolerance_cm,
                maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes)
            return replace(result,diagnostics=MappingProxyType({**result.diagnostics,'automatic_solver_choice':choice.diagnostics()}))
        if matrix_free:
            if targeted or evaluation!='algebraic' or self.configuration_symmetry is not None:raise ValueError('matrix-free actions require untargeted algebraic evaluation without symmetry projection')
            from .matrix_free import solve_algebraic_actions
            return solve_algebraic_actions(self,roots,tolerance=residual_tolerance_cm,maximum_subspace=maximum_subspace,maximum_operator_bytes=maximum_operator_bytes,hybrid=matrix_free=='hybrid')
        if targeted and self.configuration_symmetry is not None:raise ValueError('configuration symmetry uses the complete selected-space eigensolver')
        if targeted and evaluation == "algebraic":
            if isinstance(guard_roots,bool) or not isinstance(guard_roots,int) or guard_roots<0:
                raise ValueError("guard_roots must be a nonnegative integer")
            from .targeted_algebraic import contract_targets
            started=perf_counter()
            values,vectors,h,properties,pvectors,extra,residual=contract_targets(
                self,None,None,roots,guard_roots,algebraic_actions=True)
            elapsed=perf_counter()-started
            update=extra['algebraic_hamiltonian_actions_seconds']+extra['algebraic_property_actions_seconds']
            diagnostics=MappingProxyType(dict(
                backend=evaluation,reference_partition=getattr(self.reference,'partition_name','harmonic-vpt2-fixed'),
                partition_signature=self.partition_signature,
                coefficient_reference_signature=self.reference.partition_signature,
                protected_stretch_modes=tuple(getattr(self.reference, 'protected_stretch_modes', ())),
                perturbative_grades=(0,1,2),regularization_cm=getattr(self.reference,"regularization_cm",0.),external_state_sums=0,bulk_external_state_sums=0,
                global_external_domain_built=False,reference_builds=1,selected_dimension=size,
                reference_preparation_seconds=self.reference.preparation_seconds,
                selected_matrix_update_seconds=update,
                algebraic_bulk_update_seconds=update if self.finite_domain is None else None,
                finite_boundary_control_seconds=update if self.finite_domain is not None else 0.,
                selected_diagonalization_seconds=elapsed-update,
                virtual_space=('complete harmonic oscillator space' if self.finite_domain is None else 'finite common reference domain'),
                finite_domain_dimension=None if self.finite_domain is None else len(self.finite_domain),
                boundary_intermediate_states=0,denominators='fixed harmonic; explicit grades zero, one, two',
                max_eigenpair_residual_cm=residual,targeted_contraction=True,
                operator_basis='bare selected target roots',eigenpair_residual_domain='target-contracted Hamiltonian',
                hermiticity_residual_cm=float(max(np.max(abs((p-p.getH()).data),initial=0) for p in h)),
                cached_polynomial_columns=len(self._column_cache),internal_matrix_representation='sparse actions',
                **extra))
            return AlgebraicSelectedResult(self.states,values,vectors,h,MappingProxyType(properties),diagnostics,pvectors)
        update_started = perf_counter()
        external_count = 0
        full_finite_domain = self.finite_domain is not None and set(self.states) == self.finite_domain
        if evaluation == "algebraic" and full_finite_domain:
            # Q is empty: cancel the external dressing identically, before
            # evaluating a normal form or any boundary paths.
            h = tuple(self._project(p) for p in self.reference.bare.components)
            properties = {name:tuple(self._project(p) for p in grades.components)
                          for name,grades in self.reference.bare_properties.items()}
            dense_internal = False
        elif evaluation == "algebraic" and self.finite_domain is not None and getattr(self.reference, "regularization_cm", 0.):
            from .finite_matrix_free import FiniteDressedActions
            actions = FiniteDressedActions(self, maximum_bytes=maximum_operator_bytes)
            blocks = [[], [], []]
            prop_blocks = {name: [[], [], []] for name in self.reference.bare_properties}
            for start in range(0, size, 32):
                stop = min(start + 32, size)
                v = np.zeros((size, stop-start))
                v[np.arange(start, stop), np.arange(stop-start)] = 1.
                for grade, block in enumerate(actions.hamiltonian_grades(v)):
                    blocks[grade].append(sparse.csr_matrix(block))
                for name in prop_blocks:
                    for grade, block in enumerate(actions.property_grades(name, v)):
                        prop_blocks[name][grade].append(sparse.csr_matrix(block))
            h = tuple(sparse.hstack(b, format="csr") for b in blocks)
            properties = {name: tuple(sparse.hstack(b, format="csr") for b in grades)
                          for name, grades in prop_blocks.items()}
            dense_internal = False
        elif evaluation == "sum_over_states":
            from .aligned_sos import evaluate_explicit_sums
            h, properties, external_count = evaluate_explicit_sums(
                self.reference, self.states, maximum_elements=self.maximum_sos_elements,
                finite_domain=self.finite_domain)
            dense_internal = True
        else:
            if self.promoted_contact_pairs == ():
                # No inverse contacts: retain the archived perturbative H and
                # property matrices verbatim, including the reference polyads.
                a1 = a2 = sparse.csr_matrix((size, size), dtype=complex)
            else:
                a1 = self._project(self.reference.generator_first)
                a2 = self._project(self.reference.generator_second)
                if self.promoted_contact_pairs is not None:
                    positions = {state: i for i, state in enumerate(self.states)}
                    indices = [(positions[a], positions[b]) for a,b in self.promoted_contact_pairs]
                    indices += [(j,i) for i,j in indices]
                    rows, cols = zip(*indices)
                    mask = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(size,size))
                    a1, a2 = a1.multiply(mask).tocsr(), a2.multiply(mask).tocsr()
            if self.fixed_normal_form_states:
                # These complete-reference eigenstates are not promoted.
                # Apply the same block contact to H and every property.
                mask=np.array([state not in self.fixed_normal_form_states for state in self.states],float)
                contact=sparse.diags(mask);a1=contact@a1@contact;a2=contact@a2@contact
            # Dense finite-P commutators avoid sparse-allocation overhead for
            # small polyads. Larger spaces keep sparse internal operations.
            dense_internal = size <= 128
            if dense_internal:
                a1, a2 = a1.toarray(), a2.toarray()
            def transformed_components(operator):
                projected = tuple(self._project(p) for p in operator.components)
                if dense_internal:
                    projected = tuple(p.toarray() for p in projected)
                return tuple(sparse.csr_matrix(p) for p in _reverse(projected, a1, a2))
            h = transformed_components(self.reference.transformed)
            properties = SelectedPropertyActions({name:tuple(self._project(p)for p in operator.components)
                for name,operator in self.reference.properties.items()},a1,a2)
        bulk_seconds = perf_counter() - update_started
        boundary_started = perf_counter()
        boundary_count = 0
        if evaluation == "algebraic" and self.finite_domain is not None and not full_finite_domain and not getattr(self.reference, "regularization_cm", 0.):
            from .finite_boundary import finite_boundary_correction
            h, properties, boundary_count = finite_boundary_correction(
                self.reference,self.states,self.finite_domain,h,properties,self._column_cache)
        boundary_seconds = perf_counter() - boundary_started
        total = sum(h[1:], h[0]).tocsr()
        error = total - total.getH()
        max_error = float(np.max(np.abs(error.data), initial=0))
        scale = float(np.max(np.abs(total.data), initial=1))
        if max_error > 1e-9 * max(1, scale):
            raise ArithmeticError("effective Hamiltonian lost Hermiticity")
        total = 0.5 * (total + total.getH())
        update_seconds = perf_counter() - update_started
        diagonalization_started = perf_counter()
        property_vectors = None
        target_diagnostics = {}
        if targeted:
            if isinstance(guard_roots,bool) or not isinstance(guard_roots,int) or guard_roots<0:
                raise ValueError("guard_roots must be a nonnegative integer")
            from .targeted_algebraic import contract_targets
            values,vectors,h,properties,property_vectors,target_diagnostics,target_residual = contract_targets(
                self,h,properties,roots,guard_roots)
        elif tracked_vectors is not None:
            if np.asarray(tracked_vectors).shape!=(size,roots):raise ValueError('One starting vector per requested eigenpair required')
            values,vectors,tracked_info=self._recycled_roots.solve_tracked(total,self.states,tracked_vectors,
                signature=self.partition_signature,tolerance=residual_tolerance_cm,maximum_actions=maximum_subspace)
            target_diagnostics.update(tracked_info)
        elif self.configuration_symmetry is not None:
            values,vectors,symmetry_info=self.configuration_symmetry.eigh(total,self.states,roots)
            target_diagnostics.update(symmetry_info)
        else:
            values,vectors,recycle_info=self._recycled_roots.solve(total,self.states,roots,
                signature=self.partition_signature,enabled=self.recycle_subspace)
            target_diagnostics.update(recycle_info)
        diagonalization_seconds = perf_counter() - diagonalization_started
        residual = total @ vectors - vectors * values if not targeted else None
        diagnostics = MappingProxyType({
            "backend": evaluation, "reference_partition": getattr(self.reference,"partition_name","harmonic-vpt2-fixed"),
            "partition_signature": self.partition_signature,
            "coefficient_reference_signature": self.reference.partition_signature,
            "protected_stretch_modes": tuple(getattr(self.reference, 'protected_stretch_modes', ())),
            "perturbative_grades": (0, 1, 2),
            "regularization_cm": getattr(self.reference,"regularization_cm",0.),
            "external_state_sums": external_count + boundary_count,
            "bulk_external_state_sums": external_count,
            "global_external_domain_built": evaluation == "sum_over_states",
            "reference_builds": 1, "selected_dimension": size,
            "explicit_promoted_contact_count": (None if self.promoted_contact_pairs is None
                                                 else len(self.promoted_contact_pairs)),
            "fixed_normal_form_states":self.fixed_normal_form_states,
            "resonance_membership_threshold":self.resonance_membership_threshold,
            "resonance_expansion":self.resonance_expansion,
            "resonance_coupling_tolerance_cm":self.resonance_coupling_tolerance_cm,
            "reference_preparation_seconds": self.reference.preparation_seconds,
            "selected_matrix_update_seconds": update_seconds,
            "algebraic_bulk_update_seconds": bulk_seconds if evaluation == "algebraic" else None,
            "finite_boundary_control_seconds": boundary_seconds,
            "selected_diagonalization_seconds": diagonalization_seconds,
            "virtual_space": ("complete harmonic oscillator space" if self.finite_domain is None
                              else "finite common reference domain"),
            "finite_domain_dimension": None if self.finite_domain is None else len(self.finite_domain),
            "boundary_intermediate_states": boundary_count,
            "denominators": "fixed harmonic; explicit grades zero, one, two",
            "max_eigenpair_residual_cm": (target_residual if targeted else float(np.max(np.linalg.norm(residual, axis=0)))),
            "targeted_contraction": targeted,
            "operator_basis": "bare selected target roots" if targeted else "selected products",
            "eigenpair_residual_domain": "target-contracted Hamiltonian" if targeted else "selected effective Hamiltonian",
            **target_diagnostics,
            "hermiticity_residual_cm": max_error,
            "cached_polynomial_columns": len(self._column_cache),
            "cached_column_estimated_bytes": self._column_cache.bytes,
            "cached_column_budget_bytes": self._column_cache.maximum_bytes,
            "projected_operator_cache_bytes_used": getattr(self,'_incremental_projected_bytes',0),
            "projected_operator_cache_budget_bytes": getattr(self,'projected_operator_cache_bytes',0),
            "property_counterterm_evaluation": "requested-vector actions" if isinstance(properties,SelectedPropertyActions) else "matrices",
            "internal_matrix_representation": "dense" if dense_internal else "sparse",
        })
        property_catalog=properties if isinstance(properties,SelectedPropertyActions)else MappingProxyType(properties)
        return AlgebraicSelectedResult(self.states, values, vectors, h, property_catalog, diagnostics, property_vectors)

    def tensor_partition(self, dimensions, *, cutoff_squared=1e-20,
                         maximum_bytes=1024**3, checkpoint_directory=None, callback=None,
                         factorized=False,property_names=None,image_error_tolerance_cm=.001):
        """Export current P, graded H_eff and properties, reusing coefficients.

        Promotion invalidates the partition signature, not the cached raw
        coefficient tensors. The returned snapshot remains immutable in P.
        """
        from .tensor_dressed import TensorDressedExporter
        names=None if property_names is None else tuple(property_names)
        key=(tuple(dimensions),cutoff_squared,maximum_bytes,str(checkpoint_directory),names)
        if not hasattr(self,'_tensor_exporters'):self._tensor_exporters={}
        if key not in self._tensor_exporters:
            self._tensor_exporters[key]=TensorDressedExporter(self.reference,dimensions,
                cutoff_squared=cutoff_squared,maximum_bytes=maximum_bytes,
                checkpoint_directory=checkpoint_directory,callback=callback,property_names=names)
        self._tensor_exporters[key].callback=callback
        if factorized:return self._tensor_exporters[key].factorized(self,image_error_tolerance_cm=image_error_tolerance_cm)
        return self._tensor_exporters[key].update(self)

    def connected_candidates(self,*,energy_ceiling_cm=None,sam_occupation_limits=None) -> tuple[State, ...]:
        """Bare H1/H2 neighbors for an external selection policy, without Q.

        No H2-squared energy estimate is silently labeled second order.
        An energy or property selection policy can choose a batch from these
        products, then call ``promote``. All remaining algebraic virtual
        contributions stay present even when a product is not a candidate.
        """
        selected = set(self.states)
        limits=None if sam_occupation_limits is None else tuple(map(int,sam_occupation_limits))
        if limits is not None and (len(limits)!=len(self.reference.frequencies_cm)or any(n<0 for n in limits)):
            raise ValueError('SAM occupation limits must match the harmonic factors')
        if energy_ceiling_cm is not None and not np.isfinite(energy_ceiling_cm):raise ValueError('finite candidate ceiling required')
        descriptor=(energy_ceiling_cm,limits)
        bounds=None
        if descriptor!=(None,None)and hasattr(self.reference,'lam_energies_cm'):
            bounds=(limits,tuple(self.reference.frequencies_cm),tuple(self.reference.lam_energies_cm),energy_ceiling_cm)
        operators=(self.reference.bare.first,self.reference.bare.second)
        cache=self._connected_neighbor_cache
        if (cache is None or not all(a is b for a,b in zip(cache['operators'],operators))
                or cache.get('bounds')!=descriptor or not cache['visited'].issubset(selected)):
            cache=dict(operators=operators,visited=set(),neighbors=set(),bounds=descriptor)
            self._connected_neighbor_cache=cache
        for n in self.states:
            if n in cache['visited']:continue
            for operator in operators:
                if bounds is not None and hasattr(operator,'lam_dimension'):
                    cache['neighbors'].update(operator.connected_column(n,selection_bounds=bounds))
                else:cache['neighbors'].update(operator.connected_column(n))
            cache['visited'].add(n)
        result=tuple(sorted(cache['neighbors'] - selected))
        if descriptor!=(None,None):
            nlocal=self.reference.state_dimension-len(self.reference.frequencies_cm)
            result=tuple(n for n in result if limits is None or all(q<=m for q,m in zip(n[nlocal:],limits)))
            if result and energy_ceiling_cm is not None:
                e0=self.reference.energy_values(((0,)*self.reference.state_dimension,))[0]
                values=self.reference.energy_values(result)-e0
                result=tuple(n for n,e in zip(result,values)if e<energy_ceiling_cm)
        # Reuse the existing raw-column memory budget; cache eviction changes
        # only repeated work, never the returned candidate set.
        import sys
        per_state=sys.getsizeof((0,)*self.reference.state_dimension)+self.reference.state_dimension*sys.getsizeof(0)
        estimate=sys.getsizeof(cache['neighbors'])+len(cache['neighbors'])*per_state
        if estimate>self._column_cache.maximum_bytes:self._connected_neighbor_cache=None
        return result

    def propose_promotions(self, result, count, *, domain=None,
                           candidate_generation='exhaustive', **settings):
        """Rank a batch in this exact saved partition, optionally by families.

        No diagonalization is performed here. Call promote on the returned
        configurations to close resonances and symmetry partners, then solve
        the updated dressed problem. A stale or target-contracted result is
        rejected; old reference roots are not silently reused.
        """
        if (tuple(result.states) != self.states
                or result.diagnostics.get('partition_signature') != self.partition_signature
                or result.diagnostics.get('targeted_contraction', False)):
            raise ValueError('current uncontracted selected result in the same partition required')
        if domain is None:
            domain = self.finite_domain if self.finite_domain is not None else self.connected_candidates()
        if candidate_generation=='physical_residual':
            from .physical_selection import rank_physical_residual
            return rank_physical_residual(self,result,count,domain=domain,**settings)
        if candidate_generation not in ('exhaustive', 'ordered'):
            raise ValueError('candidate generation must be exhaustive or ordered')
        domain = tuple(domain) if not isinstance(domain, (set, frozenset)) else domain
        if candidate_generation == 'ordered':
            from .ordered_selection import OrderedColumnCache, ordered_promotions
            if not hasattr(self, '_ordered_column_cache'):
                self._ordered_column_cache = OrderedColumnCache()
            if self.finite_domain is not None and domain is not self.finite_domain and not set(domain) <= self.finite_domain:
                raise ValueError('promotion candidates must stay within the finite reference domain')
            return ordered_promotions(self.reference, self.states, result.vectors,
                result.energies_cm, domain, count, ordered_cache=self._ordered_column_cache, **settings)
        domain = tuple(domain)
        if self.finite_domain is not None and not set(domain) <= self.finite_domain:
            raise ValueError('promotion candidates must stay within the finite reference domain')
        from .algebraic_selection import rank_promotions
        return rank_promotions(self.reference, self.states, result.vectors,
            result.energies_cm, domain, count, **settings)

    def physical_residual(self, result, **settings):
        """Control the reconstructed physical state in the same finite domain."""
        from .physical_residual import physical_residual
        return physical_residual(self, result, **settings)

    def complete_residual(self, result, **settings):
        """Continue an algebraic wave map with common residual-controlled operators."""
        from .residual_completion import complete_selected_result
        return complete_selected_result(self, result, **settings)


# Compatibility name: both evaluations now use PDVCI and the same partition.
AlgebraicPDVCI = PDVCI
