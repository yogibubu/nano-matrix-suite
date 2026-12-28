"""Cylindrical normal ordering and isolated-state rotational contact reduction.

Angular products use the body-fixed convention of native LOCK. The
cylindrical algebra follows Chang et al., J. Chem. Phys. 158, 104802
(2023), doi:10.1063/5.0142809. The rotational contact step acts on an
already constructed vibrational effective Hamiltonian, as in the last
stage of Krasnoshchekov et al., J. Chem. Phys. 161, 234105 (2024).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .native_rotor import (
    NativeRotorParameters,
    _centrifugal_distortion_algebra,
    normalize_representation,
    angular_momentum_operators,
    centrifugal_distortion_operators,
)
from .ordered_downfold import _RotationPolynomial


# Word indices 0, 1, 2 denote z, +, - in cylindrical normal order.
_SWAPS = {(1, 0): (-1, (1,)), (2, 0): (1, (2,)), (2, 1): (-2, (0,))}
_PARAMETER_COUNTS = (4, 9, 16, 25)


@lru_cache(maxsize=32768)
def _normal_word(word):
    for i, (left, right) in enumerate(zip(word, word[1:])):
        if left > right:
            factor, contraction = _SWAPS[left, right]
            prefix, suffix = word[:i], word[i + 2:]
            result = defaultdict(int, _normal_word(prefix + (right, left) + suffix))
            for ordered, count in _normal_word(prefix + contraction + suffix):
                result[ordered] += factor * count
            return tuple((key, value) for key, value in result.items() if value)
    return ((word, 1),)


def _add_scaled(target, source, scale):
    if scale:
        for word, value in source.items():
            if value:
                target[word] = target.get(word, 0) + scale * value


def _multiply(left, right):
    result = defaultdict(complex)
    for first, a in left.items():
        for second, b in right.items():
            for word, count in _normal_word(first + second):
                result[word] += a * b * count
    return {word: value for word, value in result.items() if value}


def _commutator(left, right):
    result = _multiply(left, right)
    _add_scaled(result, _multiply(right, left), -1)
    return {word: value for word, value in result.items() if value}


def _cylindrical_axes(representation):
    z = {(0,): 1}
    x = {(1,): .5, (2,): .5}
    y = {(1,): .5j, (2,): -.5j}
    if representation == "Il":
        return y, x, z
    return {"Ir": (z, x, y), "IIr": (y, z, x), "IIIr": (x, y, z)}[representation]


def _to_cylindrical(words, axes):
    result = {}
    products = {(): {(): 1}}

    def product(word):
        if word not in products:
            products[word] = _multiply(product(word[:-1]), axes[word[-1]])
        return products[word]

    for word, coefficient in words.items():
        if coefficient:
            _add_scaled(result, product(word), coefficient)
    return {word: value for word, value in result.items() if value}


def _representation(value):
    representation = normalize_representation(value)
    if representation not in {"Ir", "IIr", "IIIr", "Il"}:
        raise ValueError("Watson contact reduction requires the Ir, IIr, IIIr or Il representation")
    return representation


def normal_order_angular(words, *, representation="Ir"):
    """Convert Cartesian a,b,c words (indices 0,1,2) to z,+,- words.

    The returned words are sorted in cylindrical order with all lower-degree
    commutator contractions included.
    """
    if any(axis not in (0, 1, 2) for word in words for axis in word):
        raise ValueError("angular words must use Cartesian axis indices 0, 1 and 2")
    return _to_cylindrical(words, _cylindrical_axes(_representation(representation)))


@lru_cache(maxsize=8)
def _watson_basis(representation, reduction, convention):
    cartesian = tuple(_RotationPolynomial({(a,): 1}) for a in range(3))
    distortion = _centrifugal_distortion_algebra(
        cartesian, reduction, representation, power=_RotationPolynomial.power, freeze=False,
        convention=convention,
    )
    return (
        {(): 1},
        *[normal_order_angular({(a, a): 1}, representation=representation) for a in range(3)],
        *[normal_order_angular(op.terms, representation=representation) for op in distortion],
    )


def _contact_generators(degree, axes, *, orthorhombic=False):
    """Yield i times the Hermitian Weyl monomials of odd degree."""
    @lru_cache(maxsize=None)
    def symmetrized(powers):
        if not any(powers):
            return {(): 1}
        result = {}
        for axis, count in enumerate(powers):
            if count:
                lower = tuple(p - (i == axis) for i, p in enumerate(powers))
                _add_scaled(result, _multiply(axes[axis], symmetrized(lower)), count / sum(powers))
        return result

    for order in range(1, degree, 2):
        for a in range(order + 1):
            for b in range(order - a + 1):
                powers = a, b, order-a-b
                # A half turn about any principal axis flips the other two.
                # Odd invariant monomials therefore have three odd powers.
                if orthorhombic and not all(power % 2 for power in powers):
                    continue
                yield {word: 1j * value for word, value in symmetrized(powers).items()}


def _fit(target, basis, grade, tolerance, reduction):
    words = sorted(set(target).union(*(poly.keys() for poly in basis)))
    matrix = np.array([[poly.get(word, 0) for poly in basis] for word in words], dtype=complex)
    rhs = np.array([target.get(word, 0) for word in words], dtype=complex)
    matrix = np.vstack((matrix.real, matrix.imag))
    rhs = np.concatenate((rhs.real, rhs.imag))
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0):
        raise ValueError(f"singular Watson {reduction} reduction at grade {grade}")
    scaled = matrix / norms
    fitted, _, rank, _ = np.linalg.lstsq(scaled, rhs, rcond=tolerance)
    if rank != len(basis):
        raise ValueError(f"ill-conditioned Watson {reduction} reduction at grade {grade}")
    if np.linalg.norm(scaled @ fitted - rhs) > tolerance * max(1., np.linalg.norm(rhs)):
        raise ValueError(f"incompatible isolated-state rotational operator at grade {grade}")
    return fitted / norms


@dataclass(frozen=True)
class WatsonAReduction:
    """Origin, rigid constants and signed native distortion coefficients by grade."""

    representation: str
    coefficients_by_grade: tuple[tuple[float, ...], ...]
    reduction: str = "A"
    convention: str = "native"

    def coefficients(self, *, scale=1.0):
        """Return origin, A/B/C and quartic/sextic/octic coefficients in MHz."""
        if not np.isfinite(scale):
            raise ValueError("finite rotational scale required")
        return sum(
            (scale**grade * np.asarray(values) for grade, values in enumerate(self.coefficients_by_grade)),
            start=np.zeros(25),
        )

    @property
    def parameters(self):
        """Return native LOCK parameters at unit formal scale."""
        return self._parameters(self.coefficients())

    def _parameters(self, coefficients):
        return NativeRotorParameters(
            *coefficients[1:4], quartic_MHz=tuple(coefficients[4:9]),
            sextic_MHz=tuple(coefficients[9:16]), octic_MHz=tuple(coefficients[16:]),
            reduction=self.reduction, representation=self.representation,
            watson_convention=self.convention,
        )

    def hamiltonian(self, J, *, scale=1.0):
        """Evaluate the graded expansion in the native rotor basis, including the origin."""
        rigid = angular_momentum_operators(J, self.representation)
        coefficients = self.coefficients(scale=scale)
        block = coefficients[0] * np.eye(rigid[0].shape[0], dtype=complex)
        operators = (
            *(axis @ axis for axis in rigid),
            *centrifugal_distortion_operators(J, self.reduction, self.representation,
                                              convention=self.convention),
        )
        for coefficient, operator in zip(coefficients[1:], operators, strict=True):
            block += coefficient * operator
        return block




@dataclass(frozen=True)
class WatsonASeries:
    """Formal Taylor coefficients of an isolated-state Watson reduction."""

    orders: tuple[WatsonAReduction, ...]

    def evaluate(self, *, taylor_scale=1.0, taylor_order=None):
        """Evaluate the Taylor series while retaining the angular grades."""
        last = len(self.orders) - 1 if taylor_order is None else taylor_order
        if (not isinstance(last, (int, np.integer)) or not 0 <= last < len(self.orders)
                or not np.isfinite(taylor_scale)):
            raise ValueError("available Taylor order and finite Taylor scale required")
        values = sum(taylor_scale**i * np.asarray(order.coefficients_by_grade)
                     for i, order in enumerate(self.orders[:last + 1]))
        first = self.orders[0]
        return WatsonAReduction(first.representation, tuple(map(tuple, values)),
                               first.reduction, first.convention)


def _series_commutator(left, right):
    result = [{} for _ in right]
    for i, first in enumerate(left):
        if first:
            for j, second in enumerate(right[:len(right) - i]):
                if second:
                    _add_scaled(result[i + j], _commutator(first, second), 1)
    return result


def reduce_watson_series(
    taylor_words, *, taylor_order, maximum_order=8, reduction="A",
    representation="Ir", tolerance=1e-10,
):
    """Reduce a scalar effective Hamiltonian as a formal Taylor series.

    Input maps Taylor order to angular grade to Cartesian words with
    coefficients in MHz. Lower-length words can occur at a given angular
    grade. Each Taylor coefficient at angular grade two must be in the same
    principal-axis frame, with Cartesian indices 0,1,2 along physical
    principal axes a,b,c. The zeroth-order rigid rotor must be asymmetric.
    Ir, IIr and IIIr use the spectroscopic Watson operators. Il is retained
    for the existing A-reduced convention.
    """
    rep = _representation(representation)
    reduction = str(reduction).strip().upper()
    if reduction not in {"A", "S"}:
        raise ValueError("Watson reduction must be A or S")
    if reduction == "S" and rep == "Il":
        raise ValueError("Watson S reduction supports Ir, IIr and IIIr")
    convention = "native" if rep == "Il" or (rep == "Ir" and reduction == "A") else "spectroscopic"
    if (not isinstance(maximum_order, (int, np.integer))
            or maximum_order not in (4, 6, 8) or not 0 < tolerance < 1
            or not isinstance(taylor_order, (int, np.integer)) or taylor_order < 0):
        raise ValueError("nonnegative Taylor order, angular order 4, 6 or 8 and valid tolerance required")
    if any(not isinstance(p, (int, np.integer)) or not 0 <= p <= taylor_order
           or any(not isinstance(g, (int, np.integer)) or not 0 <= g <= maximum_order
                  or any(len(word) > g or not np.isfinite(value) for word, value in words.items())
                  for g, words in graded.items())
           for p, graded in taylor_words.items()):
        raise ValueError("finite coefficients and word lengths within formal grades required")

    # For an invariant input, other symmetry sectors cannot contribute
    # to the contact. Leave them out of S solves near double inertia roots.
    orthorhombic = reduction == "S" and all(
        word.count(0) % 2 == word.count(1) % 2 == word.count(2) % 2
        for graded in taylor_words.values() for words in graded.values()
        for word, value in words.items() if value
    )
    current = [
        [normal_order_angular(taylor_words.get(p, {}).get(grade, {}), representation=rep)
         for p in range(taylor_order + 1)]
        for grade in range(maximum_order + 1)
    ]
    basis = _watson_basis(rep, reduction, convention)
    coefficients = np.zeros((taylor_order + 1, maximum_order + 1, len(basis)))
    for grade, count in enumerate((1, 1, 4)):
        for p, target in enumerate(current[grade]):
            if target:
                coefficients[p, grade, :count] = _fit(target, basis[:count], grade, tolerance, reduction)
    rigid = coefficients[:, 2, 1:4]
    if min(rigid[0]) <= 0 or min(np.diff(np.sort(rigid[0]))) <= tolerance * max(rigid[0]):
        raise ValueError(f"Watson {reduction} reduction requires positive, distinct leading rotational constants")

    axes = _cylindrical_axes(rep)
    # Remove the central J² part of the quadratic at every Taylor order.
    quadratic = [{} for _ in rigid]
    for poly, row in zip(quadratic, rigid, strict=True):
        for value, angular in zip(row - np.mean(row), basis[1:4], strict=True):
            _add_scaled(poly, angular, value)
    for grade in range(3, maximum_order + 1):
        count = _PARAMETER_COUNTS[grade // 2 - 1]
        generators = tuple(_contact_generators(grade - grade % 2, axes,
                                               orthorhombic=orthorhombic))
        columns = basis[:count] + tuple(_commutator(generator, quadratic[0]) for generator in generators)
        inverse_contact = []
        for p, polynomial in enumerate(current[grade]):
            rhs = polynomial.copy()
            for q, prior in enumerate(inverse_contact):
                _add_scaled(rhs, _commutator(prior, quadratic[p - q]), 1)
            expansion = _fit(rhs, columns, grade, tolerance, reduction) if any(rhs.values()) else np.zeros(len(columns))
            coefficients[p, grade, :count] = expansion[:count]
            generator = {}
            for weight, angular in zip(expansion[count:], generators, strict=True):
                _add_scaled(generator, angular, -weight)
            inverse_contact.append(generator)

        # e^(-K) H e^(K), with independently truncated Taylor convolutions.
        step = grade - 2
        original = tuple(tuple(poly.copy() for poly in series)
                         for series in current[2:maximum_order - step + 1])
        for order, series in enumerate(original, start=2):
            nested = series
            for depth, target in enumerate(range(order + step, maximum_order + 1, step), start=1):
                nested = _series_commutator(inverse_contact, nested)
                for updates, changes in zip(current[target], nested, strict=True):
                    _add_scaled(updates, changes, 1 / depth)
                nested = [{word: value / depth for word, value in poly.items()} for poly in nested]
        current[grade] = [{} for _ in range(taylor_order + 1)]
        for p, polynomial in enumerate(current[grade]):
            for value, angular in zip(coefficients[p, grade, :count], basis[:count], strict=True):
                _add_scaled(polynomial, angular, value)
    return WatsonASeries(tuple(
        WatsonAReduction(rep, tuple(map(tuple, rows)), reduction, convention)
        for rows in coefficients
    ))


def reduce_watson(graded_words, *, maximum_order=8, reduction="A", representation="Ir",
                  tolerance=1e-10):
    """Reduce an isolated scalar Hamiltonian in A or S at angular order 4, 6 or 8."""
    return reduce_watson_series(
        {0: graded_words}, taylor_order=0, maximum_order=maximum_order,
        reduction=reduction, representation=representation, tolerance=tolerance,
    ).orders[0]


def reduce_watson_a_series(
    taylor_words, *, taylor_order, maximum_order=8, representation="Ir", tolerance=1e-10,
):
    """Compatibility entry point for the Watson A Taylor series."""
    return reduce_watson_series(
        taylor_words, taylor_order=taylor_order, maximum_order=maximum_order,
        reduction="A", representation=representation, tolerance=tolerance,
    )


def reduce_watson_a(graded_words, *, maximum_order=8, representation="Ir", tolerance=1e-10):
    """Compatibility entry point for Watson A reduction."""
    return reduce_watson(
        graded_words, maximum_order=maximum_order, reduction="A",
        representation=representation, tolerance=tolerance,
    )
