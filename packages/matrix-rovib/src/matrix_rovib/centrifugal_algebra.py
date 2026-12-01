"""Closed oscillator contractions for isolated centrifugal constants.

The power of lambda tracks the Taylor perturbation order; the length of a
Cartesian word tracks the formal angular order independently. Coefficients
are computed by the Riesz projection and canonical Hermitian normalization.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import fsum, prod

import numpy as np


def _add(target, key, value):
    if value:
        target[key] += value


def _multiply(left, right, taylor_order, angular_order, spend):
    result = defaultdict(complex)
    for (i, u), a in left.items():
        for (j, v), b in right.items():
            if i + j <= taylor_order and len(u) + len(v) <= angular_order:
                spend()
                _add(result, (i + j, u + v), a * b)
    return result


def _residues(interior):
    """Residues of prod (z + gap)^(-1) and z times that product."""
    zeros = 2 + interior.count(None)
    inverses = [1. / gap for gap in interior if gap is not None]
    leading = prod(inverses)
    # Coefficients of prod (1 + z/gap)^(-1), through degree zeros - 1.
    complete = [1.] + [0.] * (zeros - 1)
    for inverse in inverses:
        for degree in range(1, zeros):
            complete[degree] -= inverse * complete[degree - 1]
    return leading * complete[-1], leading * complete[-2]


def centrifugal_coefficients_from_ladders(
    frequencies_cm, occupation, vertices, *, taylor_order, angular_order,
    gap_tolerance_cm=.01, maximum_contractions=1_000_000,
    backend="recursive", workers=1, checkpoint_root=None,
    sparse_workspace_bytes=64*1024**2,
):
    """Return {(Taylor order, Cartesian angular word): coefficient in cm^-1}.

    Each vertex is (Taylor order, angular word, LadderPolynomial in cm^-1).
    Supply all bare vertices required at the chosen Taylor order. Include
    H02 at Taylor order zero and angular order two. The harmonic energy
    origin is removed. Occupation specifies only the target level. A
    reachable harmonic resonance requires a coupled vibrational treatment.
    The sparse backend reuses the optimized standalone contraction and accepts
    physical Taylor vertices with a scalar leading rotor and Taylor order >=2.
    Its workspace argument limits individual sparse-product temporaries; total
    memory depends on the requested grades. Compatible blocks can be resumed
    with checkpoint_root. The recursive backend uses maximum_contractions.
    """
    from matrix_trinity.occupation_operators import LadderPolynomial, _integer

    taylor_order = _integer(taylor_order, "Taylor order")
    angular_order = _integer(angular_order, "angular order")
    maximum_contractions = _integer(maximum_contractions, "contraction limit", 1)
    frequencies = np.asarray(frequencies_cm, dtype=float)
    occupation = tuple(_integer(n, "target occupation") for n in occupation)
    if (not occupation or frequencies.shape != (len(occupation),)
            or np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0)
            or not np.isfinite(gap_tolerance_cm) or gap_tolerance_cm <= 0):
        raise ValueError("positive frequencies, matching occupation and positive gap tolerance required")
    terms = defaultdict(complex)
    names = set()
    for order, word, polynomial in vertices:
        order = _integer(order, "vertex Taylor order")
        word = tuple(word)
        if (not isinstance(polynomial, LadderPolynomial) or polynomial.mode_count != len(occupation)
                or any(axis not in (0, 1, 2) for axis in word) or not (order or word)):
            raise ValueError("compatible ladder vertices with positive total order and axes 0, 1, 2 required")
        names.add(polynomial.coordinate_id)
        if order <= taylor_order and len(word) <= angular_order:
            for (r, s), value in polynomial.terms.items():
                _add(terms, (order, word, r, s), value)
    if len(names) > 1:
        raise ValueError("all ladder vertices must share their coordinate identity")
    for (order, word, r, s), value in terms.items():
        partner = terms.get((order, word[::-1], s, r), 0.)
        if not np.isclose(value, partner.conjugate(), atol=1e-12, rtol=1e-12):
            raise ValueError("Hermitian bare Hamiltonian vertices required")

    if backend not in ("recursive", "sparse"):
        raise ValueError("Choose recursive or sparse centrifugal contractions")
    if backend == "sparse":
        from ._centrifugal_sparse import SparseCentrifugalContraction

        workers = _integer(workers, "workers", 1)
        workspace = _integer(sparse_workspace_bytes, "sparse workspace", 1)
        if taylor_order < 2 or any(order == 0 and any((*r, *a))
                                 for order, _, r, a in terms):
            raise ValueError("Sparse contractions require Taylor order >=2 and a scalar leading rotor")
        labels = defaultdict(dict)
        for (order, word, r, a), coefficient in terms.items():
            labels[order, word][r, a] = coefficient
        engine = SparseCentrifugalContraction(taylor_order, angular_order,
                                              gap_tolerance_cm, workspace)
        moments = engine.closed_moments(frequencies, labels, occupation,
                                        workers=workers, checkpoint_root=checkpoint_root)
        return {(p, tuple(np.unravel_index(int(i), (3,)*g)) if g else ()):
                complex(values[i])
                for (p, g), values in moments.items() for i in np.flatnonzero(values)}

    used = 0

    def spend():
        nonlocal used
        used += 1
        if used > maximum_contractions:
            raise MemoryError("closed centrifugal contraction exceeds its term budget")

    zero = (0,) * len(occupation)
    monomials = [
        (order, word, s, tuple(a - b for a, b in zip(r, s, strict=True)), value)
        for (order, word, r, s), value in terms.items() if value
    ]
    overlap = defaultdict(complex)
    first_moment = defaultdict(complex)

    def contract(order, word, shift, amplitude, gaps):
        current = tuple(n + d for n, d in zip(occupation, shift, strict=True))
        for added, prefix, annihilators, change, coefficient in monomials:
            next_order = order + added
            if next_order > taylor_order or len(word) + len(prefix) > angular_order:
                continue
            spend()
            if any(n < s for n, s in zip(current, annihilators, strict=True)):
                continue
            next_shift = tuple(a + b for a, b in zip(shift, change, strict=True))
            next_word = prefix + word
            factor = prod(prod(range(n - s + 1, n + 1))
                          for n, s in zip(current, annihilators, strict=True))
            weight = amplitude * coefficient * factor
            if next_shift == zero:
                if any(gap is not None and abs(gap) <= gap_tolerance_cm for gap in gaps):
                    raise ValueError("resonant oscillator contraction requires a coupled vibrational model")
                residue, moment = _residues(gaps)
                _add(overlap, (next_order, next_word), weight * residue)
                _add(first_moment, (next_order, next_word), weight * moment)
                gap = None
            else:
                gap = -fsum(d * w for d, w in zip(next_shift, frequencies, strict=True))
            contract(next_order, next_word, next_shift, weight, (*gaps, gap))

    contract(0, (), zero, 1., ())
    identity = {(0, ()): 1.}
    inverse_sqrt = defaultdict(complex, identity)
    power, binomial = identity, 1.
    for degree in range(1, taylor_order + angular_order + 1):
        power = _multiply(power, overlap, taylor_order, angular_order, spend)
        if not power:
            break
        binomial *= -(2 * degree - 1) / (2 * degree)
        for key, coefficient in power.items():
            _add(inverse_sqrt, key, binomial * coefficient)
    normalized = _multiply(inverse_sqrt, first_moment, taylor_order, angular_order, spend)
    normalized = _multiply(normalized, inverse_sqrt, taylor_order, angular_order, spend)
    return {key: value for key, value in normalized.items() if value}


def centrifugal_taylor_vertices(operators):
    """Adapt TRINITY's G0/G1/G2 field to the closed contraction.

    The returned vertices describe the quadratic metric jet and quartic
    potential model. Higher derivatives, if required, are separate inputs to
    centrifugal_coefficients_from_ladders.
    """
    from matrix_trinity.normal_rovib import NormalRovibOperators

    if not isinstance(operators, NormalRovibOperators):
        raise TypeError("bare TRINITY normal-coordinate operators required")
    return (
        (1, (), operators.h30),
        (2, (), operators.h40),
        *((1, (a,), poly) for a, poly in enumerate(operators.c21)),
        *((2, (a,), poly) for a, poly in enumerate(operators.c31_bare)),
        *((order, word, poly) for order, block in enumerate(operators.rotational_orders)
          for word, poly in zip(product(range(3), repeat=2), block, strict=True)),
    )


def centrifugal_kinetic_vertices(kinetic, *, coordinate_id, taylor_order=6, **budgets):
    """Build the bare Watson kinetic vertices for the closed contraction.

    Metric entries are packed coefficients in dimensionless normal
    coordinates, including their Taylor factorials. H20 is the harmonic
    reference of the contraction and is excluded here. Cubic and higher
    potential vertices are added separately in the same mode frame.
    """
    from matrix_trinity.rectilinear_rovibrational import RectilinearKineticTaylor

    if not isinstance(kinetic, RectilinearKineticTaylor):
        raise TypeError("rectilinear kinetic Taylor coefficients required")
    return centrifugal_metric_vertices(
        kinetic.frequencies_cm, kinetic.metric_cm, kinetic.podolsky_cm,
        coordinate_id=coordinate_id, taylor_order=taylor_order, **budgets,
    )


def centrifugal_metric_vertices(
    frequencies_cm, metric_cm, podolsky_cm, *, coordinate_id, taylor_order=6, **budgets,
):
    """Assemble bare vertices from packed flat-measure normal-coordinate tensors."""
    from matrix_trinity.occupation_operators import _integer, ladder_polynomial_from_qp

    taylor_order = _integer(taylor_order, "Taylor order")
    if max(map(len, metric_cm)) < taylor_order:
        raise ValueError("the kinetic field must cover the requested Taylor order")
    n = len(frequencies_cm)
    vertex_terms = defaultdict(list)
    for modes, block in metric_cm.items():
        order = len(modes)
        if order > taylor_order:
            continue
        q = tuple(("q", i) for i in modes)
        if order:
            for i, j in product(range(n), repeat=2):
                if block[i, j]:
                    vertex_terms[order, ()].append((block[i, j] / 2, (("p", i),) + q + (("p", j),)))
            for i, a in product(range(n), range(3)):
                if block[i, n+a]:
                    coefficient = block[i, n+a] / 2
                    vertex_terms[order, (a,)].extend(
                        ((coefficient, (("p", i),) + q), (coefficient, q + (("p", i),)))
                    )
        for a, b in product(range(3), repeat=2):
            if block[n+a, n+b]:
                vertex_terms[order, (a, b)].append((block[n+a, n+b] / 2, q))
        if order + 2 <= taylor_order and podolsky_cm[modes]:
            vertex_terms[order + 2, ()].append((podolsky_cm[modes], q))
    return tuple(
        (order, word, ladder_polynomial_from_qp(n, terms, coordinate_id=coordinate_id, **budgets))
        for (order, word), terms in sorted(vertex_terms.items())
    )
