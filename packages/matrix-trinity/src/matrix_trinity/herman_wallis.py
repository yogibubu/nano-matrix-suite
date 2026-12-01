"""Fundamental-band electric dipoles dressed by rotation through second order.

Watson, JMS 125, 428 (1987), doi:10.1016/0022-2852(87)90108-1;
JMS 153, 211 (1992), doi:10.1016/0022-2852(92)90470-9.

The implementation uses normalized wave operators rather than transcribing
closed-form Watson theta tensors. All operators must belong to ONE rotationless
vibrational eigenbasis and body frame. Energies and rotational coefficients are
cm^-1; signed dipoles are debye. This is a bounded, nonresonant contraction;
it neither derives missing operators from alpha constants nor certifies the
electronic surface. LOCK owns angular algebra and Watson parameter extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import factorial

import numpy as np

from .curvilinear_vpt2 import _apply as _action


def _readonly(value):
    result = np.array(value, dtype=complex, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError("finite operator arrays required")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FundamentalRovibField:
    """Complete contracted operators, not per-band integrated intensities.

    H(J)=diag(energies_cm)+sum_a C[a] J_a+sum_ab R[a,b] J_a J_b.
    ``rotational_cm`` is R (half the rotational contravariant metric).
    The basis includes ground, fundamentals and supplied virtual states.
    ``occupations`` records the assigned rotationless parents; the labels
    alone do not establish convergence of an anharmonic contracted basis.
    """
    energies_cm: np.ndarray
    occupations: tuple[tuple[int, ...], ...]
    dipole_debye: np.ndarray
    coriolis_cm: np.ndarray
    rotational_cm: np.ndarray
    coordinate_id: str
    provenance: str

    def __post_init__(self):
        energies = np.asarray(self.energies_cm, float)
        states = tuple(tuple(s) for s in self.occupations)
        count = len(states)
        if (energies.shape != (count,) or count < 2 or not states[0]
                or any(len(s) != len(states[0]) for s in states)
                or len(set(states)) != count
                or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0
                       for s in states for k in s)
                or any(states[0]) or not np.all(np.isfinite(energies))
                or np.any(energies[1:] <= energies[0])):
            raise ValueError("unique nonnegative occupations, ground first, and finite excited energies required")
        if not self.coordinate_id.strip() or not self.provenance.strip():
            raise ValueError("coordinate/frame identity and operator provenance required")
        for name, shape in (("dipole_debye", (3, count, count)),
                            ("coriolis_cm", (3, count, count)),
                            ("rotational_cm", (3, 3, count, count))):
            array = _readonly(getattr(self, name))
            if array.shape != shape or not np.allclose(array, array.conj().swapaxes(-1, -2), atol=1e-11, rtol=1e-11):
                raise ValueError(f"{name} requires Hermitian vibrational matrices of shape {shape}")
            if name == "rotational_cm" and not np.allclose(array, array.swapaxes(0, 1), atol=1e-11, rtol=1e-11):
                raise ValueError("rotational tensor must be symmetric in Cartesian axes")
            object.__setattr__(self, name, array)
        energies = energies.copy(); energies.setflags(write=False)
        object.__setattr__(self, "energies_cm", energies)
        object.__setattr__(self, "occupations", states)

    def fundamental_index(self, mode):
        if isinstance(mode, bool) or not isinstance(mode, (int, np.integer)) or not 0 <= mode < len(self.occupations[0]):
            raise ValueError("fundamental mode index outside the field")
        state = tuple(int(i == mode) for i in range(len(self.occupations[0])))
        if state not in self.occupations:
            raise ValueError("requested fundamental is absent from the contracted basis")
        return self.occupations.index(state)


@dataclass(frozen=True)
class FundamentalDipoleOrders:
    zeroth: np.ndarray
    first: np.ndarray
    second: np.ndarray
    lower_hamiltonian_cm: np.ndarray
    upper_hamiltonian_cm: np.ndarray
    maximum_first_order_mixing: float

    @property
    def amplitude(self):
        return self.zeroth + self.first + self.second


def _wave_orders(energies, target, perturbation, gap_tolerance_cm):
    """Columns W0+lambda W1+lambda^2 W2, with W^dag W=1+O(lambda^3).

    Each vibrational block retains its full (degenerate) rotational space.
    W2 includes the noncommuting V_qn V_nn subtraction and the normalization
    -W0 W1^dag W1/2. The same wave operator transforms H and the dipole.
    """
    count, _, nr, _ = perturbation.shape
    w0 = np.zeros((count, nr, nr), complex); w0[target] = np.eye(nr)
    w1 = np.zeros_like(w0); w2 = np.zeros_like(w0)
    for q in range(count):
        if q == target:
            continue
        gap = energies[target] - energies[q]
        if abs(gap) <= gap_tolerance_cm:
            # A zero direct coupling does not remove an indirect resonance.
            raise ValueError("resonant vibrational denominator: retain and diagonalize a polyad instead")
        w1[q] = perturbation[q, target] / gap
    for q in range(count):
        if q != target:
            numerator = sum((perturbation[q, k] @ w1[k] for k in range(count)), np.zeros((nr, nr), complex))
            numerator -= w1[q] @ perturbation[target, target]
            w2[q] = numerator / (energies[target] - energies[q])
    norm = sum((value.conj().T @ value for value in w1), np.zeros((nr, nr), complex))
    w2[target] = -.5 * norm
    heff = np.eye(nr) * energies[target] + perturbation[target, target]
    heff += sum((perturbation[target, q] @ w1[q] for q in range(count)), np.zeros((nr, nr), complex))
    return (w0, w1, w2), .5 * (heff + heff.conj().T), float(np.sqrt(np.linalg.norm(norm, 2)))


def fundamental_dipole_orders(field, mode, lower_angular, upper_angular, direction_cosines,
                              *, gap_tolerance_cm=.01, maximum_first_order_mixing=.2,
                              maximum_bytes=256 * 1024**2):
    """Contract the effective E1 operator between ground and one fundamental.

    Angular matrices use the same a,b,c body frame as the supplied field.
    Direction cosines have shape (3, nrot_lower, nrot_upper), including
    Hönl--London amplitudes. All virtual states contribute before squaring.
    lambda counts insertions of the SUPPLIED rotational interaction; this is
    not an automatic implementation of every force-field truncation in Watson.
    """
    if (not np.isfinite(gap_tolerance_cm) or gap_tolerance_cm <= 0
            or not np.isfinite(maximum_first_order_mixing) or maximum_first_order_mixing <= 0
            or maximum_bytes <= 0):
        raise ValueError("positive finite gap, mixing and working-set budgets required")
    target = field.fundamental_index(mode)
    angular = tuple(np.asarray(a, complex) for a in (lower_angular, upper_angular))
    for a in angular:
        if a.ndim != 3 or a.shape[0] != 3 or a.shape[1] != a.shape[2] or not a.shape[1] or not np.all(np.isfinite(a)):
            raise ValueError("three finite square angular momentum matrices required")
        if not np.allclose(a, a.conj().swapaxes(-1, -2), atol=1e-11):
            raise ValueError("Hermitian angular momentum matrices required")
    nl, nu = angular[0].shape[1], angular[1].shape[1]
    n = len(field.energies_cm)
    # Include wave operators, the dipole, perturbations and contraction work.
    if 16 * (6*n*(nl*nl+nu*nu) + 3*n*n*(nl*nl+nu*nu+nl*nu)) > maximum_bytes:
        raise MemoryError("fundamental H-W contraction exceeds working-set budget")
    cosines = np.asarray(direction_cosines, complex)
    if cosines.shape != (3, nl, nu) or not np.all(np.isfinite(cosines)):
        raise ValueError("finite direction-cosine matrices in the common frame required")
    waves = []; hamiltonians = []; mixing = []
    for a in angular:
        v = np.einsum("aij,akl->ijkl", field.coriolis_cm, a)
        v += np.einsum("abij,akm,bml->ijkl", field.rotational_cm, a, a)
        if not np.allclose(v, v.conj().transpose(1, 0, 3, 2), atol=1e-10, rtol=1e-10):
            raise ValueError("assembled rovibrational Hamiltonian is not Hermitian")
        orders, heff, norm = _wave_orders(field.energies_cm, 0 if not waves else target, v, gap_tolerance_cm)
        if norm > maximum_first_order_mixing:
            raise ValueError("rotational mixing exceeds perturbative budget; use a coupled variational manifold")
        waves.append(orders); hamiltonians.append(heff); mixing.append(norm)
    dipole = np.einsum("aij,akl->ijkl", field.dipole_debye, cosines)
    def element(left, right):
        return np.einsum("ika,ijkl,jlb->ab", left.conj(), dipole, right, optimize=True)
    l0, l1, l2 = waves[0]; u0, u1, u2 = waves[1]
    return FundamentalDipoleOrders(
        element(l0, u0), element(l1, u0)+element(l0, u1),
        element(l2, u0)+element(l1, u1)+element(l0, u2),
        *hamiltonians, max(mixing))


def _taylor_terms(arrays, component_shape, mode_count, factor=1.):
    terms = []
    for order, value in enumerate(arrays):
        a = np.asarray(value, complex)
        if a.shape != component_shape+(mode_count,)*order or not np.all(np.isfinite(a)):
            raise ValueError("finite raw modal derivatives with the declared component shape required")
        for axis in range(order-1):
            if not np.allclose(a, a.swapaxes(len(component_shape)+axis, len(component_shape)+axis+1), atol=1e-12, rtol=1e-10):
                raise ValueError("symmetric Taylor derivative indices required")
        for ids in product(range(mode_count), repeat=order):
            c = factor * a[(Ellipsis,)+ids] / factorial(order)
            if np.any(c):
                terms.append((c, tuple(("q", i) for i in ids)))
    return terms


def _contract_terms(terms, states, components):
    count = len(states)
    result = np.zeros(components+(count, count), complex)
    index = {s: i for i, s in enumerate(states)}
    for j, state in enumerate(states):
        for coefficient, word in terms:
            for dest, value in _action(state, word).items():
                if dest in index:
                    result[..., index[dest], j] += coefficient * value
    return result


def contract_fundamental_eigenbasis(energies_cm, occupations, product_basis, eigenvectors,
                                   dipole_derivatives_debye, full_metric_derivatives_cm,
                                   *, coordinate_id, provenance, maximum_bytes=256*1024**2):
    """TRINITY eigenstate handoff using jointly transported modal operators.

    ``eigenvectors[basis,state]`` are the existing rotationless eigenfunctions,
    with their actual energies, not alpha-corrected rotational levels.
    The body-fixed contravariant metric contains n vibrational and three
    rotational rows; G0,G1,G2 include ALL mixed second derivatives. Its mixed
    block gives C_a=1/2 sum_i {p_i,G_ia(q)}. R_ab=G_ab(q)/2.
    Bare p/q products are evaluated before the eigenbasis projection.
    Input eigenfunctions, virtual-state coverage and force/property transport
    must already have been qualified by the producing TRINITY workflow.
    """
    states = tuple(tuple(s) for s in product_basis)
    if not states or not states[0] or len(set(states)) != len(states):
        raise ValueError("nonempty unique harmonic product basis required")
    n = len(states[0]); nb = len(states)
    if any(len(s) != n or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0 for k in s) for s in states):
        raise ValueError("valid harmonic product occupations required")
    u = np.asarray(eigenvectors, complex)
    if (u.shape != (nb, len(energies_cm)) or not np.all(np.isfinite(u))
            or not np.allclose(u.conj().T@u, np.eye(u.shape[1]), atol=1e-10, rtol=1e-10)):
        raise ValueError("orthonormal rotationless eigenvector columns required")
    if maximum_bytes <= 0 or 16*(20*nb*nb+20*u.shape[1]**2) > maximum_bytes:
        raise MemoryError("modal-to-eigenbasis operator contraction exceeds working-set budget")
    if len(dipole_derivatives_debye) not in (3, 4) or len(full_metric_derivatives_cm) != 3:
        raise ValueError("explicit dipole D0/D1/D2[/D3] and full metric G0/G1/G2 required")
    metric = tuple(np.asarray(a, complex) for a in full_metric_derivatives_cm)
    for order, a in enumerate(metric):
        if a.shape != (n+3, n+3)+(n,)*order or not np.all(np.isfinite(a)):
            raise ValueError("full modal metric derivatives, including mixed G2 entries, required")
        if not np.allclose(a, a.swapaxes(0, 1).conj(), atol=1e-12, rtol=1e-10) or np.any(abs(a.imag) > 1e-12):
            raise ValueError("real symmetric body-fixed metric required")
    rterms = _taylor_terms(tuple(g[n:, n:] for g in metric), (3, 3), n, .5)
    mixed = _taylor_terms(tuple(g[:n, n:] for g in metric), (n, 3), n)
    cterms = []
    for c, word in mixed:
        for i in range(n):
            if np.any(c[i]):
                cterms.extend(((c[i]/2, (("p", i),)+word), (c[i]/2, word+(("p", i),))))
    dterms = _taylor_terms(dipole_derivatives_debye, (3,), n)
    def transformed(terms, shape):
        matrix = _contract_terms(terms, states, shape)
        return np.einsum("bi,...bc,cj->...ij", u.conj(), matrix, u, optimize=True)
    return FundamentalRovibField(np.asarray(energies_cm), tuple(occupations),
        transformed(dterms, (3,)), transformed(cterms, (3,)), transformed(rterms, (3, 3)),
        coordinate_id, provenance)


def harmonic_fundamental_field(frequencies_cm, dipole_derivatives_debye, rotational_metric_derivatives_cm,
                               *, coordinate_id, provenance, coriolis_terms=(), maximum_states=512):
    """Exact harmonic q/p contraction with a two-insertion virtual closure.

    Input dipole derivatives D0,D1,D2[,D3] and rotational-metric G0,G1[,G2]
    are raw symmetric derivatives in dimensionless normal coordinates. G is
    the 3x3 rotational metric, NOT B or alpha. ``coriolis_terms`` consists of
    (three-component coefficient_cm, ordered ((q_or_p,mode),...)) entries
    defining the complete Hermitian C_a. Missing physics is never inferred.
    This explicitly harmonic producer is useful as a baseline/independent
    reference; anharmonic production uses FundamentalRovibField with all
    operators contracted in the existing TRINITY rotationless eigenbasis.
    """
    w = np.asarray(frequencies_cm, float)
    if w.ndim != 1 or not len(w) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("positive finite harmonic frequencies required")
    if isinstance(maximum_states, bool) or not isinstance(maximum_states, (int, np.integer)) or maximum_states < 1:
        raise ValueError("positive integer virtual-state budget required")
    n = len(w)
    if len(dipole_derivatives_debye) not in (3, 4) or len(rotational_metric_derivatives_cm) not in (2, 3):
        raise ValueError("explicit D0/D1/D2 and G0/G1, with optional next derivatives, required")
    dterms = _taylor_terms(dipole_derivatives_debye, (3,), n)
    rterms = _taylor_terms(rotational_metric_derivatives_cm, (3, 3), n, .5)
    cterms = []
    for coefficient, word in coriolis_terms:
        c = np.asarray(coefficient, complex); word = tuple(word)
        if (c.shape != (3,) or not np.all(np.isfinite(c))
                or any(kind not in ("q", "p") or isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n for kind, i in word)):
            raise ValueError("finite Cartesian Coriolis coefficients and valid ordered q/p words required")
        cterms.append((c, word))
    seeds = {(0,)*n} | {tuple(int(i == j) for i in range(n)) for j in range(n)}
    if len(seeds) > maximum_states:
        raise MemoryError("ground/fundamental seeds exceed maximum_states")
    states = set(seeds); frontier = set(seeds)
    for _ in range(2):
        added = set()
        for source in frontier:
            for _, word in (*rterms, *cterms):
                added.update(s for s, value in _action(source, word).items() if value != 0)
                if len(states | added) > maximum_states:
                    raise MemoryError("two-insertion virtual closure exceeds maximum_states")
        frontier = added - states; states.update(added)
    states = tuple(sorted(states, key=lambda s: (sum(s), s)))
    return FundamentalRovibField(
        np.array([np.dot(s, w) for s in states]), states,
        _contract_terms(dterms, states, (3,)), _contract_terms(cterms, states, (3,)), _contract_terms(rterms, states, (3, 3)),
        coordinate_id, "harmonic two-insertion virtual closure; " + provenance)
