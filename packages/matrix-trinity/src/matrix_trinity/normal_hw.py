"""Fundamental E1 amplitudes from bare rectilinear/curvilinear Taylor blocks.

H0=H20+H02, H1=H30+H21+H12, H2=H40+H31_bare+H22+U2.
The common equilibrium rotational Hamiltonian is included in the Sylvester
denominators. Target rotational spaces are retained, never divided out.
This pathway must not be combined with an already contracted H31 contact.
"""
from dataclasses import dataclass

import numpy as np

from .herman_wallis import FundamentalDipoleOrders
from .normal_rovib import (NormalRovibOperators, _occupations,
                           contract_normal_operators, fundamental_taylor_basis)


@dataclass(frozen=True)
class TaylorFundamentalDipoleOrders(FundamentalDipoleOrders):
    lower_hamiltonian_orders_cm: tuple
    upper_hamiltonian_orders_cm: tuple
    maximum_second_order_mixing: float
    basis_count: int
    coordinate_kind: str
    expansion: str = "bare-normal-taylor; exact equilibrium rotational denominators"


def _wave(energies, rotation, target, v1, v2, tolerance):
    count, _, nr, _ = v1.shape
    w0 = np.zeros((count, nr, nr), complex); w0[target] = np.eye(nr)
    w1 = np.zeros_like(w0); w2 = np.zeros_like(w0)
    gaps = {}
    for k in range(count):
        if k == target:
            continue
        gap = energies[target]-energies[k]+rotation[None, :]-rotation[:, None]
        if np.any(abs(gap) <= tolerance):
            raise ValueError("resonant Taylor denominator: retain a coupled vibrational model space")
        gaps[k] = gap
        w1[k] = v1[k, target]/gap
    for k, gap in gaps.items():
        numerator = v2[k, target]+sum((v1[k, l]@w1[l] for l in range(count)),
                                       np.zeros((nr, nr), complex))
        numerator -= w1[k]@v1[target, target]
        w2[k] = numerator/gap
    norm = sum((w.conj().T@w for w in w1), np.zeros((nr, nr), complex))
    w2[target] = -.5*norm
    h2 = v2[target, target].copy()
    for k in gaps:
        term = v1[target, k]@w1[k]
        h2 += .5*(term+term.conj().T)
    hs = (np.diag(energies[target]+rotation), v1[target, target], h2)
    return ((w0, w1, w2), hs, float(np.sqrt(np.linalg.norm(norm, 2))),
            float(np.linalg.norm(w2.reshape(count*nr, nr), 2)))


def fundamental_taylor_dipole_orders(operators, mode, lower_angular, upper_angular,
                                     direction_cosines, *, occupations=None,
                                     gap_tolerance_cm=.01,
                                     maximum_first_order_mixing=.2,
                                     maximum_second_order_mixing=.2,
                                     maximum_states=2000,
                                     maximum_bytes=256*1024**2):
    """Normalized Taylor amplitudes with both endpoint corrections and D''' .

    The finite oscillator closure is checked from both endpoints through two
    H1 insertions and one H2 insertion. Products are normal ordered before
    projection. The returned matrices use the input angular basis. Degenerate
    fundamentals/resonant polyads require a different retained-space owner.
    """
    if not isinstance(operators, NormalRovibOperators):
        raise TypeError("bare NormalRovibOperators required, not a dressed H31 field")
    for value in (gap_tolerance_cm, maximum_first_order_mixing, maximum_second_order_mixing, maximum_bytes):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("positive finite gap, mixing and memory budgets required")
    required = fundamental_taylor_basis(operators, mode, maximum_states=maximum_states,
                                       maximum_bytes=maximum_bytes)
    n = len(operators.frequencies_cm)
    states = required if occupations is None else _occupations(occupations, n)
    if len(states) > maximum_states or not set(required).issubset(states):
        raise ValueError("supplied oscillator basis lacks the required Taylor virtual closure")
    ground = (0,)*n
    fundamental = tuple(int(i == mode) for i in range(n))
    targets = (states.index(ground), states.index(fundamental))
    angular = [np.asarray(a, complex) for a in (lower_angular, upper_angular)]
    for a in angular:
        if (a.ndim != 3 or a.shape[0] != 3 or a.shape[1] != a.shape[2] or not a.shape[1]
                or not np.all(np.isfinite(a))
                or not np.allclose(a, a.conj().swapaxes(-1, -2), atol=1e-11, rtol=1e-11)):
            raise ValueError("three finite Hermitian square angular matrices required")
    nl, nu = (a.shape[1] for a in angular)
    count = len(states)
    if 16*(48*count**2+8*count**2*(nl**2+nu**2)+3*count**2*nl*nu) > maximum_bytes:
        raise MemoryError("Taylor H-W contraction exceeds working-set budget")
    cosines = np.asarray(direction_cosines, complex)
    if cosines.shape != (3, nl, nu) or not np.all(np.isfinite(cosines)):
        raise ValueError("finite common-frame direction-cosine matrices required")
    scalar = contract_normal_operators((operators.h30, operators.h40), states, maximum_bytes=maximum_bytes)
    c1 = contract_normal_operators(operators.c21, states, maximum_bytes=maximum_bytes)
    c2 = contract_normal_operators(operators.c31_bare, states, maximum_bytes=maximum_bytes)
    rs = [contract_normal_operators(r, states, maximum_bytes=maximum_bytes).reshape(3, 3, count, count)
          for r in operators.rotational_orders]
    ds = [contract_normal_operators(d, states, maximum_bytes=maximum_bytes) for d in operators.dipole_orders]
    energies = (np.asarray(states)+.5)@operators.frequencies_cm
    waves = []; hs = []; bases = []; mix1 = []; mix2 = []
    for target, a in zip(targets, angular):
        nr = a.shape[1]
        hrot = np.einsum("ab,akm,bml->kl", rs[0][:, :, 0, 0], a, a)
        er, u = np.linalg.eigh(hrot)
        ar = np.einsum("ik,akl,lj->aij", u.conj().T, a, u)
        v1 = scalar[0, :, :, None, None]*np.eye(nr)
        v1 = v1+np.einsum("aij,akl->ijkl", c1, ar)
        v1 += np.einsum("abij,akm,bml->ijkl", rs[1], ar, ar)
        v2 = scalar[1, :, :, None, None]*np.eye(nr)
        v2 = v2+np.einsum("aij,akl->ijkl", c2, ar)
        v2 += np.einsum("abij,akm,bml->ijkl", rs[2], ar, ar)
        for v in (v1, v2):
            if not np.allclose(v, v.conj().transpose(1, 0, 3, 2), atol=1e-10, rtol=1e-10):
                raise ValueError("Taylor Hamiltonian assembly is not Hermitian")
        ww, hh, first, second = _wave(energies, er, target, v1, v2, gap_tolerance_cm)
        if first > maximum_first_order_mixing or second > maximum_second_order_mixing:
            raise ValueError("Taylor mixing exceeds perturbative budget; use a retained coupled space")
        waves.append(ww); hs.append(tuple(u@h@u.conj().T for h in hh)); bases.append(u)
        mix1.append(first); mix2.append(second)
    cosines = np.einsum("ik,akl,lj->aij", bases[0].conj().T, cosines, bases[1])
    dipoles = [np.einsum("aij,akl->ijkl", d, cosines) for d in ds]
    def element(left, order, right):
        return np.einsum("ika,ijkl,jlb->ab", left.conj(), dipoles[order], right, optimize=True)
    l0, l1, l2 = waves[0]; u0, u1, u2 = waves[1]
    moments = (element(l0, 0, u0),
               element(l0, 1, u0)+element(l1, 0, u0)+element(l0, 0, u1),
               element(l0, 2, u0)+element(l1, 1, u0)+element(l0, 1, u1)
               +element(l2, 0, u0)+element(l1, 0, u1)+element(l0, 0, u2))
    moments = tuple(bases[0]@m@bases[1].conj().T for m in moments)
    return TaylorFundamentalDipoleOrders(*moments, sum(hs[0]), sum(hs[1]), max(mix1),
        hs[0], hs[1], max(mix2), count, operators.coordinate_kind)
