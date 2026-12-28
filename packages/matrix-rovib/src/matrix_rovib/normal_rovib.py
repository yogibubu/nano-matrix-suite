"""Bare normal-coordinate rovibrational Taylor blocks and leading H31 contact.

All derivatives are raw derivatives in dimensionless normal coordinates, in
cm^-1 (Hamiltonian/metric) or debye (dipole). The full flattened Podolsky
Hamiltonian is used. Real molecular jets must be qualified by their acquisition
and Eckart owners before entering this operator layer; this module performs no
geometric re-embedding or electronic acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import factorial

import numpy as np

from ._rovib_ladder import LadderPolynomial, ladder_polynomial_from_qp


def _array(value, shape, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError(f"real {name} derivatives required")
    a = np.array(raw.real, float, copy=True)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"finite real {name} with shape {shape} required")
    return a


def _symmetric(a, pairs, name):
    if any(not np.allclose(a, a.swapaxes(i, j), atol=1e-12, rtol=1e-12) for i, j in pairs):
        raise ValueError(f"symmetric raw derivative indices required for {name}")


def _hermitian(poly):
    residual = poly + poly.adjoint().scaled(-1)
    scale = max((abs(v) for v in poly.terms.values()), default=0.)
    if max((abs(v) for v in residual.terms.values()), default=0.) > 1e-11*max(1., scale):
        raise ValueError("Hermitian normal-coordinate operators required")


@dataclass(frozen=True)
class NormalRovibOperators:
    frequencies_cm: np.ndarray
    h30: LadderPolynomial
    h40: LadderPolynomial
    c21: tuple[LadderPolynomial, ...]
    c31_bare: tuple[LadderPolynomial, ...]
    rotational_orders: tuple[tuple[LadderPolynomial, ...], ...]
    dipole_orders: tuple[tuple[LadderPolynomial, ...], ...]
    coordinate_kind: str
    provenance: str

    def __post_init__(self):
        w = np.array(self.frequencies_cm, float, copy=True)
        if w.ndim != 1 or not len(w) or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("positive finite normal frequencies required")
        if self.coordinate_kind not in ("curvilinear-normal", "rectilinear-watson") or not self.provenance.strip():
            raise ValueError("explicit coordinate kind and field provenance required")
        if (len(self.c21) != 3 or len(self.c31_bare) != 3
                or len(self.rotational_orders) != 3 or any(len(r) != 9 for r in self.rotational_orders)
                or len(self.dipole_orders) != 3 or any(len(d) != 3 for d in self.dipole_orders)):
            raise ValueError("three complete rotational and dipole Taylor orders required")
        for poly in (self.h30, self.h40, *self.c21, *self.c31_bare,
                     *(p for r in self.rotational_orders for p in r),
                     *(p for d in self.dipole_orders for p in d)):
            self.h30._compatible(poly)
            _hermitian(poly)
        if self.h30.mode_count != len(w):
            raise ValueError("mode count differs from the operator coordinate identity")
        if any(any(any(exponents) for exponents in key)
               for poly in self.rotational_orders[0] for key in poly.terms):
            raise ValueError("equilibrium R0 must contain only constant oscillator operators")
        w.setflags(write=False)
        object.__setattr__(self, "frequencies_cm", w)

    @property
    def coordinate_id(self):
        return self.h30.coordinate_id

    @property
    def stage(self):
        return "bare-normal-coordinate-taylor"


def curvilinear_normal_operators(frequencies_cm, cubic_cm, quartic_cm,
                               full_metric_derivatives_cm, dipole_derivatives_debye,
                               *, podolsky_cm, coordinate_id, provenance,
                               maximum_terms=100000, maximum_contractions=1000000):
    """Assemble H30/H40, bare H21/H31, R0/R1/R2 and D0/D1/D2 orders.

    Supply full G0,G1,G2, including the mixed vibration--rotation block.
    Dipole input is d,d',d'',d''' (four arrays); the *perturbative* dipole
    orders are (d+d'q), d''qq/2 and d'''qqq/6. podolsky_cm is the leading
    scalar correction, not another potential surface. No effective H31 or
    previously dressed field may be inserted here.
    """
    w = np.asarray(frequencies_cm, float)
    if w.ndim != 1 or not len(w) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("positive finite normal frequencies required")
    n = len(w)
    f3 = _array(cubic_cm, (n,)*3, "F3")
    f4 = _array(quartic_cm, (n,)*4, "F4")
    _symmetric(f3, ((0, 1), (1, 2)), "F3")
    _symmetric(f4, ((0, 1), (1, 2), (2, 3)), "F4")
    if len(full_metric_derivatives_cm) != 3 or len(dipole_derivatives_debye) != 4:
        raise ValueError("complete G0/G1/G2 and d/d'/d''/d''' required")
    gg = tuple(_array(g, (n+3, n+3)+(n,)*r, f"G{r}")
               for r, g in enumerate(full_metric_derivatives_cm))
    dd = tuple(_array(d, (3,)+(n,)*r, f"dipole derivative {r}")
               for r, d in enumerate(dipole_derivatives_debye))
    for r, g in enumerate(gg):
        _symmetric(g, ((0, 1), *((i, i+1) for i in range(2, r+1))), f"G{r}")
    for r, d in enumerate(dd):
        _symmetric(d, tuple((i, i+1) for i in range(1, r)), f"dipole derivative {r}")
    if (not np.allclose(gg[0][:n, :n], np.diag(w), atol=1e-10, rtol=1e-12)
            or np.any(abs(gg[0][:n, n:]) > 1e-10)
            or np.min(np.linalg.eigvalsh(gg[0][n:, n:])) <= 0):
        raise ValueError("normal scaling, zero equilibrium mixed metric and a positive nonlinear-rotor metric required")
    if not np.isfinite(podolsky_cm):
        raise ValueError("explicit finite Podolsky scalar required")
    budgets = dict(maximum_terms=maximum_terms, maximum_contractions=maximum_contractions)
    def poly(terms):
        return ladder_polynomial_from_qp(n, terms, coordinate_id=coordinate_id, **budgets)
    def qword(ids):
        return tuple(("q", i) for i in ids)
    h30 = [(f3[ids]/6, qword(ids)) for ids in product(range(n), repeat=3) if f3[ids]]
    h40 = [(f4[ids]/24, qword(ids)) for ids in product(range(n), repeat=4) if f4[ids]]
    h40.append((podolsky_cm, ()))
    for i, j, k in product(range(n), repeat=3):
        if gg[1][i, j, k]:
            h30.append((gg[1][i, j, k]/2, (("p", i), ("q", k), ("p", j))))
    for i, j, k, l in product(range(n), repeat=4):
        if gg[2][i, j, k, l]:
            h40.append((gg[2][i, j, k, l]/4, (("p", i), ("q", k), ("q", l), ("p", j))))
    cs = []
    for order in (1, 2):
        components = []
        for a in range(3):
            terms = []
            for i in range(n):
                for ids in product(range(n), repeat=order):
                    c = gg[order][(i, n+a)+ids]/(2*factorial(order))
                    if c:
                        terms += [(c, (("p", i),)+qword(ids)),
                                  (c, qword(ids)+(("p", i),))]
            components.append(poly(terms))
        cs.append(tuple(components))
    rs = []
    for order in range(3):
        rs.append(tuple(poly([(gg[order][(n+a, n+b)+ids]/(2*factorial(order)), qword(ids))
                              for ids in product(range(n), repeat=order)
                              if gg[order][(n+a, n+b)+ids]])
                        for a in range(3) for b in range(3)))
    ds = []
    for orders in ((0, 1), (2,), (3,)):
        ds.append(tuple(poly([(dd[r][(a,)+ids]/factorial(r), qword(ids))
                              for r in orders for ids in product(range(n), repeat=r)
                              if dd[r][(a,)+ids]]) for a in range(3)))
    return NormalRovibOperators(w, poly(h30), poly(h40), *cs, tuple(rs), tuple(ds),
                               "curvilinear-normal", provenance)


def rectilinear_watson_metric_jets(frequencies_cm, inverse_inertia_derivatives_cm, zeta):
    """Full G0/G1/G2 from Gvv=Omega+Z^T mu Z, Gvr=-Z^T mu, Grr=mu.

    zeta[a,k,i] enters pi_a=sum_ki zeta[a,k,i]*sqrt(w_i/w_k)*q_k p_i.
    The second vibrational metric is retained: it generates pi^T mu0 pi/2.
    """
    w = np.asarray(frequencies_cm, float)
    if w.ndim != 1 or not len(w) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("positive finite frequencies required")
    n = len(w)
    if len(inverse_inertia_derivatives_cm) != 3:
        raise ValueError("mu0, mu1, mu2 required")
    mu = tuple(_array(m, (3, 3)+(n,)*r, f"mu{r}") for r, m in enumerate(inverse_inertia_derivatives_cm))
    for r, m in enumerate(mu):
        _symmetric(m, ((0, 1), *((i, i+1) for i in range(2, r+1))), f"mu{r}")
    zeta = _array(zeta, (3, n, n), "zeta")
    if not np.allclose(zeta, -zeta.swapaxes(1, 2), atol=1e-12, rtol=1e-12):
        raise ValueError("antisymmetric Coriolis zeta tensors required")
    z = zeta.swapaxes(1, 2)*np.sqrt(w[:, None]/w[None, :])[None, ...]
    g0 = np.zeros((n+3, n+3)); g0[:n, :n] = np.diag(w); g0[n:, n:] = mu[0]
    g1 = np.zeros((n+3, n+3, n)); g1[n:, n:] = mu[1]
    g1[:n, n:] = -np.einsum("aik,ab->ibk", z, mu[0])
    g1[n:, :n] = g1[:n, n:].swapaxes(0, 1)
    g2 = np.zeros((n+3, n+3, n, n)); g2[n:, n:] = mu[2]
    vv = np.einsum("aik,ab,bjl->ijkl", z, mu[0], z)
    g2[:n, :n] = vv+vv.swapaxes(2, 3)
    g2[:n, n:] = -(np.einsum("aik,abl->ibkl", z, mu[1])
                            + np.einsum("ail,abk->ibkl", z, mu[1]))
    g2[n:, :n] = g2[:n, n:].swapaxes(0, 1)
    return g0, g1, g2


def rectilinear_watson_operators(frequencies_cm, cubic_cm, quartic_cm,
                               inverse_inertia_derivatives_cm, zeta, dipole_derivatives_debye,
                               *, coordinate_id, provenance, **budgets):
    jets = rectilinear_watson_metric_jets(frequencies_cm, inverse_inertia_derivatives_cm, zeta)
    result = curvilinear_normal_operators(frequencies_cm, cubic_cm, quartic_cm, jets,
        dipole_derivatives_debye, podolsky_cm=-np.trace(jets[0][-3:, -3:])/8,
        coordinate_id=coordinate_id, provenance=provenance, **budgets)
    return replace(result, coordinate_kind="rectilinear-watson")
