"""Leading H31 coefficients as literal sums over molecular mode indices.

No contact generator, oscillator basis, or fitted interaction is an input.
The returned real arrays multiply i times Weyl-ordered signed ladder triples.
q=(a†+a)/sqrt(2), p=i(a†-a)/sqrt(2); energies are cm^-1.
"""
from dataclasses import dataclass

import numpy as np

from .quartic_beta import _force


@dataclass(frozen=True)
class AlgebraicH31Coefficients:
    words: np.ndarray
    signs: np.ndarray
    direct_imaginary_cm: np.ndarray
    induced_imaginary_cm: np.ndarray

    @property
    def total_imaginary_cm(self):
        return self.direct_imaginary_cm + self.induced_imaginary_cm


def _input(value, shape, name):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"finite {name} with shape {shape} required")
    return a


def _targets(words, signs, n):
    words, signs = np.asarray(words), np.asarray(signs)
    if (words.ndim != 2 or words.shape[1] != 3 or signs.shape != words.shape
            or words.dtype.kind not in 'iu' or signs.dtype.kind not in 'iu'
            or np.any(words < 0) or np.any(words >= n)
            or not np.isin(signs, (-1, 1)).all()):
        raise ValueError("mode triples and corresponding +/-1 ladder signs required")
    return words.astype(np.int64, copy=True), signs.astype(np.int64, copy=True)


def _force3(f, i, j, k):
    a, b, c = sorted((i, j, k))
    return f[c*(c+1)*(c+2)//6+b*(b+1)//2+a]


def _weight(a, b, tolerance):
    # Ratios on retained monomials are exactly zero, without division.
    ea, eb = float(abs(a) > tolerance), float(abs(b) > tolerance)
    return ((1-ea/2)/b if eb else 0.) - ((1-eb/2)/a if ea else 0.)


def _prepare(frequencies_cm, cubic_cm, words, signs, tolerance):
    w = np.array(frequencies_cm, dtype=float, copy=True)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("positive finite harmonic frequencies required")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive finite resonance tolerance required")
    targets, signs = _targets(words, signs, len(w))
    return w, _force(cubic_cm, len(w), 3), targets, signs


def rectilinear_h31_algebraic(frequencies_cm, cubic_cm, coriolis,
        inertia, inertia_first, kinetic_constant, words, signs, *,
        resonance_tolerance_cm=.01):
    """Direct and induced signed-triple coefficients in a nonlinear rectilinear Eckart frame.

    inertia is the three principal equilibrium moments, inertia_first[i,a,b]
    their raw derivatives with respect to dimensionless q_i, and
    kinetic_constant=hbar^2/(hc) in the corresponding mass/length units.
    coriolis[a,j,i] enters pi_a=zeta[a,j,i]*sqrt(w_i/w_j)*q_j*p_i.
    +1 denotes creation and -1 annihilation. Every supplied cubic is retained.
    Only requested triples are evaluated: workspace does not grow with an
    auxiliary vibrational basis.
    """
    w, f, words, signs = _prepare(frequencies_cm, cubic_cm, words, signs,
                                resonance_tolerance_cm)
    n = len(w)
    z = _input(coriolis, (3, n, n), 'Coriolis constants')
    ii = _input(inertia, (3,), 'principal moments')
    di = _input(inertia_first, (n, 3, 3), 'first inertia derivatives')
    if (np.any(ii <= 0) or not np.isfinite(kinetic_constant) or kinetic_constant <= 0
            or not np.allclose(z, -z.swapaxes(1, 2), rtol=0, atol=1e-12)
            or not np.allclose(di, di.swapaxes(1, 2), rtol=1e-12, atol=1e-12)):
        raise ValueError("positive moments, positive conversion, antisymmetric zeta and symmetric inertia derivatives required")
    direct = np.zeros((len(words), 3))
    induced = np.zeros_like(direct)
    for row, (ids, ss) in enumerate(zip(words, signs)):
        for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            i, j, k = ids[list(perm)]; s, t, u = ss[list(perm)]
            for axis in range(3):
                direct[row, axis] += kinetic_constant*s/(12*np.sqrt(2)*ii[axis])*sum(
                    (di[k, b, axis]*z[b, j, i]*np.sqrt(w[i]/w[j])
                     +di[j, b, axis]*z[b, k, i]*np.sqrt(w[i]/w[k]))/ii[b]
                    for b in range(3))
                for ell in range(n):
                    for eps in (-1, 1):
                        a = eps*w[ell]+s*w[i]+t*w[j]
                        b = -eps*w[ell]+u*w[k]
                        induced[row, axis] += (
                            kinetic_constant/(24*np.sqrt(2)*ii[axis])
                            *_force3(f, ell, i, j)*z[axis, k, ell]
                            *(np.sqrt(w[ell]/w[k])+eps*u*np.sqrt(w[k]/w[ell]))
                            *_weight(a, b, resonance_tolerance_cm))
    if not np.isfinite(direct).all() or not np.isfinite(induced).all():
        raise ArithmeticError("nonfinite algebraic H31 result")
    return AlgebraicH31Coefficients(words, signs, direct, induced)


def h31_normal_coefficients(result, mode_count):
    """Collect a complete triple bank for the independent operator comparison.

    This conversion is not part of the molecular calculation. Weyl-to-normal
    conversion is explicit: a single creation/annihilation contraction has
    coefficient 1/2. It also retains the induced linear ladder terms.
    """
    bank = [dict() for _ in range(3)]
    for ids, signs, values in zip(result.words, result.signs, result.total_imaginary_cm):
        r = [0]*mode_count; s = [0]*mode_count
        for i, sign in zip(ids, signs):
            (r if sign == 1 else s)[i] += 1
        terms = [(tuple(r), tuple(s), 1.)]
        for i in range(mode_count):
            if r[i] and s[i]:
                rr, ss = r.copy(), s.copy(); rr[i] -= 1; ss[i] -= 1
                terms.append((tuple(rr), tuple(ss), .5*r[i]*s[i]))
        for rr, ss, factor in terms:
            for axis, value in enumerate(values):
                key = (rr, ss)
                bank[axis][key] = bank[axis].get(key, 0j)+1j*factor*value
    return bank
