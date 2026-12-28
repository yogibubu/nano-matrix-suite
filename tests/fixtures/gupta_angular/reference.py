"""Ag cluster potential: Gupta plus a three-body angular term (eV, angstrom).

E = sum_i [ A sum_j exp(-p (r/r0-1)) - xi sqrt(sum_j exp(-2q (r/r0-1))) ]
  + sum_i sum_{j<k} f(r_ij) f(r_ik) h(cos theta_jik)

f: quintic switch, 1 below 1.15 r0 and 0 above 1.33 r0.
h(c) = cubic through (c, W) for c = 0.5, 0, -0.5, -1
     + K c^2 (c^2 - 1/4)^2 (c + 1)

Fitted to make the Ag20 tetrahedron the lowest isomer found. Not validated for
other sizes: for Ag38 a close-packed isomer lies 0.41 eV below the truncated
octahedron. Not for Au.
"""
import numpy as np

A, XI, P, Q, R0 = 0.0611, 0.700, 10.93, 3.14, 2.940
W = (-0.00536, 0.01975, -0.00369, -0.20182)   # h at 60, 90, 120, 180 deg (eV)
K = 3.523                                      # non-fcc angle penalty (eV)
R_ON, R_OFF = 1.15, 1.33                       # in units of R0

_C = np.linalg.solve(np.vander([0.5, 0.0, -0.5, -1.0], 4, increasing=True), W)


def _h(c):
    s = c * c - 0.25
    value = K * c**2 * s**2 * (c + 1) + _C[0] + c * (_C[1] + c * (_C[2] + c * _C[3]))
    slope = (K * (2 * c * s**2 * (c + 1) + 4 * c**3 * s * (c + 1) + c**2 * s**2)
             + _C[1] + c * (2 * _C[2] + 3 * c * _C[3]))
    return value, slope


def energy_gradient(x):
    """Energy (eV) and gradient (eV/angstrom) of coordinates x, shape (n, 3)."""
    x = np.asarray(x, float).reshape(-1, 3)
    n = len(x)
    d = x[None, :, :] - x[:, None, :]                    # d[i, j] = x_j - x_i
    r = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(r, np.inf)
    u = d / r[..., None]
    rep = A * np.exp(-P * (r / R0 - 1))
    hop = np.exp(-2 * Q * (r / R0 - 1))
    band = np.sqrt(hop.sum(1))
    energy = rep.sum() - XI * band.sum()
    # pair[i, j]: derivative of the energy of centre i with respect to d[i, j]
    radial = -P / R0 * rep + XI * Q / R0 * hop / band[:, None]
    pair = radial[..., None] * u
    for i in range(n):
        nb = np.flatnonzero(r[i] < R_OFF * R0)
        if len(nb) < 2:
            continue
        ri, ui = r[i, nb], u[i, nb]
        t = np.clip((ri / R0 - R_ON) / (R_OFF - R_ON), 0, 1)
        f = 1 - t**3 * (10 - 15 * t + 6 * t * t)
        df = -30 * t * t * (1 - t)**2 / ((R_OFF - R_ON) * R0)
        c = ui @ ui.T
        h, dh = _h(c)
        ff = np.outer(f, f)
        np.fill_diagonal(ff, 0)
        energy += 0.5 * np.sum(ff * h)
        fh = np.outer(df, f) * h
        np.fill_diagonal(fh, 0)
        grad = fh.sum(1)[:, None] * ui
        m = ff * dh / ri[:, None]
        grad += m @ ui - (m * c).sum(1)[:, None] * ui
        pair[i, nb] += grad
    gradient = pair.sum(0) - pair.sum(1)
    return energy, gradient
