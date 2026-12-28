#!/usr/bin/env python3
"""Evaluate the signed-mode contractions for the linear H24 coefficients."""
from itertools import product
import socket

import mpmath as mp

from verify_aliev_co2_bending import analytic_trace, molecular_field


def beta_linear(omega, b, inertia, coriolis, cubic, quartic, target):
    """Return the coefficient of X^2 in the mean spacing of a mode multiplet."""
    n = len(omega)
    symplectic = mp.zeros(2*n)
    modes = mp.zeros(2*n)
    for i in range(n):
        symplectic[i, n+i], symplectic[n+i, i] = 1, -1
        modes[i, i] = modes[i, n+i] = 1
        modes[n+i, i], modes[n+i, n+i] = -mp.j, mp.j
    inverse_modes = modes**-1
    v = mp.matrix([2*b*d/w for d, w in zip(inertia, omega)])
    dj = sum(w*c*c/2 for w, c in zip(omega, v))
    r = mp.matrix([
        4*w*v[i]*(dj/b-b*b/w**2)
        + sum(f*v[j]*v[k]/2 for (l, j, k), f in cubic.items() if l == i)
        for i, w in enumerate(omega)
    ])
    x = coriolis[0]
    displacement4 = mp.matrix([-r[i]/w for i, w in enumerate(omega)])
    p3 = 2*b*mp.diag([1/w for w in omega])*x.T*v
    inertia_vector = mp.matrix([*inertia, *([0]*n)])
    dc = sum(di*ci for di, ci in zip(inertia, v))
    bx = mp.zeros(2*n)
    bx[:n, n:], bx[n:, :n] = -x, -x.T
    gamma0 = -2*b*inertia_vector
    g2 = [mp.matrix([*([0]*n), *(-z.T*v)]) for z in coriolis]
    g3 = mp.matrix([*(-x*p3), *([0]*n)])

    def symmetric_outer(v1, v2):
        return v1*v2.T+v2*v1.T

    h2 = 6*b*inertia_vector*inertia_vector.T
    h4 = -24*b*dc*inertia_vector*inertia_vector.T
    for (i, j, k), f in cubic.items():
        h2[i, j] += f*v[k]
        h4[i, j] += f*displacement4[k]
    for (i, j, k, m), f in quartic.items():
        h4[i, j] += f*v[k]*v[m]/2
    h3 = -4*b*dc*bx + 2*symmetric_outer(gamma0, g2[0])
    h4 += 2*symmetric_outer(gamma0, g3)
    for g in g2:
        h4 += 2*b*g*g.T
    d = {k: inverse_modes*(mp.j*symplectic*h)*modes
         for k, h in enumerate((2*b*bx, h2, h3, h4), start=1)}

    energies = [*omega, *(-w for w in omega)]
    center = omega[target[0]]
    if {i for i, e in enumerate(energies) if e == center} != set(target):
        raise ValueError("target must contain all modes at its positive harmonic frequency")

    def weight(indices):
        poles = sum(i in target for i in indices)
        if not poles:
            return 0
        gaps = [center-energies[i] for i in indices if i not in target]
        series = [mp.mpf(1)] + [mp.mpf(0)]*(poles-1)
        for gap in gaps:
            for degree in range(1, poles):
                series[degree] -= series[degree-1]/gap
        return series[-1]/mp.fprod(gaps)

    value = mp.mpf(0)
    for powers, fraction in (((4,), 1), ((1, 3), 1), ((2, 2), mp.mpf(1)/2),
                             ((1, 1, 2), 1), ((1, 1, 1, 1), mp.mpf(1)/4)):
        for indices in product(range(2*n), repeat=len(powers)):
            factor = mp.fprod(d[order][indices[i-1], indices[i]]
                              for i, order in enumerate(powers))
            if factor:
                value += fraction*weight(indices)*factor
    if abs(mp.im(value)) > mp.mpf('1e-40'):
        raise ArithmeticError("unexpected imaginary coefficient")
    return mp.re(value)/len(target)


def symmetric_entries(terms):
    from itertools import permutations

    return {key: value for indices, value in terms.items()
            for key in set(permutations(indices))}


def asymmetric_model_check():
    """Independent exact-symbol check with a nonzero induced momentum."""
    omega = list(map(mp.mpf, (1400, 2400, 700, 700)))
    b = mp.mpf("0.4")
    e = [mp.mpf("0.8"), mp.mpf("0.6")]
    orthogonal = (-e[1], e[0])
    inertia = [mp.sqrt(2*b/w)*axis for w, axis in zip(omega, e)] + [0, 0]
    x, y = mp.zeros(4), mp.zeros(4)
    for i, scale in enumerate(orthogonal):
        x[3, i] = scale*mp.sqrt(omega[i]/omega[3])
        x[i, 3] = -scale*mp.sqrt(omega[3]/omega[i])
        y[2, i], y[i, 2] = -x[3, i], -x[i, 3]
    cubic = symmetric_entries({(0, 2, 2): 135, (0, 3, 3): 135,
                               (1, 2, 2): -72, (1, 3, 3): -72})
    quartic = symmetric_entries({(0, 1, 2, 2): 38, (0, 1, 3, 3): 38})
    result = beta_linear(omega, b, inertia, (x, y), cubic, quartic, (2, 3))
    inverse_omega = mp.diag([1/w for w in omega])
    symplectic = mp.zeros(8)
    for i in range(4):
        symplectic[i, 4+i], symplectic[4+i, i] = 1, -1
    inertia_vector = mp.matrix(inertia)

    def exact_frequency(X):
        j = mp.sqrt(X)

        def stationary(q):
            return (sum(w*qi**2/2 for w, qi in zip(omega, q))
                    + b*X/(1+2*(inertia_vector.T*q)[0]
                            +2*b*sum(qi**2/w for qi,w in zip(q, omega))))

        def axial_gradient(q1, q2):
            return (mp.diff(lambda u: stationary(mp.matrix([u, q2, 0, 0])), q1),
                    mp.diff(lambda u: stationary(mp.matrix([q1, u, 0, 0])), q2))

        q1, q2 = mp.findroot(axial_gradient, (0, 0))
        q = mp.matrix([q1, q2, 0, 0])
        rot = b/(1+(inertia_vector.T*q)[0])**2
        u = x.T*q
        p = 2*rot*j*inverse_omega*u/(1+2*rot*(u.T*inverse_omega*u)[0])

        def energy(*coordinates):
            q, p = mp.matrix(coordinates[:4]), mp.matrix(coordinates[4:])
            v = sum(w*(qi**2+pi**2)/2 for w, qi, pi in zip(omega, q, p))
            v += sum(f*q[i]*q[k]*q[l]/6 for (i, k, l), f in cubic.items())
            v += sum(f*q[i]*q[k]*q[l]*q[m]/24 for (i, k, l, m), f in quartic.items())
            return (v + b*((j-(q.T*x*p)[0])**2+(q.T*y*p)[0]**2)
                    /(1+(inertia_vector.T*q)[0])**2)

        point = tuple(q)+tuple(p)
        hessian = mp.matrix([[mp.diff(energy, point,
                                      tuple((k == i)+(k == l) for k in range(8)))
                              for l in range(8)] for i in range(8)])
        values = mp.eig(mp.j*symplectic*hessian, left=False, right=False)
        bends = sorted(values, key=lambda z: abs(z-omega[2]))[:2]
        return mp.re(sum(bends))/2

    grid = [mp.mpf(i)/8 for i in range(8)]
    vandermonde = mp.matrix([[x**k for k in range(len(grid))] for x in grid])
    fitted = mp.lu_solve(vandermonde, mp.matrix([exact_frequency(x) for x in grid]))[2]
    if abs(fitted-result) > mp.mpf("1e-26"):
        raise ArithmeticError(f"Asymmetric model differs: {fitted} versus {result}")
    print(f"Asymmetric test model beta_t = {mp.nstr(result, 18)} cm^-1")



def main():
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Run numerical verification on Oracle")
    mp.mp.dps = 46
    field = molecular_field()
    ws, wa, wt = field["frequencies"]
    x, y = mp.zeros(4), mp.zeros(4)
    x[3, 1], x[1, 3] = mp.sqrt(wa/wt), -mp.sqrt(wt/wa)
    y[2, 1], y[1, 2] = -x[3, 1], -x[1, 3]
    f3 = symmetric_entries({(0, 0, 0): field["sss"], (0, 1, 1): field["saa"],
                            (0, 2, 2): field["stt"], (0, 3, 3): field["stt"]})
    f4 = symmetric_entries({(0, 0, 2, 2): field["sstt"], (0, 0, 3, 3): field["sstt"]})
    result = beta_linear([ws, wa, wt, wt], field["b"], [field["d"], 0, 0, 0],
                         (x, y), f3, f4, (2, 3))
    expected = sum(analytic_trace(field).values())
    if abs(result-expected) > mp.mpf("1e-36"):
        raise ArithmeticError(f"CO2 coefficient {result} differs from {expected}")
    print(f"CO2 beta_t = {mp.nstr(result, 18)} cm^-1")
    asymmetric_model_check()


if __name__ == "__main__":
    main()
