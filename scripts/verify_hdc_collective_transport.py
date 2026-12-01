#!/usr/bin/env python3
"""Research audit of collective spectral transport, not a direct HDC closure.

The transport uses trace polynomials and linear solves, without a physical
eigensolver. eigh is an independent endpoint reference only. The polynomial
formula assumes a SIMPLE spectrum throughout the specified homotopy. This
small-system audit is not a numerically scalable production implementation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def generator(k, derivative):
    n = len(k)
    scale = max(float(np.max(abs(k-k.trace()/n*np.eye(n)))),
                float(np.max(abs(derivative))))
    if scale == 0:
        raise ValueError("the simple-spectrum domain excludes an all-degenerate matrix")
    k = (k-k.trace()/n*np.eye(n))/scale
    derivative = derivative/scale
    liouville = np.kron(np.eye(n), k)-np.kron(k.T, np.eye(n))
    square = liouville @ liouville
    m = n*(n-1)//2
    # Q(x)=product_{a<b}(x-(E_a-E_b)^2), Newton identities from traces.
    # No characteristic roots or spectrum-based resonance cutoff is used.
    traces = []
    power = np.eye(n*n, dtype=complex)
    for j in range(1, m+1):
        power = power @ square
        traces.append(float(np.trace(power).real/2))
    descending = [1.]
    for j in range(1, m+1):
        descending.append(-sum(descending[j-r]*traces[r-1]
                               for r in range(1, j+1))/j)
    ascending = descending[::-1]
    if m == 0:
        return np.zeros_like(k)
    if ascending[0] == 0 or not np.isfinite(ascending[0]):
        raise ValueError("singular or unrepresentable simple-spectrum polynomial")
    coefficients = -np.array(ascending[1:])/ascending[0]
    poly = coefficients[-1]*np.eye(n*n, dtype=complex)
    for coefficient in coefficients[-2::-1]:
        poly = poly @ square + coefficient*np.eye(n*n)
    inverse = liouville @ poly
    a = -(inverse @ derivative.reshape(-1, order="F")).reshape((n, n), order="F")
    return .5*(a-a.conj().T)


def transport(diagonal, coupling, steps):
    n = len(diagonal)
    u = np.eye(n, dtype=complex)
    base = np.diag(diagonal).astype(complex)
    h = 1/steps
    for j in range(steps):
        a = generator(base+(j+.5)*h*coupling, coupling)
        # One common Cayley rotation. No pair ordering or column phase fixing.
        u = np.linalg.solve(np.eye(n)-h*a/2, (np.eye(n)+h*a/2) @ u)
    return u


def projectors(u):
    return np.einsum("ia,ja->aij", u, u.conj())


def reference_error(diagonal, coupling, u):
    _, ref = np.linalg.eigh(np.diag(diagonal)+coupling)  # Audit only.
    rows, cols = linear_sum_assignment(-abs(ref.conj().T @ u)**2)
    matched = u[:, cols[np.argsort(rows)]]
    return float(max(np.linalg.norm(a-b) for a, b in
                     zip(projectors(ref), projectors(matched))))


def verify():
    diagonal = np.array([0., 2., 5.])
    coupling = np.array([[0., .4, .15j], [.4, 0., .3], [-.15j, .3, 0.]])
    convergence = []
    for steps in (32, 64, 128):
        u = transport(diagonal, coupling, steps)
        convergence.append(dict(steps=steps,
            projector_error=reference_error(diagonal, coupling, u),
            unitarity_error=float(np.linalg.norm(u.conj().T @ u-np.eye(3)))))

    # The previously failed rays, with fixed labels from the same diagonal seed.
    diagonal4 = np.array([4., 3., 2., 1.])
    scan = []
    for t in (1e-3, 1e-6, 1e-9):
        frames, errors = [], []
        for weights in ((1, 1, 1), (1, 2, 3), (3, 2, 1)):
            v = np.zeros((4, 4), complex)
            v[1:, 0] = t*np.array(weights)
            v[0, 1:] = v[1:, 0]
            u = transport(diagonal4, v, 32)
            frames.append(projectors(u))
            errors.append(reference_error(diagonal4, v, u))
        scan.append(dict(step=t, between_ray_projector_span=float(max(
            np.linalg.norm(frames[i][a]-frames[j][a])
            for i in range(3) for j in range(i) for a in range(4))),
            maximum_reference_error=max(errors)))

    # Exact integrated two-state generator: atan, not a residual eigensolve.
    d, g = 2., .7
    angle = .5*np.arctan2(2*g, d)
    exact_pair = np.array([[np.cos(angle), np.sin(angle)],
                           [-np.sin(angle), np.cos(angle)]])
    pair_v = np.array([[0., g], [g, 0.]])
    pair_u = transport(np.array([0., d]), pair_v, 128)
    pair_error = float(np.linalg.norm(pair_u-exact_pair))
    if not (convergence[-1]["projector_error"] < convergence[0]["projector_error"]/10
            and scan[-1]["between_ray_projector_span"] < 1e-7
            and max(c["unitarity_error"] for c in convergence) < 1e-12
            and pair_error < 1e-5):
        raise RuntimeError("collective transport audit failed")
    return dict(status="collective_transport_verified_on_gapped_homotopies_not_static_hdc_closure",
        mechanical_eigensolver_in_transport=False,
        globally_algebraic_occupation_closure=False,
        initial_spectrum_and_projectors_required=True,
        simple_spectrum_assumption=True,
        continuous_transport_reference=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy_version=np.__version__, three_state_convergence=convergence,
        nondegenerate_decoupling_scan=scan,
        two_state_finite_step_error=pair_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2))
