#!/usr/bin/env python3
"""Fixed audit of the direct inverse-star closure and its feasibility boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((ROOT/"packages").glob("*/src"))]
from matrix_trinity.hdc_inverse_arrowhead import inverse_hdc_arrowhead


def shift(d, g):
    return g*(g/(np.hypot(d/2, g)+d/2))


def projectors(u):
    return np.einsum("ia,ja->aij", u, u.conj())


def verify():
    diagnostics = []
    pair_errors = []
    for g in (.7, 1e-9):
        s = shift(2., g)
        r = inverse_hdc_arrowhead(0., [2.], [g], [0., 2.],
                                 energy_corrections_cm=[-s, s])
        c = np.sqrt((2+s)/(2+2*s))
        t = np.sqrt(s/(2+2*s))
        ref = np.array([[c, t], [-t, c]])
        pair_errors.append(dict(coupling=g,
            relative_reconstructed_coupling_error=float(abs(abs(r.effective_couplings_cm[0])-g)/g),
            projector_error=float(np.linalg.norm(projectors(r.rotation)-projectors(ref)))))
        diagnostics.append(r.diagnostics)

    # Arbitrarily many distinct gaps: prescribed poles from an independent
    # physical reference in THIS AUDIT ONLY, not inside the inverse solver.
    d = np.array([2., 3.5, 5., 7., 10., 14., 19., 25.])
    z = np.array([.4, .3j, .2, .1+.1j, -.12, -.08j, .04, .03j])
    h = np.diag(np.r_[0., d]).astype(complex)
    h[1:, 0], h[0, 1:] = z, z.conj()
    energies, ref = np.linalg.eigh(h)  # Independent reference only.
    many = inverse_hdc_arrowhead(0., d, z, energies)
    diagnostics.append(many.diagnostics)
    many_error = float(max(np.linalg.norm(a-b) for a, b in
                          zip(projectors(many.rotation), projectors(ref))))
    angles = np.linspace(.1, 1.2, len(h))
    gauge = np.diag(np.exp(1j*angles))
    changed = inverse_hdc_arrowhead(0., d, z*np.exp(1j*(angles[0]-angles[1:])), energies)
    covariance = float(max(np.linalg.norm(gauge.conj().T @ p @ gauge-q)
                           for p, q in zip(projectors(many.rotation), projectors(changed.rotation))))
    o = np.arange(h.size).reshape(h.shape)+1j*np.arange(h.size).reshape(h.shape).T
    tensor = np.stack((o, 1j*o.T))
    transformed = many.transform_property(tensor)
    sum_rule = float(np.max(abs(np.sum(abs(transformed)**2, axis=(-2, -1))
                               -np.sum(abs(tensor)**2, axis=(-2, -1)))))
    relative_sum_rule = sum_rule/float(np.max(np.sum(abs(tensor)**2, axis=(-2, -1))))

    shared = []
    for lam in (.1, .03, .01, .003):
        s, t = shift(2., .4*lam), shift(3., .3*lam)
        r = inverse_hdc_arrowhead(2., [0., 5.], [.4, .3], [0., 2., 5.],
                                 energy_corrections_cm=[-s, s-t, t])
        shared.append(dict(coupling_scale=lam,
            indirect_coefficient=float((r.rotation[2, 0]/r.rotation[1, 0]).real/lam**2)))
        diagnostics.append(r.diagnostics)

    rays = []
    for scale in (1e-3, 1e-6, 1e-9):
        frames = []
        for weights in ((1, 1, 1), (1, 2, 3), (3, 2, 1)):
            z = scale*np.array(weights)
            s = np.array([shift(gap, g) for gap, g in zip((1., 2., 3.), z)])
            r = inverse_hdc_arrowhead(4., [3., 2., 1.], z, [4., 3., 2., 1.],
                                     energy_corrections_cm=np.r_[sum(s), -s])
            frames.append(projectors(r.rotation))
            diagnostics.append(r.diagnostics)
        rays.append(dict(step=scale, projector_span=float(max(
            np.linalg.norm(frames[i][a]-frames[j][a]) for i in range(3)
            for j in range(i) for a in range(4)))))

    s = shift(2., .3)
    dark = inverse_hdc_arrowhead(0., [2., 5.], [.3, 0.], [0., 2., 5.],
                                energy_corrections_cm=[-s, s, 0.])
    dark_error = float(np.linalg.norm(dark.projector([2])-np.diag([0., 0., 1.])))

    # Counterexample: pair-summed scalar prescriptions need not interlace,
    # even near a nondegenerate limiting full matrix. Never clip or tune them.
    rejected = []
    for step in (1e-3, 1e-6, 1e-9):
        small, big = shift(step, step), shift(2., 1.)
        try:
            inverse_hdc_arrowhead(0., [-step, 2.], [step, 1.], [0., -step, 2.],
                                 energy_corrections_cm=[small-big, -small, big])
        except ValueError as error:
            rejected.append(dict(step=step, reason=str(error)))
        else:
            raise RuntimeError("infeasible prescribed star spectrum was accepted")
    if not (many_error < 1e-10 and covariance < 1e-12 and dark_error == 0
            and relative_sum_rule < 1e-12
            and rays[-1]["projector_span"] < 1e-7
            and abs(shared[-1]["indirect_coefficient"]-.012) < 1e-7
            and max(v["projector_error"] for v in pair_errors) < 1e-12):
        raise RuntimeError("inverse arrowhead audit failed")
    module = ROOT/"packages/matrix-trinity/src/matrix_trinity/hdc_inverse_arrowhead.py"
    return dict(status="direct_star_closure_verified_general_hdc_closure_unresolved",
        physical_eigensolver_in_solver=False, transport_in_solver=False,
        pair_checks=pair_errors, nine_state_reference_projector_error=many_error,
        phase_covariance_error=covariance, tensor_strength_sum_absolute_error=sum_rule,
        tensor_strength_sum_relative_error=relative_sum_rule,
        shared_path_limit=.012, shared_path_scan=shared,
        decoupling_scan=rays, exact_dark_projector_error=dark_error,
        infeasible_pair_summed_spectra=rejected,
        maximum_unitarity_defect=max(d["unitarity_frobenius"] for d in diagnostics),
        maximum_normalized_energy_residual=max(d["normalized_prescribed_energy_residual"] for d in diagnostics),
        source_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
        verification_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy_version=np.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2))
