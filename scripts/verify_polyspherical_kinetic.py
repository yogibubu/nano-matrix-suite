#!/usr/bin/env python3
"""Bounded independent algebra qualification; run on an approved compute host."""
import argparse
import hashlib
import inspect
import json
import platform
import time
from pathlib import Path

import numpy as np
from matrix_trinity.polyspherical_kinetic import BondFixedKinetic
from matrix_dvr.full_metric import (
    KINETIC_CM_AMU_ANGSTROM2,
    cartesian_internal_rotation_metric_grid,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    host = platform.node()
    if not (host.startswith('Mac-2.') or host.startswith('oracle')):
        raise RuntimeError('Run numerical qualification only on MAC-STUDIO or Oracle')
    rng = np.random.default_rng(20261121)
    results = []
    for atoms in (3, 4, 6, 8, 12):
        start = time.perf_counter()
        # Both branched and chain edges, no equal-mass simplification.
        edges = [(int(rng.integers(child)), child) for child in range(1, atoms)]
        masses = rng.uniform(1, 20, atoms)
        model = BondFixedKinetic(edges, masses)
        b, d = model.bonds, model.dimension
        q = np.empty((7, d))
        q[:, :b] = rng.uniform(.8, 1.8, (len(q), b))
        q[:, b:2*b-1] = rng.uniform(.6, 2.5, (len(q), b-1))
        q[:, 2*b-1:] = rng.uniform(-np.pi, np.pi, (len(q), b-2))
        x, jac = model.geometry(q)
        independent = cartesian_internal_rotation_metric_grid(x, masses, jac)
        B = model.gradient(q)
        gram = np.einsum('paj,j,pbj->pab', B, 1/np.repeat(masses, 3), B)
        target = independent['kinetic_cm']/KINETIC_CM_AMU_ANGSTROM2
        sop = model.metric_sop()
        assembled = np.zeros_like(gram)
        for (a, c), value in sop.items():
            assembled[:, a, c] = assembled[:, c, a] = value.evaluate(q)
        sop_error = np.max(np.abs(assembled-gram))/np.max(np.abs(gram))
        metric_error = np.max(np.abs(gram-target))/np.max(np.abs(target))
        inverse_error = 0.
        for k, xyz in enumerate(x):
            rot = np.cross(np.eye(3)[:, None, :], xyz[None]).transpose(1, 2, 0)
            full = np.concatenate((jac[k], rot), axis=-1).reshape(3*atoms, d+3)
            inverse_error = max(inverse_error, np.max(np.abs(B[k]@full-np.eye(d+3))))
        _, logdet = np.linalg.slogdet(independent['covariant_metric'])
        volume_constant = .5*logdet-model.log_volume(q)
        volume_error = np.ptp(volume_constant)
        # Central geometry derivatives are independent of the analytic Jacobian.
        fd_error = 0.
        for coordinate in range(d):
            dq = np.zeros(d)
            dq[coordinate] = 2e-6
            plus = model.geometry(q+dq)[0]
            minus = model.geometry(q-dq)[0]
            fd_error = max(fd_error, np.max(np.abs((plus-minus)/(4e-6)-jac[..., coordinate])))
        record = dict(atoms=atoms, modes=d, edges=edges,
                      metric_relative_error=float(metric_error),
                      sop_relative_error=float(sop_error),
                      inverse_jacobian_error=float(inverse_error),
                      log_volume_constant_range=float(volume_error),
                      geometry_fd_error=float(fd_error),
                      upper_metric_entries=len(sop),
                      scalar_product_terms=sum(len(s.terms) for s in sop.values()),
                      elapsed_seconds=time.perf_counter()-start)
        record['passed'] = bool(metric_error < 2e-11 and sop_error < 2e-12
                                and inverse_error < 2e-11 and volume_error < 2e-10
                                and fd_error < 2e-8)
        results.append(record)
        print(json.dumps(record), flush=True)
    report = dict(host=host, protocol='bond-fixed-exact-sop-algebra.v1',
                  passed=all(r['passed'] for r in results), results=results)
    report['implementation_sha256'] = hashlib.sha256(Path(inspect.getfile(BondFixedKinetic)).read_bytes()).hexdigest()
    report['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
