"""Microbenchmarks, not end-to-end optimization timings (one BLAS thread).

Run from the repository root with PYTHONPATH containing packages/*/src.
Prints JSON; no calculation files or persistent runtime caches are written.
"""
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from matrix_oracle.special_primitives import contact_chart_primitives, _contact_topology
from matrix_smith.evaluation import compiled_gic_primitive_csr, _compiled_gic_topology_plan
from matrix_smith.models import GICPrimitive


def contact_run(n):
    fragments = tuple(SimpleNamespace(atoms=(3*i+1, 3*i+2, 3*i+3)) for i in range(n))
    bonds = tuple(edge for i in range(n) for edge in ((3*i+1, 3*i+2), (3*i+1, 3*i+3)))
    xyz = np.vstack([np.array([[0., 0., 0.], [.9, 0., 0.], [-.3, .8, 0.]]) + [3*i, 0, 0]
                     for i in range(n)])
    contacts = tuple(SimpleNamespace(
        endpoint_a=SimpleNamespace(kind="ATOM", identifier=str(3*i+2)),
        endpoint_b=SimpleNamespace(kind="ATOM", identifier=str(3*i+4))) for i in range(n-1))
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        topology = _contact_topology(fragments, bonds)
        count = sum(len(tuple(contact_chart_primitives(c, fragments, bonds, xyz,
                         _topology=topology))) for c in contacts)
        elapsed.append(perf_counter() - start)
    return dict(stage="oracle_contact_support", atoms=3*n, contacts=n-1,
                primitives=count, seconds=median(elapsed))


def smith_run(n):
    primitives = tuple(GICPrimitive(str(i), str(i), "STRETCH", "R", (i+1, i+2))
                       for i in range(n))
    xyz = np.zeros((n+1, 3))
    xyz[:, 0] = np.arange(n+1) * 1.4
    _compiled_gic_topology_plan.cache_clear()
    start = perf_counter()
    compiled_gic_primitive_csr(primitives, xyz)
    cold = perf_counter() - start
    elapsed = []
    for _ in range(9):
        start = perf_counter()
        compiled_gic_primitive_csr(primitives, xyz)
        elapsed.append(perf_counter() - start)
    return dict(stage="smith_native_csr", primitives=n, cold_seconds=cold,
                warm_seconds=median(elapsed))


if __name__ == "__main__":
    results = [contact_run(n) for n in (100, 500, 2500)]
    results.extend(smith_run(n) for n in (100, 1000, 10000))
    print(json.dumps(results, indent=2))
