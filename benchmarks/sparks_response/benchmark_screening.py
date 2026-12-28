"""Compare identical complex and doubled-real response solves on a compute host."""

import argparse
import json
import platform
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from matrix_sparks.continuum.response import screen_response
from matrix_sparks.execution import require_compute_host

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
host = require_compute_host()
rng = np.random.default_rng(20261106)
rows = []
for n in (128, 256, 512):
    chi = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    k = rng.normal(size=(n, n)) / (4 * np.sqrt(n))
    external = rng.normal(size=(n, 3))
    a, b = np.eye(n) - k @ chi.real, k @ chi.imag
    block = np.block([[a, b], [-b, a]])
    rhs = np.concatenate((external, np.zeros_like(external)))

    def reference():
        # Include constructing K*chi and the doubled-real matrix in both timings.
        a, b = np.eye(n) - k @ chi.real, k @ chi.imag
        result = solve(np.block([[a, b], [-b, a]]), rhs, check_finite=False)
        return result[:n] + 1j * result[n:]

    fast = screen_response(chi, k, external)
    slow = reference()
    error = np.linalg.norm(fast.effective_potential - slow) / np.linalg.norm(slow)
    if error > 1e-12:
        raise AssertionError(error)
    direct_times = []
    reference_times = []
    for repeat in range(7):
        if repeat % 2:
            start = perf_counter()
            reference()
            reference_times.append(perf_counter() - start)
            start = perf_counter()
            screen_response(chi, k, external)
            direct_times.append(perf_counter() - start)
        else:
            start = perf_counter()
            screen_response(chi, k, external)
            direct_times.append(perf_counter() - start)
            start = perf_counter()
            reference()
            reference_times.append(perf_counter() - start)
    rows.append(
        dict(
            dimension=n,
            external_fields=3,
            repeats=7,
            complex_seconds=direct_times,
            real_block_seconds=reference_times,
            relative_difference=float(error),
            speedup=float(np.median(reference_times) / np.median(direct_times)),
        )
    )
args.output.write_text(
    json.dumps(
        dict(host=str(host), platform=platform.platform(), numpy=np.__version__, rows=rows),
        indent=2,
    )
    + "\n"
)
print(args.output.read_text())
