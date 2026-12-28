"""Compare complete spectral and sparse response in the saved CO trial space.

This isolates linear-response solver cost with the archived source columns.
It is not a molecular TDDFT observable or a kernel-convergence calculation.
"""

import argparse, json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from matrix_sparks.execution import require_compute_host
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector
from matrix_sparks.continuum import (
    GalerkinSternheimerResponse,
    SpectralSternheimerResponse,
    CoulombResponseBoundary,
)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--operators", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise FileExistsError(a.output)
host = require_compute_host()
op = read_operators(a.operators, 1)
vec = read_vector(a.operators / "eq-vector-00001.bin")
b, db = vec.boundary_operators()
h = op.strong_hamiltonian + 0.5 * b @ db.T
# Use stationary eigenvectors of exactly the declared Galerkin Hamiltonian.
e, c = eigh(h, op.overlap, subset_by_index=(0, 4), check_finite=False)
sources = op.sources[:, 0, :, :5].transpose(2, 0, 1).copy()
boundary = CoulombResponseBoundary(b, vec.knots[-1], vec.angular_momenta, vec.charge)
sparse = GalerkinSternheimerResponse(
    h, op.overlap, c, e, np.full(5, 2.0), sources, boundary_self_energy=boundary
)
fast = SpectralSternheimerResponse(h, op.overlap, c, e, np.full(5, 2.0), sources, boundary=boundary)
rows = []
for omega in np.linspace(1.5, 2.5, 15):
    start = perf_counter()
    chi = sparse.evaluate(omega)
    ts = perf_counter() - start
    start = perf_counter()
    other = fast.evaluate(omega)
    tf = perf_counter() - start
    diff = np.linalg.norm(chi - other) / max(np.linalg.norm(chi), 1e-100)
    if diff > 2e-7:
        raise AssertionError((omega, diff))
    rows.append(
        dict(
            photon_energy_hartree=float(omega),
            sparse_seconds=ts,
            spectral_seconds=tf,
            relative_difference=float(diff),
            maximum_absolute_difference=float(abs(chi - other).max()),
        )
    )
record = dict(
    host=str(host),
    basis_dimension=len(h),
    occupied_orbitals=5,
    external_potentials=3,
    spectral_preparation_seconds=fast.preparation_seconds,
    sparse_scan_seconds=sum(r["sparse_seconds"] for r in rows),
    spectral_scan_seconds=sum(r["spectral_seconds"] for r in rows),
    rows=rows,
    scope="Identical saved CO inner trial space and source workload; no molecular TDDFT observable claimed",
)
record["scan_speedup"] = record["sparse_scan_seconds"] / record["spectral_scan_seconds"]
record["including_preparation_speedup"] = record["sparse_scan_seconds"] / (
    record["spectral_scan_seconds"] + fast.preparation_seconds
)
a.output.write_text(json.dumps(record, indent=2) + "\n")
print(a.output.read_text())
