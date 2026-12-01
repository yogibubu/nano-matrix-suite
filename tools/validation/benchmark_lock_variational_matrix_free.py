#!/usr/bin/env python3
"""Benchmark dense assembly against LOCK's factorized rovibronic action."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from matrix_rovib import (
    ContractedVibronicModel,
    variational_rovibronic_factorized_terms,
    variational_rovibronic_hamiltonian,
    variational_rovibronic_matvec,
)


def model(nv: int, ne: int = 2) -> ContractedVibronicModel:
    rng = np.random.default_rng(20261015 + nv)
    size = nv * ne
    raw = rng.normal(size=(size, size))
    vibronic = 0.5 * (raw + raw.T)
    zero_v = tuple(np.zeros((nv, nv), dtype=complex) for _ in range(3))
    zero_e = tuple(np.zeros((ne, ne), dtype=complex) for _ in range(3))
    return ContractedVibronicModel(
        vibronic_hamiltonian_MHz=vibronic,
        electronic_angular_momentum=zero_e,
        lam_angular_momentum=zero_v,
        two_S=1,
        rotational_metric_MHz=np.diag((10000.0, 9000.0, 8000.0)),
    )


def elapsed(callable_, repeats: int = 3) -> float:
    values = []
    for _ in range(repeats):
        started = time.perf_counter()
        callable_()
        values.append(time.perf_counter() - started)
    return min(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for nv, two_j in ((2, 7), (4, 15), (4, 31)):
        item = model(nv)
        dense_assembly = elapsed(lambda: variational_rovibronic_hamiltonian(item, two_j))
        factor_assembly = elapsed(lambda: variational_rovibronic_factorized_terms(item, two_j))
        terms = variational_rovibronic_factorized_terms(item, two_j)
        dimension = nv * 2 * 2 * (two_j + 1)
        vector = np.linspace(0.0, 1.0, dimension).astype(complex)
        dense = variational_rovibronic_hamiltonian(item, two_j)
        compiled = variational_rovibronic_matvec(terms, vector, backend="compiled")
        error = float(np.max(np.abs(compiled - dense @ vector)))
        dense_time = elapsed(lambda: dense @ vector, repeats=10)
        compiled_time = elapsed(
            lambda: variational_rovibronic_matvec(terms, vector, backend="compiled"), repeats=10
        )
        records.append({
            "dimension": dimension,
            "two_J": two_j,
            "dense_matrix_bytes": int(dense.nbytes),
            "factor_bytes": int(sum(f.nbytes for _, factors in terms for f in factors)),
            "memory_reduction": dense.nbytes / sum(f.nbytes for _, factors in terms for f in factors),
            "dense_assembly_seconds": dense_assembly,
            "factor_assembly_seconds": factor_assembly,
            "assembly_speedup": dense_assembly / factor_assembly,
            "dense_matvec_seconds": dense_time,
            "compiled_factorized_matvec_seconds": compiled_time,
            "matvec_speedup": dense_time / compiled_time,
            "maximum_absolute_error": error,
        })
    payload = {
        "schema": "matrix.lock.variational_matrix_free_benchmark.v1",
        "records": records,
        "intermediate_build_files_retained": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
