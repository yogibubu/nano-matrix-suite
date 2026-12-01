#!/usr/bin/env python3
"""Certify domain-sparse SP2 against dense purification and scaling invariants."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import (
    LocalityPolicy,
    SparseSymmetricMatrix,
    build_localized_domains,
    sp2_purify,
    sp2_purify_sparse,
)


def run() -> dict[str, object]:
    block = np.asarray(
        (
            (-0.8, 0.12, 0.05, 0.02),
            (0.12, -0.4, 0.03, -0.04),
            (0.05, 0.03, 0.3, -0.08),
            (0.02, -0.04, -0.08, 0.9),
        )
    )
    records = []
    for fragments in (8, 16, 32, 64):
        size = 4 * fragments
        fock = np.kron(np.eye(fragments), block)
        coordinates = np.asarray(
            [
                (20.0 * fragment, 0.0, 0.0)
                for fragment in range(fragments)
                for _ in range(4)
            ]
        )
        domains = build_localized_domains(
            coordinates,
            tuple(range(size)),
            LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
        )
        sparse_fock = SparseSymmetricMatrix.from_dense(
            fock, domains, threshold=1.0e-14
        )
        eigenvalues = np.linalg.eigvalsh(block)
        sparse = sp2_purify_sparse(
            sparse_fock,
            2 * fragments,
            domains,
            lower_bound_hartree=float(eigenvalues[0] - 0.1),
            upper_bound_hartree=float(eigenvalues[-1] + 0.1),
            tolerance=1.0e-9,
        )
        dense = sp2_purify(
            fock, 2 * fragments, tolerance=1.0e-9, mixed_precision=False
        )
        records.append(
            {
                "fragments": fragments,
                "orbitals": size,
                "converged": sparse.converged,
                "iterations": sparse.iterations,
                "projector_max_absolute_error": float(
                    np.max(np.abs(sparse.projector.to_dense() - dense.projector))
                ),
                "trace_error": abs(sparse.projector.trace() - 2 * fragments),
                "idempotency_error": sparse.idempotency_error,
                "nonzeros_per_orbital": sparse.projector.nonzero_count / size,
                "fill_fraction": domains.fill_fraction,
                "accumulated_truncation_bound": sparse.accumulated_truncation_bound,
            }
        )
    acceptance = {
        "projector_max_absolute_error": 2.0e-8,
        "trace_error": 1.0e-8,
        "idempotency_error": 1.0e-8,
        "maximum_nonzeros_per_orbital": 4.0,
    }
    passed = all(
        record["converged"]
        and record["projector_max_absolute_error"]
        <= acceptance["projector_max_absolute_error"]
        and record["trace_error"] <= acceptance["trace_error"]
        and record["idempotency_error"] <= acceptance["idempotency_error"]
        and record["nonzeros_per_orbital"]
        <= acceptance["maximum_nonzeros_per_orbital"]
        for record in records
    )
    return {
        "schema": "matrix.gfn2.sparse-solver-certification.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "algorithm": "domain-restricted sparse trace-correcting SP2",
        "acceptance": acceptance,
        "constant_nonzero_scaling": all(
            record["nonzeros_per_orbital"] == records[0]["nonzeros_per_orbital"]
            for record in records
        ),
        "certified": passed,
        "cases": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
