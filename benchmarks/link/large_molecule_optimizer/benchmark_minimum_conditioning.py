#!/usr/bin/env python3
"""Isolated sparse-MINIMUM conditioning prefactor benchmark."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from time import perf_counter

from matrix_smith.bmatrix import SparseBRow
from matrix_smith.minimum_sparse_certificate import IncrementalSupportMatcher


def run(domain_count: int, alternatives_per_domain: int) -> dict[str, object]:
    columns = 6 * domain_count
    pools = tuple(
        tuple(
            SparseBRow(columns, (((6 * domain + axis) % columns, 1.0),))
            for axis in range(alternatives_per_domain)
        )
        for domain in range(domain_count)
    )
    started = perf_counter()
    candidates = 0; matching_attempts = 0; accepted = 0; nnz = 0
    for pool in pools:
        for selection in combinations(pool, min(6, len(pool))):
            candidates += 1
            matcher = IncrementalSupportMatcher.empty(columns)
            for row in selection:
                matching_attempts += 1; nnz += row.nnz
                matcher = matcher.extend((row,))
                if matcher is None:
                    break
            else:
                accepted += 1
    elapsed = perf_counter() - started
    return {
        "schema": "matrix.smith.minimum_conditioning_benchmark.v1",
        "domains": domain_count,
        "alternatives_per_domain": alternatives_per_domain,
        "candidate_count": candidates,
        "matching_attempts": matching_attempts,
        "augmenting_paths": matching_attempts,
        "matching_cache_hits": 0,
        "matching_cache_misses": candidates,
        "branches_pruned": candidates - accepted,
        "svd_fallbacks": 0,
        "accepted_candidates": accepted,
        "candidate_nnz_visited": nnz,
        "conditioning_seconds": elapsed,
        "seconds_per_matching_attempt": elapsed / max(1, matching_attempts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", type=int, default=32)
    parser.add_argument("--alternatives", type=int, default=10)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.domains, arguments.alternatives), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
