#!/usr/bin/env python3
"""Audit all-pair QEq/SQE memory without materializing pair metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_zaff.charge_response import (  # noqa: E402
    ChargeResponseSite,
    PersistentAllPairSplitChargeResponse,
)


def _median(callback, repeats: int) -> float:
    callback()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for count in args.sites:
        if count < 2:
            raise ValueError("site counts must be at least two")
        rng = np.random.default_rng(20260728 + count)
        coordinates = rng.uniform(-15.0, 15.0, size=(count, 3))
        charges = rng.normal(0.0, 0.08, size=count)
        charges -= np.mean(charges)
        sites = tuple(
            ChargeResponseSite(
                float(charges[index]),
                0.55 + 0.1 * rng.random(),
                ((index, 1.0),),
                f"SITE_{index + 1}",
            )
            for index in range(count)
        )
        runtime = PersistentAllPairSplitChargeResponse(
            sites,
            rng.uniform(0.6, 0.9, size=count),
            rng.uniform(1.4, 1.9, size=count),
            coordinates,
            tolerance=1.0e-10,
        )
        stored_arrays = (
            runtime.response_lengths,
            runtime.rmin_half_angstrom,
            runtime.reference_coordinates_bohr,
            runtime._reference_site_xyz,
            runtime._reference,
            runtime._reference_potential,
        )
        stored_bytes = sum(array.nbytes for array in stored_arrays)
        pair_count = runtime.channel_count
        # Six float64/int64 fields are the irreducible packed equivalent of
        # endpoint, hardness, switch and bias arrays in the explicit runtime.
        explicit_packed_bytes = pair_count * 6 * 8
        displaced = coordinates + rng.normal(0.0, 0.015, size=coordinates.shape)
        seconds = _median(
            lambda: runtime.solve(displaced, compute_gradient=False),
            args.repeats,
        )
        rows.append(
            {
                "sites": count,
                "logical_channels": pair_count,
                "persistent_bytes": stored_bytes,
                "explicit_packed_pair_bytes": explicit_packed_bytes,
                "storage_reduction": explicit_packed_bytes / stored_bytes,
                "energy_seconds": seconds,
            }
        )
    print(
        json.dumps(
            {
                "schema": "matrix.zaff.implicit-charge-response-benchmark.v1",
                "platform": platform.platform(),
                "python": platform.python_version(),
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
