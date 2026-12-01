"""Evaluate one or more LOCK sampling plans on a common GDV surface."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from matrix_link import GaussianPointCalculator, QMScanBackend


def geometry_key(coordinates: np.ndarray, permutations: list[np.ndarray]) -> str:
    """Return a rigid-motion and declared-permutation invariant key."""

    coordinates = np.asarray(coordinates, dtype=float)
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=2,
    )
    candidates = []
    for permutation in permutations:
        permuted = distances[np.ix_(permutation, permutation)]
        candidates.append(np.round(permuted, 9).astype("<f8").tobytes(order="C"))
    return hashlib.sha256(min(candidates)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, nargs="+", required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--permutation", type=int, nargs="*", default=())
    parser.add_argument("--gdv", default="gdv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--processors-per-job", type=int, default=4)
    parser.add_argument("--memory-per-job-gb", type=int, default=8)
    parser.add_argument(
        "--maximum-failure-fraction", type=float, default=0.05,
        help="retain isolated failed points as null values up to this fraction",
    )
    args = parser.parse_args()
    if len(args.plan) != len(args.output):
        raise ValueError("each sampling plan needs one output")
    if args.workers < 1 or args.processors_per_job < 1:
        raise ValueError("workers and processors-per-job must be positive")
    if not 0.0 <= args.maximum_failure_fraction < 1.0:
        raise ValueError("maximum-failure-fraction must lie in [0, 1)")

    plans = [json.loads(path.read_text(encoding="utf-8")) for path in args.plan]
    symbols = tuple(plans[0]["symbols"])
    if any(tuple(plan["symbols"]) != symbols for plan in plans):
        raise ValueError("all sampling plans must use the same atoms")
    identity = np.arange(len(symbols), dtype=int)
    permutations = [identity]
    if args.permutation:
        permutation = np.asarray(args.permutation, dtype=int) - 1
        if sorted(permutation.tolist()) != identity.tolist():
            raise ValueError("permutation must contain every one-based atom once")
        permutations.append(permutation)

    samples_by_key: dict[str, np.ndarray] = {}
    plan_keys = []
    for plan in plans:
        keys = []
        for sample in plan["samples"]:
            geometry = np.asarray(sample["geometry_angstrom"], dtype=float)
            key = geometry_key(geometry, permutations)
            samples_by_key.setdefault(key, geometry)
            keys.append(key)
        plan_keys.append(keys)

    backend = QMScanBackend(
        name="gdv",
        method="B3LYP",
        basis="def2TZVP",
        route="EmpiricalDispersion=GD3BJ",
        executable=args.gdv,
        processors=args.processors_per_job,
        memory_gb=args.memory_per_job_gb,
        timeout=1800,
        gradient_mode="energy",
        gaussian_accuracy_tier="final",
    )
    local = threading.local()

    def evaluate(item: tuple[str, np.ndarray]) -> tuple[str, float]:
        if not hasattr(local, "calculator"):
            local.calculator = GaussianPointCalculator(
                backend, symbols, args.run_directory / "points",
            )
        key, geometry = item
        result = local.calculator.evaluate(geometry)
        return key, float(result.energy_hartree)

    energies: dict[str, float] = {}
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(evaluate, item): item[0]
            for item in samples_by_key.items()
        }
        for count, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            try:
                key, energy = future.result()
            except Exception as exc:  # preserve the rest of a costly batch
                failures[key] = f"{type(exc).__name__}: {exc}"
                print(count, len(futures), key[:12], "FAILED", flush=True)
            else:
                energies[key] = energy
                print(count, len(futures), key[:12], energy, flush=True)

    failure_fraction = len(failures) / len(samples_by_key)
    if failure_fraction > args.maximum_failure_fraction:
        raise RuntimeError(
            f"{len(failures)}/{len(samples_by_key)} electronic-structure "
            "points failed, exceeding maximum-failure-fraction"
        )

    for plan, keys, target in zip(plans, plan_keys, args.output, strict=True):
        record = {
            "schema": "matrix.lock.reduced_anharmonic_energies.v1",
            "sampling_schema": plan["schema"],
            "electronic_model": "B3LYP-D3(BJ)/def2-TZVP",
            "source": "LINK restartable GDV energy sampling",
            "energies_hartree": [energies.get(key) for key in keys],
            "failed_sample_indices": [
                index for index, key in enumerate(keys) if key in failures
            ],
            "failed_geometry_keys": sorted({key for key in keys if key in failures}),
            "missing_value_policy": (
                "null values are completed by symmetry and the declared "
                "reduced-surface regression"
            ),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "sampling_points": sum(len(plan["samples"]) for plan in plans),
        "unique_symmetry_reduced_points": len(samples_by_key),
        "failed_unique_points": len(failures),
        "failure_fraction": failure_fraction,
        "outputs": [str(path) for path in args.output],
    }, indent=2))


if __name__ == "__main__":
    main()
