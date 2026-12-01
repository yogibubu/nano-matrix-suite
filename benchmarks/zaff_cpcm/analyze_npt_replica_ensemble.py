#!/usr/bin/env python3
"""Audit independent flexible-ellipsoid NPT replicas and enforce stop gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm, rankdata


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_sentinel import effective_sample_size  # noqa: E402


_LOG_SHAPE_BASIS = np.asarray(
    (
        (1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0),
        (1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)),
    )
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classical_rhat(chains: np.ndarray) -> float:
    chain_count, sample_count = chains.shape
    within = float(np.mean(np.var(chains, axis=1, ddof=1)))
    between = sample_count * float(np.var(np.mean(chains, axis=1), ddof=1))
    if within == 0.0:
        return 1.0 if between == 0.0 else math.inf
    variance = ((sample_count - 1.0) * within + between) / sample_count
    return float(math.sqrt(variance / within))


def rank_normalized_split_rhat(chains: np.ndarray) -> float:
    """Return the maximum of rank-normalized and folded split R-hat."""

    values = np.asarray(chains, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] < 2
        or values.shape[1] < 8
        or np.any(~np.isfinite(values))
    ):
        raise ValueError("R-hat needs at least two finite chains of length eight")
    half = values.shape[1] // 2
    split = np.concatenate((values[:, :half], values[:, -half:]), axis=0)

    def normalize(samples: np.ndarray) -> np.ndarray:
        ranks = rankdata(samples.reshape(-1), method="average")
        probabilities = (ranks - 0.375) / (len(ranks) + 0.25)
        return norm.ppf(probabilities).reshape(samples.shape)

    ranked = normalize(split)
    folded = normalize(np.abs(split - np.median(split)))
    return max(_classical_rhat(ranked), _classical_rhat(folded))


def _load_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        scalar = "scalar_volume_angstrom3" in archive
        prefix = "scalar_" if scalar else ""
        axes_key = (
            "scalar_axes_samples_angstrom"
            if scalar
            else "axes_samples_angstrom"
        )
        arrays = {
            "volume": np.asarray(
                archive[f"{prefix}volume_angstrom3"],
                dtype=float,
            ),
            "density": np.asarray(
                archive[f"{prefix}density_gram_per_cm3"],
                dtype=float,
            ),
            "energy": np.asarray(
                archive[
                    "scalar_energy_kcal_per_mol"
                    if scalar
                    else "sample_energy_kcal_per_mol"
                ],
                dtype=float,
            ),
            "temperature": np.asarray(
                archive[
                    "scalar_temperature_kelvin"
                    if scalar
                    else "sample_temperature_kelvin"
                ],
                dtype=float,
            ),
            "axes": np.asarray(archive[axes_key], dtype=float),
        }
    length = len(arrays["volume"])
    if (
        length < 16
        or any(len(values) != length for values in arrays.values())
        or arrays["axes"].shape != (length, 3)
        or any(np.any(~np.isfinite(values)) for values in arrays.values())
        or np.any(arrays["axes"] <= 0.0)
    ):
        raise ValueError(f"inconsistent or too-short scalar archive: {path}")
    centered_log_axes = np.log(arrays.pop("axes"))
    centered_log_axes -= np.mean(centered_log_axes, axis=1, keepdims=True)
    shape = centered_log_axes @ _LOG_SHAPE_BASIS.T
    arrays["shape_1"] = shape[:, 0]
    arrays["shape_2"] = shape[:, 1]
    return arrays


def _metric_record(
    chains: np.ndarray,
    *,
    minimum_total_ess: float,
    minimum_per_replica_ess: float,
    maximum_rhat: float,
    maximum_late_block_relative_span: float,
) -> dict[str, object]:
    per_replica_ess = [
        float(effective_sample_size(chain))
        for chain in chains
    ]
    block_means = np.asarray(
        [
            [float(np.mean(block)) for block in np.array_split(chain, 4)]
            for chain in chains
        ]
    )
    scale = max(float(np.mean(np.abs(chains))), float(np.std(chains)), 1.0e-12)
    late_span = float(
        np.max(
            (np.max(block_means[:, 1:], axis=1) - np.min(block_means[:, 1:], axis=1))
            / scale
        )
    )
    rhat = rank_normalized_split_rhat(chains)
    total_ess = float(sum(per_replica_ess))
    gate = bool(
        total_ess >= minimum_total_ess
        and min(per_replica_ess) >= minimum_per_replica_ess
        and rhat <= maximum_rhat
        and late_span <= maximum_late_block_relative_span
    )
    return {
        "mean": float(np.mean(chains)),
        "standard_deviation": float(np.std(chains, ddof=1)),
        "per_replica_means": np.mean(chains, axis=1).tolist(),
        "per_replica_effective_sample_size": per_replica_ess,
        "total_effective_sample_size": total_ess,
        "rank_normalized_split_rhat": rhat,
        "four_block_means": block_means.tolist(),
        "maximum_late_three_block_relative_span": late_span,
        "gate_passed": gate,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-replicas", type=int, default=4)
    parser.add_argument("--minimum-total-ess", type=float, default=200.0)
    parser.add_argument("--minimum-per-replica-ess", type=float, default=20.0)
    parser.add_argument("--maximum-rhat", type=float, default=1.01)
    parser.add_argument(
        "--maximum-late-block-relative-span",
        type=float,
        default=0.01,
    )
    args = parser.parse_args()
    if len(args.archives) < args.minimum_replicas:
        parser.error("too few independent replicas for the requested gate")
    loaded = [_load_archive(path) for path in args.archives]
    length = min(len(record["volume"]) for record in loaded)
    if length < 16:
        parser.error("replicas have too few common scalar samples")
    metrics = {}
    gate_metrics = ("volume", "density", "energy", "shape_1", "shape_2")
    for name in (*gate_metrics, "temperature"):
        chains = np.stack([record[name][-length:] for record in loaded])
        metrics[name] = _metric_record(
            chains,
            minimum_total_ess=args.minimum_total_ess,
            minimum_per_replica_ess=args.minimum_per_replica_ess,
            maximum_rhat=args.maximum_rhat,
            maximum_late_block_relative_span=(
                args.maximum_late_block_relative_span
            ),
        )
    report = {
        "schema": "matrix.mifune.npt_replica_ensemble.v1",
        "replica_count": len(loaded),
        "common_samples_per_replica": length,
        "archives": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in args.archives
        ],
        "thresholds": {
            "minimum_total_effective_sample_size": args.minimum_total_ess,
            "minimum_per_replica_effective_sample_size": (
                args.minimum_per_replica_ess
            ),
            "maximum_rank_normalized_split_rhat": args.maximum_rhat,
            "maximum_late_three_block_relative_span": (
                args.maximum_late_block_relative_span
            ),
        },
        "required_metrics": list(gate_metrics),
        "metrics": metrics,
        "production_ready": all(
            bool(metrics[name]["gate_passed"]) for name in gate_metrics
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["production_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
