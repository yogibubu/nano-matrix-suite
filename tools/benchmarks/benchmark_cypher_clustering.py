#!/usr/bin/env python3
"""Reproducible batch/streaming benchmark for matrix-cypher clustering."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=4000)
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=871233)
    parser.add_argument("--output", type=Path)
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    from matrix_cypher import FastClusteringConfig, StreamingClusterAccumulator, cluster_phase_space

    if min(args.frames, args.dimension, args.clusters, args.chunk_size, args.repeats) < 1:
        raise ValueError("benchmark sizes must be positive")
    rng = np.random.default_rng(int(args.seed))
    centers = rng.normal(0.0, 3.0, size=(args.clusters, args.dimension))
    labels = rng.integers(0, args.clusters, size=args.frames)
    descriptors = centers[labels] + rng.normal(0.0, 0.03, size=(args.frames, args.dimension))
    threshold = 0.20
    policy = FastClusteringConfig(subset_size=min(512, max(8, args.frames)))
    batch_seconds = []
    stream_seconds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        batch = cluster_phase_space(
            descriptors,
            geometric_rms_threshold=threshold,
            config=policy,
        )
        batch_seconds.append(time.perf_counter() - start)
        accumulator = StreamingClusterAccumulator(threshold)
        start = time.perf_counter()
        for begin in range(0, args.frames, args.chunk_size):
            accumulator.update(descriptors[begin : begin + args.chunk_size])
        streamed = accumulator.finalize()
        stream_seconds.append(time.perf_counter() - start)
        if batch.populations.sum() != args.frames or streamed.populations.sum() != args.frames:
            raise RuntimeError("benchmark clustering lost frames")
    result = {
        "schema": "matrix.cypher.benchmark.v1",
        "frames": int(args.frames),
        "dimension": int(args.dimension),
        "requested_clusters": int(args.clusters),
        "chunk_size": int(args.chunk_size),
        "repeats": int(args.repeats),
        "seed": int(args.seed),
        "batch_seconds": batch_seconds,
        "stream_seconds": stream_seconds,
        "batch_seconds_mean": float(np.mean(batch_seconds)),
        "stream_seconds_mean": float(np.mean(stream_seconds)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "numpy": np.__version__,
    }
    try:
        import scipy

        result["scipy"] = scipy.__version__
    except ImportError:
        result["scipy"] = None
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    result = run(_parser().parse_args())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
