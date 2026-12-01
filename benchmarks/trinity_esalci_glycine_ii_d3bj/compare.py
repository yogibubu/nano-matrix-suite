"""Matched ESALC-I/C PT2D benchmark for glycine conformer II."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.trinity_esalci_glycine_d3bj.compare import _json_default, run as run_glycine


ROOT = Path(__file__).resolve().parent


def run(*, metric_only: bool = False, cache_only: bool = False) -> dict:
    return run_glycine(
        metric_only=metric_only, cache_only=cache_only,
        folder=ROOT, conformer="glycine II",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        run(metric_only=args.metric_only, cache_only=args.cache_only),
        indent=2, default=_json_default,
    ))
