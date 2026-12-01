#!/usr/bin/env python3
"""Run final CYPHER analysis and matched MC--MD comparison exactly once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ensemble_directory", type=Path)
    parser.add_argument("mc_analysis_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--expected-replicas", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    archives = sorted(args.ensemble_directory.glob("replica-*.npz"))
    if len(archives) != args.expected_replicas:
        raise RuntimeError(
            f"expected {args.expected_replicas} final archives, found {len(archives)}"
        )
    progress_paths = [path.with_suffix(".progress.json") for path in archives]
    progress = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in progress_paths
    ]
    if any(record.get("event") != "complete" for record in progress):
        raise RuntimeError("at least one MD replica is not marked complete")
    analysis_directory = args.output_directory / "md_analysis"
    comparison_directory = args.output_directory / "mc_md_comparison"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "analyze_tip3p_fb_mc.py"),
            *(str(path) for path in archives),
            "--output-directory",
            str(analysis_directory),
            "--stride",
            str(args.stride),
            "--workers",
            str(args.workers),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(HERE / "compare_solvent_ensemble_summaries.py"),
            str(args.mc_analysis_directory),
            str(analysis_directory),
            "--output-directory",
            str(comparison_directory),
            "--reference-label",
            "MC",
            "--candidate-label",
            "MD",
        ],
        check=True,
    )
    manifest = {
        "schema": "matrix.cyther.md_postanalysis.v1",
        "status": "complete",
        "generated_epoch_seconds": time.time(),
        "replicas": len(archives),
        "analysis_directory": str(analysis_directory),
        "comparison_directory": str(comparison_directory),
    }
    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
