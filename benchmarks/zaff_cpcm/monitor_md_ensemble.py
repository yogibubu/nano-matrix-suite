#!/usr/bin/env python3
"""Write provisional, read-only diagnostics for a running MD ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_mifune import (  # noqa: E402
    analyze_checkpoint_ensemble,
    summarize_replica_progress,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ensemble_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-temperature", type=float, required=True)
    parser.add_argument("--particle-count", type=int, required=True)
    args = parser.parse_args()

    progress_paths = sorted(
        path
        for path in args.ensemble_directory.glob("replica-*.progress.json")
        if path.stem.removeprefix("replica-").split(".")[0].isdigit()
    )
    records = [json.loads(path.read_text(encoding="utf-8")) for path in progress_paths]
    checkpoint_paths = sorted(
        args.ensemble_directory.glob("replica-*.npz.partial")
    )
    payload = {
        "schema": "matrix.mifune.online_ensemble_diagnostics.v1",
        "scientific_status": "PROVISIONAL_NOT_FOR_PUBLICATION",
        "generated_epoch_seconds": time.time(),
        "progress": summarize_replica_progress(records).to_dict(),
        "checkpoint_samples": analyze_checkpoint_ensemble(
            checkpoint_paths,
            target_temperature_kelvin=args.target_temperature,
            particle_count=args.particle_count,
        ).to_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
