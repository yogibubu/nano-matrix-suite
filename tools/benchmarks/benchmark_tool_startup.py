"""Benchmark non-scientific MATRIX tool startup without launching calculations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


TARGETS = {
    "cli": "from matrix_cli.commands import COMMAND_DISPATCHERS",
    "oracle": "from matrix_oracle.cli import build_parser; build_parser()",
    "keymaker": "from matrix_gui.keymaker_runtime import contracts, owners",
}


def benchmark(target: str, repeat: int) -> dict[str, object]:
    code = TARGETS[target]
    samples: list[float] = []
    root = Path(__file__).resolve().parents[2]
    package_paths = [str(path) for path in sorted((root / "packages").glob("*/src"))]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        package_paths + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
    )
    for _ in range(repeat):
        started = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        samples.append((time.perf_counter() - started) * 1000.0)
        if completed.returncode != 0:
            raise RuntimeError(f"benchmark target {target} failed: {completed.stderr.strip()}")
    return {
        "target": target,
        "repeat": repeat,
        "min_ms": round(min(samples), 3),
        "mean_ms": round(sum(samples) / len(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=tuple(TARGETS) + ("all",))
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    targets = tuple(TARGETS) if args.target == "all" else (args.target,)
    payload = {
        "schema": "matrix.tool_startup_benchmark.v1",
        "python": sys.version,
        "results": [benchmark(target, args.repeat) for target in targets],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
