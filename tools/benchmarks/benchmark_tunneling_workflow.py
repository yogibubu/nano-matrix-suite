"""Reproducible H2O2/THF tunneling workflow benchmark manifest.

The benchmark is intentionally opt-in: electronic-structure runs can be
expensive. ``--dry-run`` validates and records the exact commands; without it
the commands are executed and wall time plus output hashes are captured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
THF = Path("/example/local-workspace/Desktop/meyer-caminati-tunneling/puckering_dvr/examples/xyz/thf_optimized.xyz")
H2O2 = ROOT / "data/lcb26/l1_geometries/records/00123_h2o2_31c77df9a1.xyz"


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/tunneling/workflow_manifest.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--measure-kernel", action="store_true", help="Include local eigensolver scaling measurements.")
    args = parser.parse_args()
    cases = {
        "h2o2": H2O2,
        "thf": THF,
    }
    rows = []
    for name, source in cases.items():
        outdir = args.output.parent / name
        command = [
            "matrix", "rovib", "tunneling", "run", str(source),
            "--outdir", str(outdir), "--workers", str(args.workers), "--levels", "8",
        ]
        record = {"name": name, "input": str(source), "input_sha256": digest(source), "command": command}
        if not args.dry_run and source.is_file():
            started = time.perf_counter()
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
            record.update({
                "returncode": completed.returncode,
                "seconds": time.perf_counter() - started,
                "stdout_tail": completed.stdout[-2000:],
                "stderr_tail": completed.stderr[-2000:],
            })
        else:
            record["status"] = "dry_run" if args.dry_run else "missing_input"
        rows.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kernel = []
    if args.measure_kernel:
        from matrix_dvr import benchmark_execution
        kernel = [benchmark_execution(workers=args.workers, size=size) for size in (16, 32, 48)]
    args.output.write_text(json.dumps({
        "schema": "matrix.tunneling.benchmark.v1",
        "platform": platform.platform(),
        "python": sys.version,
        "cases": rows,
        "execution_benchmarks": kernel,
    }, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
