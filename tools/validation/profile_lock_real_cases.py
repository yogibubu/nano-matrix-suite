#!/usr/bin/env python3
"""Profile representative production paths for four chemically distinct LOCK cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]


def _run(
    name: str,
    arguments: list[str],
    artifact: Path,
    previous: dict[str, object] | None = None,
) -> dict[str, object]:
    artifact.parent.mkdir(parents=True, exist_ok=True)
    def portable(value: str) -> str:
        candidate = Path(value)
        try:
            if candidate.is_absolute() and candidate.parent == artifact.parent:
                return f"<work-dir>/{candidate.name}"
        except OSError:
            pass
        return value

    portable_arguments = [portable(value) for value in arguments]
    command = ["python", *portable_arguments]
    previous_command = previous.get("command", []) if previous is not None else []
    if (
        previous is not None
        and isinstance(previous_command, list)
        and [portable(str(value)) for value in previous_command[1:]] == portable_arguments
        and artifact.is_file()
    ):
        cached = json.loads(artifact.read_text(encoding="utf-8"))
        if bool(cached.get("passed", cached.get("success", True))):
            return {
                **previous,
                "artifact": artifact.name,
                "command": command,
                "reused": True,
            }
    started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"{name} profiling failed with status {process.returncode}:\n"
            f"{process.stdout[-4000:]}"
        )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    return {
        "name": name,
        "wall_seconds": elapsed,
        "artifact": artifact.name,
        "artifact_schema": payload.get("schema"),
        "passed": bool(payload.get("passed", payload.get("success", True))),
        "command": command,
        "reused": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/lock-real-case-profile"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    previous_cases: dict[str, dict[str, object]] = {}
    if args.out.is_file():
        previous_payload = json.loads(args.out.read_text(encoding="utf-8"))
        previous_cases = {
            str(row["name"]): row
            for row in previous_payload.get("cases", [])
            if isinstance(row, dict) and "name" in row
        }
    cases = [
        _run(
            "CH3SH_RAM36",
            [
                "tools/validation/benchmark_lock_ch3sh_ram36.py",
                "--assembly-j", "30", "--solve-j-max", "10",
                "--retention-j-max", "30", "--derivative-j", "10",
                "--workers", "4", "--repeats", "1",
                "--out", str(work / "ch3sh.json"), "--check",
            ],
            work / "ch3sh.json", previous_cases.get("CH3SH_RAM36"),
        ),
        _run(
            "two_methylfuran_BELGI",
            [
                "tools/validation/validate_lock_2mf_overlap_tracking.py",
                "--j-values", "18,19,20", "--workers", "2",
                "--out", str(work / "two_methylfuran.json"), "--check",
            ],
            work / "two_methylfuran.json", previous_cases.get("two_methylfuran_BELGI"),
        ),
        _run(
            "CH3O_CALPGM",
            [
                "tools/validation/validate_lock_ch3o_native_fit.py",
                "--out", str(work / "ch3o.json"), "--check",
            ],
            work / "ch3o.json", previous_cases.get("CH3O_CALPGM"),
        ),
        _run(
            "malonaldehyde_nonperiodic_LAM",
            [
                "examples/lock/malonaldehyde_pes/fit_cdms.py",
                "examples/lock/malonaldehyde_pes/multichannel_effective_model.npz",
                "--fit-j-max", "15", "--validation-j-max", "20",
                "--distortion-order", "8",
                "--initial-fit", "examples/lock/malonaldehyde_pes/cdms_j15_octic_fit.json",
                "--max-nfev", "2",
                "--output", str(work / "malonaldehyde.json"),
            ],
            work / "malonaldehyde.json", previous_cases.get("malonaldehyde_nonperiodic_LAM"),
        ),
    ]
    payload = {
        "schema": "matrix.lock.real_case_profile.v1",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "case_count": len(cases),
        "total_wall_seconds": sum(float(case["wall_seconds"]) for case in cases),
        "cases": cases,
        "passed": all(bool(case["passed"]) for case in cases),
        "interpretation": (
            "wall times measure complete representative validation paths and are not "
            "microbenchmarks; repeated comparisons should use the same host and commands"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
