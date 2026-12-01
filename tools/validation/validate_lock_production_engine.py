#!/usr/bin/env python3
"""Qualify compiled, parallel, checkpoint, and cross-program LOCK production paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from matrix_rovib import (
    CompiledOperatorModel,
    FactorizedOperatorTerm,
    OperatorSpace,
    profile_operator_model,
    run_checkpointed_blocks,
)


ROOT = Path(__file__).resolve().parents[2]


def _operator_model() -> CompiledOperatorModel:
    x = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag((-1.0, 0.0, 1.0))
    return CompiledOperatorModel(
        spaces=(OperatorSpace("lam", 3), OperatorSpace("rotation", 2)),
        terms=(
            FactorizedOperatorTerm("lam", (("lam", z),), 1.25, "barrier"),
            FactorizedOperatorTerm("coupling", (("lam", z), ("rotation", x)), 0.3),
        ),
        parameter_defaults={"barrier": 2.0},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    profile = profile_operator_model(_operator_model(), repeats=3, vector_count=4)
    keys = tuple(f"J={value}" for value in range(12))
    contract = {"schema": "matrix.lock.production_validation.input.v1", "basis": 17}

    def solve(key: str) -> dict[str, object]:
        value = int(key.split("=", 1)[1])
        return {"eigenvalues": [float(value * value), float(value * value + 0.5)]}

    with tempfile.TemporaryDirectory(prefix="lock-production-") as directory:
        root = Path(directory)
        serial_path, parallel_path = root / "serial.json", root / "parallel.json"
        serial = run_checkpointed_blocks(
            keys, solve, input_contract=contract, checkpoint=serial_path, workers=1,
        )
        parallel = run_checkpointed_blocks(
            keys, solve, input_contract=contract, checkpoint=parallel_path, workers=4,
        )
        resumed_calls = []

        def resume_probe(key: str) -> dict[str, object]:
            resumed_calls.append(key)
            return solve(key)

        resumed = run_checkpointed_blocks(
            keys, resume_probe, input_contract=contract, checkpoint=parallel_path,
            workers=4, resume=True,
        )
        checkpoint_equal = serial_path.read_bytes() == parallel_path.read_bytes()
    suite_path = ROOT / "docs/reports/lock_scientific_qualification_suite4_20261016.json"
    real_path = ROOT / "docs/reports/lock_real_case_profile_20261017.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    real = json.loads(real_path.read_text(encoding="utf-8"))
    checks = {
        "compiled_python_parity": bool(profile["certified"]),
        "compiled_backend_available": bool(
            profile["kernels"]["compiled_factorized"]["available"]
        ),
        "serial_parallel_results_identical": serial == parallel,
        "serial_parallel_checkpoint_bytes_identical": checkpoint_equal,
        "resume_skips_completed_blocks": resumed == parallel and not resumed_calls,
        "cross_program_suite_passed": bool(suite["passed"]),
        "real_case_profile_passed": bool(real["passed"]),
    }
    payload = {
        "schema": "matrix.lock.production_engine_qualification.v1",
        "checks": checks,
        "operator_profile": profile,
        "checkpoint_block_count": len(keys),
        "cross_program_case_count": len(suite["cases"]),
        "real_case_count": int(real["case_count"]),
        "passed": all(checks.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"LOCK production engine: {sum(checks.values())}/{len(checks)} checks passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
