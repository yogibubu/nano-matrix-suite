#!/usr/bin/env python3
"""Run the frozen Keymaker language-contract benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_SRC = REPO_ROOT / "packages" / "matrix-core" / "src"
if str(CORE_SRC) not in sys.path:
    sys.path.insert(0, str(CORE_SRC))

from matrix_core import (  # noqa: E402
    load_intent_benchmark,
    load_language_intent_benchmark,
    run_intent_benchmark,
    run_language_intent_benchmark,
)


DEFAULT_BENCHMARK = REPO_ROOT / "tests" / "fixtures" / "keymaker" / "language_v1.json"
DEFAULT_FREEFORM_BENCHMARK = (
    REPO_ROOT / "tests" / "fixtures" / "keymaker" / "freeform_v1.json"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--freeform-benchmark", type=Path, default=DEFAULT_FREEFORM_BENCHMARK)
    parser.add_argument("--json", action="store_true", help="Emit the complete report as JSON")
    args = parser.parse_args(argv)

    report = run_intent_benchmark(load_intent_benchmark(args.benchmark))
    freeform = run_language_intent_benchmark(
        load_language_intent_benchmark(args.freeform_benchmark)
    )
    total = report.total + freeform.total
    passed = report.passed + freeform.passed
    accuracy = 1.0 if not total else passed / total
    if args.json:
        print(
            json.dumps(
                {
                    "schema": "matrix.keymaker.intent-benchmark-report.v1",
                    "total": total,
                    "passed": passed,
                    "accuracy": accuracy,
                    "structured_records": [asdict(record) for record in report.records],
                    "freeform_records": [asdict(record) for record in freeform.records],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(
            f"Keymaker language benchmark: {passed}/{total} "
            f"passed ({100.0 * accuracy:.1f}%)"
        )
        for record in report.records:
            if not record.passed:
                print(
                    f"  FAIL {record.id}: status={record.actual_status!r}, "
                    f"recipe={record.actual_recipe!r}"
                )
        for record in freeform.records:
            if not record.passed:
                print(f"  FAIL freeform {record.id}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
