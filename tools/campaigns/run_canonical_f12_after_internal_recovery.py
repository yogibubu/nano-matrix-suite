#!/usr/bin/env python3
"""Validate LINK's internal one-sided plateau recovery on HNC and N2O L2F12."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

if __package__:
    from .run_l2_pl2_fl2_benchmark import _production
else:
    from run_l2_pl2_fl2_benchmark import _production


SCHEMA = "matrix.keymaker.canonical_f12_internal_recovery.v1"
CASES = (
    ("hnc", "14-l2f12-internal-recovery"),
    ("n2o", "14-l2f12-internal-recovery"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(root: Path, status: str, records: list[dict[str, object]]) -> None:
    payload = {
        "schema": SCHEMA,
        "updated_utc": _now(),
        "status": status,
        "protocol_selector": "pcs2-molpro",
        "optimizer_recovery": "internal_generic_one_sided_plateau_trust_reset",
        "qm_concurrency_limit": 4,
        "records": records,
    }
    temporary = root / "canonical-f12-internal-recovery-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root / "canonical-f12-internal-recovery-status.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"),
    )
    args = parser.parse_args()
    root = args.campaign_root.expanduser().resolve()
    lock = (root / ".canonical-f12-internal-recovery.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the canonical internal-recovery validation is already running")

    records: list[dict[str, object]] = []
    failures = 0
    _write_status(root, "RUNNING", records)
    for molecule, label in CASES:
        try:
            record = _production(root, molecule, label, "pcs2-molpro", "L2-F12")
        except Exception as exc:
            record = {
                "molecule": molecule,
                "tier": label.upper(),
                "protocol_selector": "pcs2-molpro",
                "status": "FAILED",
                "error": str(exc),
            }
            failures += 1
        records.append(record)
        _write_status(root, "RUNNING", records)
        time.sleep(1.0)

    _write_status(root, "COMPLETED" if not failures else "COMPLETED_WITH_FAILURES", records)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
