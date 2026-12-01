#!/usr/bin/env python3
"""Retry H2O2/L2DB_lite after the queued L2FPA_lite campaign finishes."""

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


SCHEMA = "matrix.keymaker.h2o2_l2_lite_db_retry.v1"
SELECTOR = "l2-lite-db-molpro"
LABEL = "06-l2-lite-db-retry"
MODEL = "L2_lite-DB"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(root: Path, status: str, records: list[dict[str, object]]) -> None:
    payload = {
        "schema": SCHEMA,
        "updated_utc": _now(),
        "status": status,
        "protocol_selector": SELECTOR,
        "qm_concurrency_limit": 4,
        "records": records,
    }
    temporary = root / "h2o2-l2-lite-db-retry-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root / "h2o2-l2-lite-db-retry-status.json")


def _l2fpa_is_active(pid: int) -> bool:
    if pid <= 1:
        return False
    proc = Path("/proc") / str(pid) / "cmdline"
    try:
        command = proc.read_bytes().replace(b"\0", b" ").decode("utf-8", errors="replace")
    except OSError:
        return False
    return "run_l2fpa_lite_addition.py" in command


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"),
    )
    parser.add_argument("--wait-for-pid", type=int, required=True)
    args = parser.parse_args()
    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".h2o2-l2-lite-db-retry.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the H2O2/L2DB_lite retry is already queued or running")

    records: list[dict[str, object]] = []
    while _l2fpa_is_active(args.wait_for_pid):
        _write_status(root, "WAITING_FOR_L2FPA_LITE", records)
        time.sleep(30.0)

    _write_status(root, "RUNNING", records)
    try:
        record = _production(root, "h2o2", LABEL, SELECTOR, MODEL)
    except Exception as exc:
        record = {
            "molecule": "h2o2",
            "tier": LABEL.upper(),
            "protocol_selector": SELECTOR,
            "status": "FAILED",
            "error": str(exc),
        }
    records.append(record)
    status = "COMPLETED" if record.get("status") == "COMPLETED" else "COMPLETED_WITH_FAILURES"
    _write_status(root, status, records)
    return 0 if status == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
