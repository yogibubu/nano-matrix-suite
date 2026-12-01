#!/usr/bin/env python3
"""Queue the frozen L2FPA_lite validation after the existing campaigns.

Every electronic-structure calculation is submitted through KeyMaker using
the immutable ``l2fpa-lite-molpro`` protocol.  The driver waits for the
L2DB_lite addition, which itself waits for the original campaign, so no
campaign-level oversubscription is introduced.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

if __package__:
    from .run_l2_pl2_fl2_benchmark import MOLECULES, _production, _state
else:
    from run_l2_pl2_fl2_benchmark import MOLECULES, _production, _state


SCHEMA = "matrix.keymaker.l2fpa_lite_addition.v1"
SELECTOR = "l2fpa-lite-molpro"
LABEL = "07-l2fpa-lite"
MODEL = "L2FPA_lite"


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
    temporary = root / "l2fpa-lite-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root / "l2fpa-lite-status.json")


def _predecessor_is_active(pid: int) -> bool:
    if pid <= 1:
        return False
    proc = Path("/proc") / str(pid) / "cmdline"
    try:
        command = proc.read_bytes().replace(b"\0", b" ").decode("utf-8", errors="replace")
    except OSError:
        return False
    return "run_l2_lite_db_addition.py" in command


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"),
    )
    parser.add_argument("--wait-for-pid", type=int, default=0)
    args = parser.parse_args()
    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".l2fpa-lite-addition.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the L2FPA_lite addition is already queued or running")

    records: list[dict[str, object]] = []
    while _predecessor_is_active(args.wait_for_pid):
        _write_status(root, "WAITING_FOR_L2DB_LITE", records)
        time.sleep(30.0)

    failures = 0
    _write_status(root, "RUNNING", records)
    for molecule, _source in MOLECULES:
        project = root / f"{molecule}-{LABEL}"
        if _state(project).get("phase") == "completed":
            record = {
                "molecule": molecule,
                "tier": LABEL.upper(),
                "protocol_selector": SELECTOR,
                "status": "SKIP_COMPLETED",
                "project": str(project),
            }
        else:
            try:
                record = _production(root, molecule, LABEL, SELECTOR, MODEL)
            except Exception as exc:
                record = {
                    "molecule": molecule,
                    "tier": LABEL.upper(),
                    "protocol_selector": SELECTOR,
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
