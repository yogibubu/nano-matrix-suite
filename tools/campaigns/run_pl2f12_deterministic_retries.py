#!/usr/bin/env python3
"""Retry the remaining PL2F12_lite cases with deterministic serial Molpro points."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

if __package__:
    from .run_l2_pl2_fl2_benchmark import _production
else:
    from run_l2_pl2_fl2_benchmark import _production


SCHEMA = "matrix.keymaker.pl2f12_deterministic_retries.v1"
RETRIES = ("n2o",)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(root: Path, status: str, records: list[dict[str, object]]) -> None:
    payload = {
        "schema": SCHEMA,
        "updated_utc": _now(),
        "status": status,
        "qm_concurrency_limit": 4,
        "molpro_processes_per_energy_point": 1,
        "reason": (
            "identical-input MPI PNO-F12 evaluations differed by 1e-5--3e-5 hartree; "
            "finite-difference points remain parallel, but each Molpro point is serial"
        ),
        "records": records,
    }
    temporary = root / "pl2f12-deterministic-retry-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root / "pl2f12-deterministic-retry-status.json")


def main() -> int:
    root = Path(
        "/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"
    ).resolve()
    lock = (root / ".pl2f12-deterministic-retries.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the deterministic PL2F12 retry campaign is already running")

    records: list[dict[str, object]] = []
    failures = 0
    _write_status(root, "RUNNING", records)
    for molecule in RETRIES:
        label = "17-pl2f12-lite-deterministic"
        try:
            record = _production(
                root,
                molecule,
                label,
                "pl2-lite-f12-molpro",
                "PL2_lite-F12",
                backend_workers=1,
            )
        except Exception as exc:
            record = {
                "molecule": molecule,
                "tier": label.upper(),
                "protocol_selector": "pl2-lite-f12-molpro",
                "model": "PL2_lite-F12",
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
