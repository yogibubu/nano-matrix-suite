#!/usr/bin/env python3
"""Resume only unfinished jobs from the original five-model campaign.

Electronic-structure calculations are launched exclusively through the
KeyMaker production helper.  Records already marked COMPLETED or FAILED are
terminal for this continuation, so an interrupted host cannot accidentally
repeat accepted results or deliberately cancelled jobs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

if __package__:
    from .run_l2_pl2_fl2_benchmark import MOLECULES, PROTOCOLS, _production, _state
else:
    from run_l2_pl2_fl2_benchmark import MOLECULES, PROTOCOLS, _production, _state


SCHEMA = "matrix.keymaker.original_five_resume.v1"
ORIGINAL_PROTOCOLS = PROTOCOLS[:5]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _terminal_records(root: Path) -> dict[tuple[str, str], dict[str, object]]:
    path = root / "campaign-status.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    terminal: dict[tuple[str, str], dict[str, object]] = {}
    for record in payload.get("records", []):
        molecule = str(record.get("molecule", ""))
        tier = str(record.get("tier", "")).lower()
        status = str(record.get("status", ""))
        if molecule and tier and status in {"COMPLETED", "FAILED", "SKIP_COMPLETED"}:
            terminal[(molecule, tier)] = dict(record)
    return terminal


def _write_status(root: Path, status: str, records: list[dict[str, object]]) -> None:
    payload = {
        "schema": SCHEMA,
        "updated_utc": _now(),
        "status": status,
        "qm_concurrency_limit": 4,
        "preparation": "Existing G16.C02 B3LYP/6-31G* geometry and Hessian",
        "production_protocols": [selector for _label, selector, _model in ORIGINAL_PROTOCOLS],
        "records": records,
    }
    temporary = root / "campaign-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(root / "campaign-status.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"),
    )
    args = parser.parse_args()
    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".campaign.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the original five-model campaign is already running")

    previous = _terminal_records(root)
    records: list[dict[str, object]] = []
    failures = 0
    _write_status(root, "RESUMING_MISSING_COMPOSITES", records)

    for molecule, _source in MOLECULES:
        prep = root / f"{molecule}-b3lyp-631gstar"
        if _state(prep).get("phase") != "completed":
            record = {
                "molecule": molecule,
                "tier": "B3LYP/6-31G*",
                "status": "FAILED",
                "error": "the previously completed preparation is unavailable",
            }
            records.append(record)
            failures += 1
            _write_status(root, "RESUMING_MISSING_COMPOSITES", records)
            continue

        for label, selector, model in ORIGINAL_PROTOCOLS:
            key = (molecule, label)
            old = previous.get(key)
            project = root / f"{molecule}-{label}"
            if old is not None and old.get("status") == "FAILED":
                record = {
                    **old,
                    "status": "SKIP_PREVIOUS_FAILURE",
                    "message": "Previously failed or deliberately cancelled; not relaunched.",
                }
                failures += 1
            elif _state(project).get("phase") == "completed":
                record = {
                    "molecule": molecule,
                    "tier": label.upper(),
                    "protocol_selector": selector,
                    "status": "SKIP_COMPLETED",
                    "project": str(project),
                }
            else:
                try:
                    record = _production(root, molecule, label, selector, model)
                except Exception as exc:
                    record = {
                        "molecule": molecule,
                        "tier": label.upper(),
                        "protocol_selector": selector,
                        "status": "FAILED",
                        "error": str(exc),
                    }
                    failures += 1
            records.append(record)
            _write_status(root, "RESUMING_MISSING_COMPOSITES", records)
            time.sleep(1.0)

    status = "COMPLETED" if not failures else "COMPLETED_WITH_FAILURES"
    _write_status(root, status, records)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
