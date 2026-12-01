#!/usr/bin/env python3
"""Plan or execute saved Keymaker retry presets; writes status only with --apply.

Reuses the frozen campaign's Keymaker gateway and completed-project recovery.
Legacy entrypoints explicitly select execution to preserve their old interface.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time


PRESETS = Path(__file__).with_name("model_retry_presets.json")
DEFAULT_ROOT = Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910")


def load_presets() -> dict:
    return json.loads(PRESETS.read_text(encoding="utf-8"))


def predecessor_active(pid: int, driver: str) -> bool:
    if pid <= 1:
        return False
    try:
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError:
        return False
    return driver.encode() in command.replace(b"\0", b" ")


def execute_preset(root: Path, preset: dict, *, wait_for_pid: int = 0, production=None) -> int:
    """Preserve frozen selectors, locks, status schemas and sequential execution."""
    if production is None:
        # Lazy import: planning does not load scientific backends.
        from tools.campaigns.run_l2_pl2_fl2_benchmark import _production
        production = _production
    root.mkdir(parents=True, exist_ok=True)
    records = []

    def write_status(status):
        payload = dict(
            schema=preset["schema"], updated_utc=datetime.now(timezone.utc).isoformat(),
            status=status, qm_concurrency_limit=4, records=records,
        )
        if preset.get("include_requested_calculations"):
            payload["requested_calculations"] = [
                dict(molecule=m, protocol_selector=s, model=model)
                for m, _label, s, model in preset["retries"]
            ]
        path = root / preset["status_file"]
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)

    with (root / preset["lock_file"]).open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("the retry campaign is already queued or running")
        while predecessor_active(wait_for_pid, preset.get("predecessor", "")):
            write_status(preset["waiting_status"])
            time.sleep(30.0)
        failures = 0
        write_status("RUNNING")
        for molecule, label, selector, model in preset["retries"]:
            try:
                record = production(root, molecule, label, selector, model, backend_workers=4)
            except Exception as exc:
                record = dict(
                    molecule=molecule, tier=label.upper(), protocol_selector=selector,
                    model=model, status="FAILED", error=str(exc),
                )
                failures += 1
            records.append(record)
            write_status("RUNNING")
            time.sleep(1.0)
        write_status("COMPLETED_WITH_FAILURES" if failures else "COMPLETED")
        return int(bool(failures))


def main(argv=None) -> int:
    presets = load_presets()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=sorted(presets))
    parser.add_argument("--campaign-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--apply", action="store_true", help="execute through the existing Keymaker gateway")
    args = parser.parse_args(argv)
    preset = presets[args.preset]
    if preset.get("predecessor") and args.wait_for_pid is None:
        parser.error("this preset requires --wait-for-pid")
    root = args.campaign_root.expanduser().resolve()
    if not args.apply:
        print(json.dumps(dict(campaign_root=str(root), apply=False, **preset), indent=2))
        return 0
    return execute_preset(root, preset, wait_for_pid=args.wait_for_pid or 0)


if __name__ == "__main__":
    raise SystemExit(main())
