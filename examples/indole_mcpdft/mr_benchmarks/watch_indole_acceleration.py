"""Preserve a resumable predecessor while a replacement calculation runs.

This lightweight orchestration runs on the laptop; all electronic work stays
on the recorded compute host. A failed replacement resumes its paused backup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time


def remote(host, code):
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, code], capture_output=True, text=True, timeout=30
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configuration", type=Path)
    a = p.parse_args()
    config = json.loads(a.configuration.read_text())
    status_path = a.configuration.with_name("replacement_watch_status.json")
    finished = {}
    while len(finished) < len(config["targets"]):
        for target in config["targets"]:
            name = target["name"]
            if name in finished:
                continue
            cmd = remote(target["host"], "ps -p " + str(target["pid"]) + " -o command=")
            if cmd.returncode == 255:
                continue  # A connection outage does not prove a failed job.
            if cmd.returncode == 0 and target["output"] in cmd.stdout:
                continue
            report = remote(target["host"], "cat " + shlex.quote(target["success_file"]))
            if report.returncode == 255:
                continue
            try:
                passed = json.loads(report.stdout).get("status") == "PASS"
            except (ValueError, AttributeError):
                passed = False
            if passed:
                finished[name] = "replacement_completed"
            else:
                resumed = []
                for backup in target["backups"]:
                    check = remote(backup["host"], "ps -p " + str(backup["pid"]) + " -o command=")
                    if check.returncode == 255:
                        break
                    if check.returncode != 0 or backup["output"] not in check.stdout:
                        raise RuntimeError(
                            f"Backup identity unavailable for {name}; do not signal another process"
                        )
                    result = remote(backup["host"], "kill -CONT " + str(backup["pid"]))
                    if result.returncode:
                        raise RuntimeError(f"Could not resume backup for {name}")
                    resumed.append(backup["pid"])
                else:
                    finished[name] = dict(replacement_failed=True, backups_resumed=resumed)
            status_path.write_text(json.dumps(dict(completed=finished), indent=2) + "\n")
        time.sleep(30)


if __name__ == "__main__":
    main()
