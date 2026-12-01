#!/usr/bin/env python3
"""Order-balanced resident MATRIX-GFN2/TBLite benchmark campaigns."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    options = request["options"]
    sizes = tuple(int(value) for value in options["sizes"])
    repeats = int(options.get("repeats", 9))
    campaigns = int(options.get("campaigns", 5))
    if repeats < 9 or campaigns < 3 or campaigns % 2 == 0:
        raise ValueError("use at least nine replicas and an odd number of campaigns >= 3")
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("balanced benchmark requires one authorized thread")
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=root, text=True
    ).strip()
    expected_commit = str(options["expected_commit"])
    if commit != expected_commit:
        raise RuntimeError(f"code snapshot changed: expected {expected_commit}, found {commit}")
    driver = Path(__file__).with_name("keymaker_matched_resident.py")
    run_root = request_path.parent / "campaigns"
    run_root.mkdir(parents=True, exist_ok=True)
    collected = {backend: {size: [] for size in sizes} for backend in ("matrix-gfn2", "tblite")}
    raw = []
    for campaign in range(campaigns):
        order = ("matrix-gfn2", "tblite") if campaign % 2 == 0 else ("tblite", "matrix-gfn2")
        for backend in order:
            directory = run_root / f"{campaign + 1:02d}-{backend}"
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / "keymaker-result.json"
            child_request = {
                "options": {
                    "backend": backend,
                    "density_solver": "auto",
                    "expected_commit": expected_commit,
                    "sizes": sizes,
                    "repeats": repeats,
                },
                "expected_result": str(result_path),
            }
            child_path = directory / "keymaker-request.json"
            child_path.write_text(json.dumps(child_request, indent=2) + "\n", encoding="utf-8")
            subprocess.run(
                (sys.executable, str(driver), str(child_path)),
                cwd=root,
                env=os.environ.copy(),
                check=True,
            )
            result = json.loads(result_path.read_text(encoding="utf-8"))
            raw.append({"campaign": campaign + 1, "backend": backend, "result": result})
            for record in result["records"]:
                collected[backend][int(record["atoms"])].append(
                    float(record["median_seconds"])
                )
    records = []
    for size in sizes:
        matrix = statistics.median(collected["matrix-gfn2"][size])
        tblite = statistics.median(collected["tblite"][size])
        records.append(
            {
                "atoms": size,
                "matrix_seconds": matrix,
                "tblite_seconds": tblite,
                "tblite_over_matrix": tblite / matrix,
                "matrix_campaign_medians_seconds": collected["matrix-gfn2"][size],
                "tblite_campaign_medians_seconds": collected["tblite"][size],
            }
        )
    payload = {
        "schema": "matrix.keymaker.balanced_resident_gfn2.v1",
        "status": "complete",
        "protocol": {
            "system": "fixed-density separated water chain",
            "property": "energy+analytic-gradient",
            "resident_restart": True,
            "warmup_timed": False,
            "threads": 1,
            "replicas_per_campaign": repeats,
            "campaigns": campaigns,
            "statistic": "median of campaign medians",
            "execution": "separate processes with alternating backend order",
            "matrix_cm5": False,
            "matrix_bond_orders": False,
            "tblite_accuracy": 1.0,
        },
        "software": {"matrix_commit": commit},
        "records": records,
        "raw_campaigns": raw,
    }
    target = Path(request["expected_result"]).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_interleaved_resident.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
