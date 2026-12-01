#!/usr/bin/env python3
"""Apply preregistered gates before launching another expensive RAM fit."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ch3sh",
        type=Path,
        default=ROOT / "docs/reports/lock_ch3sh_overlap_tracking_20261016.json",
    )
    parser.add_argument(
        "--two-mf",
        type=Path,
        default=ROOT / "docs/reports/lock_2mf_overlap_tracking_20261016.json",
    )
    parser.add_argument(
        "--two-mf-fit",
        type=Path,
        default=ROOT / "docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.json.gz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_ram_overlap_refinement_decision_20261016.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ch3sh = json.loads(args.ch3sh.read_text())
    two_mf = json.loads(args.two_mf.read_text())
    with gzip.open(args.two_mf_fit, "rt", encoding="utf-8") as stream:
        two_mf_fit = json.load(stream)
    ch3sh_gain = (
        ch3sh["metrics"]["energy_anchor_rms_MHz"]
        - ch3sh["metrics"]["overlap_rms_MHz"]
    )
    two_mf_local_gain = (
        two_mf["metrics"]["term_value_rms_MHz"]
        - two_mf["metrics"]["overlap_rms_MHz"]
    )
    two_mf_global = float(two_mf_fit["metrics"]["lock_minus_belgi_rms_MHz"])
    decisions = {
        "CH3SH": {
            "overlap_rms_reduction_MHz": ch3sh_gain,
            "minimum_material_reduction_MHz": 0.001,
            "launch_refinement": ch3sh_gain >= 0.001,
            "reason": "overlap changes the difficult-window RMS below the material gate",
        },
        "2-methylfuran": {
            "local_overlap_rms_reduction_MHz": two_mf_local_gain,
            "global_LOCK_minus_BELGI_rms_MHz": two_mf_global,
            "public_frequency_resolution_gate_MHz": 0.0005,
            "launch_refinement": two_mf_global > 0.0005,
            "reason": "the accepted global ladder fit already meets the 0.5 kHz gate",
        },
    }
    payload = {
        "schema": "matrix.lock.ram_overlap_refinement_decision.v1",
        "policy": (
            "Run an exact expensive iteration only after overlap tracking gives a "
            "material CH3SH reduction or the complete 2-methylfuran fit exceeds the "
            "resolution of the public BELGI frequencies."
        ),
        "decisions": decisions,
        "launched_refinement_count": sum(
            int(item["launch_refinement"]) for item in decisions.values()
        ),
        "passed": not any(item["launch_refinement"] for item in decisions.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "LOCK overlap refinement gate: "
        f"CH3SH gain={ch3sh_gain:.6g} MHz, 2MF global={two_mf_global:.6g} MHz; "
        f"launched={payload['launched_refinement_count']}"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
