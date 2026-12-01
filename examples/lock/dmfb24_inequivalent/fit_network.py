#!/usr/bin/env python3
"""Blind combination-difference qualification of the 24DMFB assignments."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))

from matrix_rovib.lam_assignment import solve_transition_term_values  # noqa: E402


def state_id(row: dict[str, str], side: str) -> str:
    return ":".join((row["species"], row[f"J_{side}"], row[f"Ka_{side}"], row[f"Kc_{side}"]))


def rms(values: list[float]) -> float:
    return math.sqrt(float(np.mean(np.square(values))))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lines", type=Path,
        default=Path(__file__).resolve().parent / "source" / "dmfb24_885_lines.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs" / "reports" / "lock_dmfb24_blind_network_20261018.json",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    with args.lines.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    species_payload: dict[str, object] = {}
    validation_residuals: list[float] = []
    covered = 0
    for species in ("00", "10", "01", "11", "12"):
        selected = [row for row in rows if row["species"] == species]
        training = [row for row in selected if row["role"] == "training"]
        transitions = [
            {
                "lower_id": state_id(row, "lower"),
                "upper_id": state_id(row, "upper"),
                "frequency_MHz": float(row["observed_MHz"]),
                "uncertainty_MHz": float(row["uncertainty_MHz"]),
            }
            for row in training
        ]
        fitted = solve_transition_term_values(transitions)
        train_residuals = list(fitted.transition_residuals_MHz)
        local_validation: list[float] = []
        validation_total = 0
        for row in selected:
            if row["role"] != "validation":
                continue
            validation_total += 1
            upper, lower = state_id(row, "upper"), state_id(row, "lower")
            if upper not in fitted.energies_MHz or lower not in fitted.energies_MHz:
                continue
            if fitted.component_by_state[upper] != fitted.component_by_state[lower]:
                continue
            predicted = fitted.energies_MHz[upper] - fitted.energies_MHz[lower]
            local_validation.append(float(row["observed_MHz"]) - predicted)
        validation_residuals.extend(local_validation)
        covered += len(local_validation)
        species_payload[species] = {
            "training_lines": len(training),
            "connected_components": len(fitted.floating_components),
            "training_rms_kHz": 1000.0 * rms(train_residuals),
            "validation_lines": validation_total,
            "validation_lines_predictable": len(local_validation),
            "validation_rms_kHz": 1000.0 * rms(local_validation),
        }
    belgi = [float(row["BELGI_obs_minus_calc_kHz"]) for row in rows]
    xiam = [float(row["XIAM_obs_minus_calc_kHz"]) for row in rows]
    payload = {
        "schema": "matrix.lock.dmfb24-blind-network-qualification.v1",
        "source_doi": "10.1039/D3CP04748B",
        "line_count": len(rows),
        "split": {"training": 709, "validation": 176, "rule": "every fifth line within species"},
        "published": {
            "BELGI_reported_rms_kHz": 4.5,
            "XIAM_reported_rms_kHz": 549.1,
            "BELGI_rounded_table_rms_kHz": rms(belgi),
            "XIAM_rounded_table_rms_kHz": rms(xiam),
        },
        "native_assignment_qualification": {
            "method": "sparse weighted term-value network; validation lines excluded from solve",
            "predictable_validation_lines": covered,
            "validation_rms_kHz": 1000.0 * rms(validation_residuals),
            "species": species_payload,
        },
        "wall_seconds": time.perf_counter() - started,
        "scope": (
            "This blind network test validates assignments and combination differences. "
            "It is independent of, and does not replace, the two-top Hamiltonian fit."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
