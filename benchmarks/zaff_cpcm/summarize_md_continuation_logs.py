#!/usr/bin/env python3
"""Recover compact diagnostics from interrupted MIFUNE continuation logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def _records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if record.get("event") in {"progress", "complete"}:
            records.append(record)
    if not records:
        raise ValueError(f"no MIFUNE progress records in {path}")
    return records


def _mean_sem(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    sem = (
        0.0
        if len(values) < 2
        else statistics.stdev(values) / math.sqrt(len(values))
    )
    return mean, sem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--particles", type=int, required=True)
    args = parser.parse_args()
    paths = sorted(args.log_directory.glob("replica-*.log"))
    if not paths or args.particles < 1:
        raise ValueError("continuation recovery needs logs and a positive particle count")
    replicas = [(path.stem.removeprefix("replica-"), _records(path)) for path in paths]
    per_replica: list[dict[str, object]] = []
    for label, records in replicas:
        steps = [int(record["completed_steps"]) for record in records]
        intervals = [
            right - left for left, right in zip(steps[:-1], steps[1:], strict=True)
        ]
        report_interval = min(intervals) if intervals else 0
        resumed_from = steps[0] - report_interval
        energies = [
            float(record["potential_energy_kcal_per_mol"]) / args.particles
            for record in records
        ]
        temperatures = [float(record["temperature_kelvin"]) for record in records]
        per_replica.append(
            {
                "replica": label,
                "records": len(records),
                "resumed_from_step": resumed_from,
                "last_logged_step": steps[-1],
                "logged_extension_steps": steps[-1] - resumed_from,
                "first_energy_kcal_per_mol_per_particle": energies[0],
                "last_energy_kcal_per_mol_per_particle": energies[-1],
                "energy_change_kcal_per_mol_per_particle": energies[-1] - energies[0],
                "mean_temperature_kelvin": statistics.fmean(temperatures),
            }
        )
    aligned: list[dict[str, object]] = []
    for index in range(max(len(records) for _label, records in replicas)):
        active = [records[index] for _label, records in replicas if index < len(records)]
        energy = [
            float(record["potential_energy_kcal_per_mol"]) / args.particles
            for record in active
        ]
        temperature = [float(record["temperature_kelvin"]) for record in active]
        energy_mean, energy_sem = _mean_sem(energy)
        temperature_mean, temperature_sem = _mean_sem(temperature)
        aligned.append(
            {
                "relative_report_index": index + 1,
                "replicas": len(active),
                "energy_kcal_per_mol_per_particle_mean": energy_mean,
                "energy_kcal_per_mol_per_particle_sem": energy_sem,
                "temperature_kelvin_mean": temperature_mean,
                "temperature_kelvin_sem": temperature_sem,
            }
        )
    energy_changes = [
        float(record["energy_change_kcal_per_mol_per_particle"])
        for record in per_replica
    ]
    change_mean, change_sem = _mean_sem(energy_changes)
    extensions = [int(record["logged_extension_steps"]) for record in per_replica]
    summary = {
        "schema": "matrix.mifune.interrupted_continuation_recovery.v1",
        "status": "LOG_ONLY_TRUNCATED_NOT_EQUILIBRIUM",
        "replicas_with_logs": len(replicas),
        "particles_per_replica": args.particles,
        "logged_extension_steps_minimum": min(extensions),
        "logged_extension_steps_maximum": max(extensions),
        "energy_change_kcal_per_mol_per_particle_mean": change_mean,
        "energy_change_kcal_per_mol_per_particle_sem": change_sem,
        "coordinate_frames_recovered": 0,
        "reason_no_coordinate_frames": (
            "the jobs stopped before the next atomic checkpoint; coordinates "
            "between checkpoints existed only in process memory"
        ),
        "per_replica": per_replica,
        "aligned_progress": aligned,
    }
    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (args.output_directory / "aligned_progress.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(aligned[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(aligned)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
