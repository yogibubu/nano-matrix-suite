#!/usr/bin/env python3
"""Diagnose convergence of paired finite-domain NPT commissioning runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_sentinel import (  # noqa: E402
    effective_sample_size,
    integrated_autocorrelation_time,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _series_diagnostics(values: np.ndarray) -> dict[str, object]:
    samples = np.asarray(values, dtype=float).reshape(-1)
    if len(samples) < 16 or np.any(~np.isfinite(samples)):
        raise ValueError("NPT convergence diagnostics need at least 16 finite samples")
    size = len(samples)
    half = size // 2
    blocks = np.asarray(
        [np.mean(block) for block in np.array_split(samples, 4)],
        dtype=float,
    )
    tau = float(integrated_autocorrelation_time(samples))
    effective = float(effective_sample_size(samples))
    mean = float(np.mean(samples))
    standard_deviation = float(np.std(samples, ddof=1))
    slope = float(np.polyfit(np.arange(size, dtype=float), samples, 1)[0])
    return {
        "samples": size,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "integrated_autocorrelation_samples": tau,
        "effective_sample_size": effective,
        "correlation_adjusted_standard_error": (
            standard_deviation / math.sqrt(effective)
        ),
        "first_half_mean": float(np.mean(samples[:half])),
        "second_half_mean": float(np.mean(samples[half:])),
        "relative_half_shift": float(
            (np.mean(samples[half:]) - np.mean(samples[:half])) / mean
        ),
        "linear_slope_per_sample": slope,
        "relative_fitted_change_over_trace": float(
            slope * (size - 1) / mean
        ),
        "four_block_means": blocks.tolist(),
        "late_three_block_relative_span": float(
            (np.max(blocks[1:]) - np.min(blocks[1:])) / np.mean(blocks[1:])
        ),
    }


def _run_record(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        configuration = json.loads(str(archive["configuration_json"].item()))
        scalar_archive = "scalar_volume_angstrom3" in archive
        arrays = {
            "move": np.asarray(
                archive[
                    "scalar_volume_move"
                    if scalar_archive
                    else "sample_volume_move"
                ],
                dtype=int,
            ),
            "volume": np.asarray(
                archive[
                    "scalar_volume_angstrom3"
                    if scalar_archive
                    else "volume_angstrom3"
                ],
                dtype=float,
            ),
            "density": np.asarray(
                archive[
                    "scalar_density_gram_per_cm3"
                    if scalar_archive
                    else "density_gram_per_cm3"
                ],
                dtype=float,
            ),
            "energy": np.asarray(
                archive[
                    "scalar_energy_kcal_per_mol"
                    if scalar_archive
                    else "sample_energy_kcal_per_mol"
                ],
                dtype=float,
            ),
            "temperature": np.asarray(
                archive[
                    "scalar_temperature_kelvin"
                    if scalar_archive
                    else "sample_temperature_kelvin"
                ],
                dtype=float,
            ),
        }
    summary_path = path.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    equilibration_moves = int(configuration["equilibration_volume_moves"])
    moves = list(summary["moves"])
    equilibration = [
        bool(item["accepted"])
        for item in moves
        if int(item["move"]) <= equilibration_moves
    ]
    production = [
        bool(item["accepted"])
        for item in moves
        if int(item["move"]) > equilibration_moves
    ]
    gamma = float(configuration["surface_tension_millinewton_per_meter"])
    record: dict[str, object] = {
        "archive": str(path.resolve()),
        "archive_sha256": _sha256(path),
        "summary_sha256": _sha256(summary_path),
        "surface_tension_millinewton_per_meter": gamma,
        "configuration": configuration,
        "acceptance": {
            "all": float(summary["acceptance_fraction"]),
            "equilibration": float(np.mean(equilibration)),
            "production": float(np.mean(production)),
        },
        "wall_collisions": int(summary["wall_collisions"]),
        "volume_angstrom3": _series_diagnostics(arrays["volume"]),
        "density_gram_per_cm3": _series_diagnostics(arrays["density"]),
        "energy_kcal_per_mol": _series_diagnostics(arrays["energy"]),
        "temperature_kelvin": _series_diagnostics(arrays["temperature"]),
        "initial_sampled_volume_angstrom3": float(arrays["volume"][0]),
        "final_sampled_volume_angstrom3": float(arrays["volume"][-1]),
    }
    return record, arrays


def _plot(
    records: list[dict[str, object]],
    arrays: list[dict[str, np.ndarray]],
    output: Path,
) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    colors = ("#315a8c", "#b24a3a", "#4d8c57", "#76528c")
    for color, record, values in zip(
        colors[: len(records)],
        records,
        arrays,
        strict=True,
    ):
        gamma = record["surface_tension_millinewton_per_meter"]
        label = rf"$\gamma={gamma:g}$ mN m$^{{-1}}$"
        axes[0].plot(values["move"], values["volume"], color=color, lw=1.5, label=label)
        axes[1].plot(values["move"], values["density"], color=color, lw=1.5, label=label)
    axes[0].set_ylabel(r"Ellipsoid volume ($\mathrm{\AA^3}$)")
    axes[1].set_ylabel(r"Geometric density (g cm$^{-3}$)")
    axes[1].set_xlabel("Cell-move index")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2, lw=0.5)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    if len(args.archives) < 2:
        parser.error("paired NPT analysis needs at least two archives")
    args.output_directory.mkdir(parents=True, exist_ok=True)

    combined = [_run_record(path) for path in args.archives]
    records = [item[0] for item in combined]
    arrays = [item[1] for item in combined]
    order = np.argsort(
        [
            float(record["surface_tension_millinewton_per_meter"])
            for record in records
        ]
    )
    records = [records[int(index)] for index in order]
    arrays = [arrays[int(index)] for index in order]
    if any(
        not np.array_equal(arrays[0]["move"], values["move"])
        for values in arrays[1:]
    ):
        raise ValueError("paired NPT runs do not share sample indices")

    paired: dict[str, object] = {}
    if len(records) == 2:
        for key, label in (
            ("volume", "volume_angstrom3"),
            ("density", "density_gram_per_cm3"),
        ):
            difference = arrays[1][key] - arrays[0][key]
            paired[label] = _series_diagnostics(difference)
    result = {
        "schema": "matrix.mifune.npt_commissioning_analysis.v1",
        "runs": records,
        "paired_high_gamma_minus_low_gamma": paired,
        "interpretation_contract": {
            "minimum_effective_samples_for_production_claim": 20,
            "commissioning_only_if_below_minimum": True,
            "stationarity_is_not_inferred_from_acceptance": True,
        },
    }
    (args.output_directory / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _plot(records, arrays, args.output_directory / "convergence.pdf")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
