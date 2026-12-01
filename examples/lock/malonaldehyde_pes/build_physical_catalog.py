#!/usr/bin/env python3
"""Build an ab initio LOCK catalog and compare its low-J rigid limit to CDMS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from matrix_rovib import (
    LocalChannelDVRResult, local_channel_rotational_eigensystem,
    local_channel_transitions, match_local_channel_transitions,
    parse_calpgm_assigned_lines_auto,
)


CM_TO_MHZ = 29979.2458
SOURCE_URL = (
    "https://cdms.astro.uni-koeln.de/classic/predictions/"
    "pickett/beispiele/3-HP/3-HP.lin"
)
SOURCE_SHA256 = "b6d708cfab064297be9429d20d4d638c1a2cd96c18c88069e50282b55bf3e994"


def _blocks(energies, linear, quadratic, maximum_j):
    result = LocalChannelDVRResult(
        np.asarray(energies) / CM_TO_MHZ,
        np.empty((0, len(energies))), np.zeros(len(energies)),
    )
    return tuple(
        local_channel_rotational_eigensystem(result, linear, quadratic, J)
        for J in range(maximum_j + 1)
    )


def _line_list(path: Path | None) -> tuple[bytes, str]:
    if path is None:
        with urlopen(SOURCE_URL, timeout=60) as response:
            payload, source = response.read(), SOURCE_URL
    else:
        payload, source = path.read_bytes(), str(path)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"CDMS line-list digest mismatch: {digest}")
    return payload, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--line-list", type=Path)
    parser.add_argument(
        "--fit-result", type=Path,
        help="optional LOCK fit artifact used only to report QM-to-fit refinement",
    )
    parser.add_argument("--maximum-j", type=int, default=15)
    parser.add_argument("--comparison-j", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--relative-intensity-cut", type=float, default=1e-6)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.maximum_j < 1 or not 1 <= args.comparison_j <= args.maximum_j:
        raise ValueError("J limits must satisfy 1 <= comparison-j <= maximum-j")
    if not 0 <= args.relative_intensity_cut < 1:
        raise ValueError("relative intensity cut must lie in [0, 1)")

    with np.load(args.model) as archive:
        required = {"energies_MHz", "linear_MHz", "quadratic_MHz", "dipole_D"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"contracted model lacks {', '.join(sorted(missing))}")
        energies = np.asarray(archive["energies_MHz"])
        linear = np.asarray(archive["linear_MHz"])
        quadratic = np.asarray(archive["quadratic_MHz"])
        dipole = np.asarray(archive["dipole_D"])
        kinetic_model = str(archive["kinetic_model"]) if "kinetic_model" in archive else "unspecified"
        vam_treatment = str(archive["vam_treatment"]) if "vam_treatment" in archive else "unspecified"
    blocks = _blocks(energies, linear, quadratic, args.maximum_j)
    lines = local_channel_transitions(blocks, dipole, temperature_K=args.temperature)
    maximum_intensity = max((line.intensity for line in lines), default=0.0)
    retained = tuple(
        line for line in lines
        if line.intensity >= maximum_intensity * args.relative_intensity_cut
    )
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    with args.catalog.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=(
            "frequency_MHz", "lower_J", "lower_index", "upper_J", "upper_index",
            "line_strength_D2", "relative_intensity",
        ))
        writer.writeheader()
        for line in retained:
            writer.writerow({
                "frequency_MHz": f"{line.frequency_MHz:.9f}",
                "lower_J": line.lower_J, "lower_index": line.lower_index,
                "upper_J": line.upper_J, "upper_index": line.upper_index,
                "line_strength_D2": f"{line.line_strength_D2:.12e}",
                "relative_intensity": f"{line.intensity / maximum_intensity:.12e}",
            })

    payload, line_source = _line_list(args.line_list)
    parsed = parse_calpgm_assigned_lines_auto(
        payload.decode("ascii"), source_name="3-HP.lin",
        quantum_names=("J", "Ka", "Kc", "parent"),
    )
    observations = tuple({
        "frequency_MHz": row["frequency_MHz"],
        "lower_J": row["lower"]["J"], "upper_J": row["upper"]["J"],
        "source_line": row["source_line"],
    } for row in parsed if (
        max(row["upper"]["J"], row["lower"]["J"]) <= args.comparison_j
        and row["upper"]["parent"] == row["lower"]["parent"]
        and row["weight"] is None
    ))
    comparison_blocks = _blocks(
        energies[:2], linear[:, :2, :2], quadratic[:, :, :2, :2], args.comparison_j,
    )
    comparison_lines = local_channel_transitions(
        comparison_blocks, dipole[:2, :2], temperature_K=args.temperature,
    )
    matches = match_local_channel_transitions(
        comparison_lines, observations, maximum_residual_MHz=1000.0,
    )
    residuals = np.asarray([item.residual_MHz for item in matches])
    tunneling_observations = tuple({
        "frequency_MHz": row["frequency_MHz"],
        "lower_J": row["lower"]["J"], "upper_J": row["upper"]["J"],
        "source_line": row["source_line"],
    } for row in parsed if (
        max(row["upper"]["J"], row["lower"]["J"]) <= args.comparison_j
        and row["upper"]["parent"] != row["lower"]["parent"]
        and row["weight"] is None
    ))
    tunneling_matches = match_local_channel_transitions(
        comparison_lines, tunneling_observations, maximum_residual_MHz=100_000.0,
    )
    tunneling_residuals = np.asarray([
        item.residual_MHz for item in tunneling_matches
    ])
    refinement = None
    if args.fit_result is not None:
        fit = json.loads(args.fit_result.read_text(encoding="utf-8"))
        gap = next(item for item in fit["parameters"] if item["name"] == "gap_1_MHz")
        qm_gap = float(gap["predicate"]["value"])
        fitted_gap = float(gap["value"])
        refinement = {
            "fit_result": str(args.fit_result),
            "fit_result_sha256": hashlib.sha256(args.fit_result.read_bytes()).hexdigest(),
            "qm_start_MHz": qm_gap,
            "qm_start_cm-1": qm_gap / CM_TO_MHZ,
            "fitted_MHz": fitted_gap,
            "fitted_cm-1": fitted_gap / CM_TO_MHZ,
            "relative_shift_percent": 100.0 * (fitted_gap / qm_gap - 1.0),
        }
    report = {
        "schema": "matrix.lock.physical_catalog.v1",
        "model": str(args.model),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "temperature_K": args.temperature,
        "maximum_J": args.maximum_j,
        "unfiltered_transition_count": len(lines),
        "relative_intensity_cut": args.relative_intensity_cut,
        "catalog_transition_count": len(retained),
        "catalog": str(args.catalog),
        "catalog_sha256": hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
        "production_model": {
            "kinetic_model": kinetic_model,
            "vam_treatment": vam_treatment,
            "tunneling_splitting_MHz": float(energies[1] - energies[0]),
            "tunneling_splitting_cm-1": float((energies[1] - energies[0]) / CM_TO_MHZ),
        },
        "spectroscopic_refinement": refinement,
        "measured_comparison": {
            "source": line_source, "sha256": hashlib.sha256(payload).hexdigest(),
            "selection": (
                "resolved, parent-preserving rotational lines through "
                f"J={args.comparison_j}; no fitted parameters"
            ),
            "count": len(matches),
            "rms_MHz": float(np.sqrt(np.mean(residuals**2))),
            "mean_MHz": float(np.mean(residuals)),
            "maximum_absolute_MHz": float(np.max(np.abs(residuals))),
            "matches": [{
                "source_line": observations[item.observation_index]["source_line"],
                "observed_MHz": item.observed_frequency_MHz,
                "calculated_MHz": item.calculated_frequency_MHz,
                "residual_MHz": item.residual_MHz,
            } for item in matches],
            "tunneling_changing": {
                "count": len(tunneling_matches),
                "rms_MHz": float(np.sqrt(np.mean(tunneling_residuals**2))),
                "mean_MHz": float(np.mean(tunneling_residuals)),
                "maximum_absolute_MHz": float(np.max(np.abs(tunneling_residuals))),
                "matches": [{
                    "source_line": tunneling_observations[item.observation_index]["source_line"],
                    "observed_MHz": item.observed_frequency_MHz,
                    "calculated_MHz": item.calculated_frequency_MHz,
                    "residual_MHz": item.residual_MHz,
                } for item in tunneling_matches],
            },
        },
        "scope": (
            "ab initio PES, Bowman Qim rectilinear kinetic model, geometry-derived "
            "rotational tensors and GDV DMS; the CDMS comparison is a rigid low-J "
            "diagnostic and contains no empirical fit"
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "measured_comparison"}, indent=2))
    print(json.dumps({"measured_comparison": {
        key: value for key, value in report["measured_comparison"].items() if key != "matches"
    }}, indent=2))


if __name__ == "__main__":
    main()
