#!/usr/bin/env python3
"""Count harmonic product states in the 4-pyrone FGR energy shell.

This is a feasibility diagnostic, not an intensity or rate calculation. The
composite fundamentals are used as independent-mode spacings solely to show
why explicit enumeration of the full 27-mode receiving manifold is unsuitable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def main() -> None:
    s0 = json.loads((RESULTS / "s0_variational_composite_frequencies.json").read_text())
    t1 = json.loads((RESULTS / "t1_composite_frequencies.json").read_text())
    harmonic = json.loads((RESULTS / "b3lyp_harmonic_fgr_audit.json").read_text())
    wf = s0["summary"]["composite_frequencies_cm"]
    wi = t1["composite_frequencies_cm"]
    gap = harmonic["model_inputs"]["electronic_gap_cm"]

    # Emission from the T1 vibrational vacuum: the S0 product energy must
    # compensate the electronic gap and the difference in zero-point energies.
    target = gap - 0.5 * (sum(wf) - sum(wi))
    resolution = 0.1
    half_widths = (21.2330450072, 25.0, 50.0, 100.0)
    max_energy = round((target + max(half_widths)) / resolution)
    counts = [0] * (max_energy + 1)
    counts[0] = 1
    for frequency in wf:
        quantum = round(frequency / resolution)
        for energy in range(quantum, max_energy + 1):
            counts[energy] += counts[energy - quantum]

    shells = {}
    for width in half_widths:
        low = max(0, math.ceil((target - width) / resolution))
        high = min(max_energy, math.floor((target + width) / resolution))
        number = sum(counts[low : high + 1])
        shells[f"plus_minus_{width:g}_cm"] = {
            "product_state_count": number,
            "log10_product_state_count": math.log10(number) if number else None,
        }
    report = {
        "schema": "matrix.sati.4pyrone_fgr_energy_shell_count.v1",
        "purpose": "explicit-state enumeration feasibility diagnostic only",
        "transition": "T1(v=0) -> S0(v')",
        "electronic_gap_cm": gap,
        "target_S0_vibrational_energy_cm": target,
        "energy_grid_cm": resolution,
        "mode_spacings": "composite fundamentals treated as independent harmonic spacings for counting only",
        "linewidth_reference": "50 cm-1 FWHM Gaussian; sigma=21.233 cm-1",
        "shells": shells,
        "limitations": [
            "counts states, not FC/SOC-weighted transitions",
            "does not estimate a rate",
            "fractional-energy binning uses rounded 0.1 cm-1 mode spacings",
        ],
    }
    path = RESULTS / "fgr_energy_shell_count.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
