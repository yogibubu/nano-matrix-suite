#!/usr/bin/env python3
"""Plot mirrored MP2/ZAFF IR spectra and the ordinary-mode overlap matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


def gaussian_spectrum(grid: np.ndarray, frequencies: np.ndarray, intensities: np.ndarray, sigma: float) -> np.ndarray:
    return np.sum(intensities[:, None] * np.exp(-0.5 * ((grid[None, :] - frequencies[:, None]) / sigma) ** 2), axis=0)


def gaussian_ir_intensities(path: Path) -> np.ndarray:
    values: list[float] = []
    pattern = re.compile(r"^\s*IR Inten\s+--\s+(.+)$")
    for line in path.read_text(errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            values.extend(float(value) for value in match.group(1).split())
    return np.asarray(values, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=Path)
    parser.add_argument("mp2_log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sigma", type=float, default=8.0)
    args = parser.parse_args()
    record = json.loads(args.fit.read_text())
    reference = np.asarray(record["reference_frequencies_cm-1"], dtype=float)
    model = np.asarray(record["model_frequencies_cm-1"], dtype=float)
    intensities = gaussian_ir_intensities(args.mp2_log)
    if len(intensities) != len(reference):
        raise ValueError(f"found {len(intensities)} intensities for {len(reference)} modes")
    ref_indices = np.asarray(record["mode_overlap"]["assignment_reference_indices"], dtype=int)
    model_indices = np.asarray(record["mode_overlap"]["assignment_model_indices"], dtype=int)
    assigned_model = np.empty_like(reference[ref_indices])
    assigned_intensity = np.empty_like(reference[ref_indices])
    for row, (ref_index, model_index) in enumerate(zip(ref_indices, model_indices)):
        assigned_model[row] = model[model_index]
        assigned_intensity[row] = intensities[ref_index]
    overlap = np.asarray(record["mode_overlap"]["matrix"], dtype=float)

    upper = max(3700.0, float(np.max(reference[ref_indices])) + 100.0)
    grid = np.linspace(0.0, upper, 12000)
    mp2_curve = gaussian_spectrum(grid, reference[ref_indices], intensities[ref_indices], args.sigma)
    zaff_curve = gaussian_spectrum(grid, assigned_model, assigned_intensity, args.sigma)
    normalization = max(float(np.max(mp2_curve)), float(np.max(zaff_curve)), 1.0)
    mp2_curve /= normalization
    zaff_curve /= normalization

    figure, (spectrum_axis, overlap_axis) = plt.subplots(
        1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": (1.35, 1.0)}, constrained_layout=True
    )
    spectrum_axis.axhline(0.0, color="0.25", linewidth=0.8)
    spectrum_axis.plot(grid, mp2_curve, color="#174a7e", linewidth=1.35, label="MP2/def2-TZVP")
    spectrum_axis.fill_between(grid, 0.0, mp2_curve, color="#4c92c3", alpha=0.28)
    spectrum_axis.plot(grid, -zaff_curve, color="#a73030", linewidth=1.35, label="diagonal ZAFF")
    spectrum_axis.fill_between(grid, 0.0, -zaff_curve, color="#d6655a", alpha=0.28)
    spectrum_axis.set_xlim(0.0, upper)
    spectrum_axis.set_ylim(-1.08, 1.08)
    spectrum_axis.set_xlabel(r"Wavenumber / cm$^{-1}$")
    spectrum_axis.set_ylabel("Normalized IR intensity")
    spectrum_axis.set_title(f"Harmonic IR spectra ($\\sigma={args.sigma:g}$ cm$^{{-1}}$)")
    spectrum_axis.legend(frameon=False, loc="upper left")
    spectrum_axis.text(0.965, 0.95, "a", transform=spectrum_axis.transAxes, ha="right", va="top", fontweight="bold", fontsize=13)

    image = overlap_axis.imshow(overlap, origin="lower", vmin=0.0, vmax=1.0, cmap="magma", interpolation="nearest", aspect="equal")
    tick_positions = np.arange(0, len(ref_indices), 5)
    overlap_axis.set_xticks(tick_positions, (tick_positions + 2).astype(str))
    overlap_axis.set_yticks(tick_positions, (tick_positions + 2).astype(str))
    overlap_axis.set_xlabel("ZAFF mode")
    overlap_axis.set_ylabel("MP2 mode")
    overlap_axis.set_title("Mass-weighted normal-mode overlap")
    overlap_axis.text(0.02, 0.95, "b", transform=overlap_axis.transAxes, color="white", fontweight="bold", fontsize=13)
    colorbar = figure.colorbar(image, ax=overlap_axis, fraction=0.046, pad=0.03)
    colorbar.set_label(r"$|L_i^{\rm MP2}\cdot L_j^{\rm ZAFF}|$")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
