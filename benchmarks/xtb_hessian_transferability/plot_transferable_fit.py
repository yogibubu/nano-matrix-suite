#!/usr/bin/env python3
"""Plot the immutable LINK-XTB whole-molecule correction audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "fit" / "transferable_fit.v2.json"
OUTPUT = ROOT / "figures" / "transferable_hessian_fit"


def main() -> None:
    payload = json.loads(DATA.read_text())
    path = payload["path"]
    counts = [point["factor_count"] for point in path]
    train = [point["metrics"]["train"]["frequency_rms_error_cm-1"] for point in path]
    validation = [point["metrics"]["validation"]["frequency_rms_error_cm-1"] for point in path]
    overlap = [point["metrics"]["validation"]["mean_assigned_mode_overlap"] for point in path]

    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)
    ax = axes[0]
    ax.plot(counts, train, "o-", color="#6b7280", label="training", lw=1.3)
    ax.plot(counts, validation, "o-", color="#1769aa", label="validation", lw=1.5)
    ax.set(xlabel="Shared coefficients", ylabel=r"Frequency RMS / cm$^{-1}$")
    ax.set_xticks(counts)
    ax.legend(frameon=False)
    twin = ax.twinx()
    twin.plot(counts, overlap, "s--", color="#c23b22", ms=3.5, lw=1.0)
    twin.set_ylabel("Validation mode overlap", color="#c23b22")
    twin.tick_params(axis="y", labelcolor="#c23b22")
    twin.set_ylim(0.85, 0.96)
    ax.axvline(counts[-1], color="0.35", ls=":", lw=0.9)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=11)

    ax = axes[1]
    splits = ("train", "validation", "external_validation")
    names = ("Training\n(13)", "Validation\n(7)", "Saccharin\n(external)")
    raw = [payload["raw_metrics"][split]["frequency_rms_error_cm-1"] for split in splits]
    scaled = [payload["metrics"][split]["frequency_rms_error_cm-1"] for split in splits]
    x = np.arange(len(splits)); width = 0.34
    ax.bar(x - width / 2, raw, width, color="#c9cdd2", label="Uncorrected")
    ax.bar(x + width / 2, scaled, width, color="#1769aa", label="Transferable correction")
    ax.set_xticks(x, names)
    ax.set_ylabel(r"Frequency RMS / cm$^{-1}$")
    ax.legend(frameon=False, fontsize=8)
    for index, value in enumerate(scaled):
        ax.text(index + width / 2, value + 1.5, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    ax.text(-0.12, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=11)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{suffix}"), dpi=300)


if __name__ == "__main__":
    main()
