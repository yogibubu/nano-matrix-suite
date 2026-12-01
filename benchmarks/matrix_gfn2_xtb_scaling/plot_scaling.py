#!/usr/bin/env python3
"""Plot the reproducible MATRIX-GFN2/native-xTB scaling campaign."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results" / "timings.json"
LARGE_INPUT = ROOT / "results" / "large_scaling.json"
LARGE_THREAD_INPUT = ROOT / "results" / "large_thread_scaling.json"
OUTPUT = ROOT / "results" / "matrix_gfn2_vs_xtb_scaling.png"
PDF_OUTPUT = ROOT / "results" / "matrix_gfn2_vs_xtb_scaling.pdf"


def main() -> None:
    payload = json.loads(INPUT.read_text(encoding="utf-8"))
    records = payload["records"]
    atoms = np.asarray([item["atoms"] for item in records], dtype=float)
    matrix = np.asarray([item["matrix_median_seconds"] for item in records])
    xtb = np.asarray([item["xtb_median_seconds"] for item in records])
    thread_data = payload.get("thread_scaling", ())
    large_thread_data = (
        json.loads(LARGE_THREAD_INPUT.read_text(encoding="utf-8"))
        if LARGE_THREAD_INPUT.exists() else None
    )
    large = json.loads(LARGE_INPUT.read_text(encoding="utf-8"))
    large_atoms = np.asarray([item["atoms"] for item in large], dtype=float)
    large_matrix = np.asarray(
        [item["matrix_median_seconds"] for item in large], dtype=float
    )
    asymptotic_atoms = large_atoms[-3:]
    asymptotic_matrix = large_matrix[-3:]
    fit_slope, fit_intercept = np.polyfit(
        np.log(asymptotic_atoms), np.log(asymptotic_matrix), 1
    )
    fit = np.exp(fit_intercept) * large_atoms**fit_slope
    final_doubling_slope = np.log(large_matrix[-1] / large_matrix[-2]) / np.log(2.0)
    linear_reference = asymptotic_matrix[0] * large_atoms / asymptotic_atoms[0]

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    colors = {"matrix": "#075985", "xtb": "#b45309"}

    axes[0].plot(
        atoms, matrix, "o-", lw=2.4, ms=7, color=colors["matrix"],
        label="MATRIX-GFN2",
    )
    axes[0].plot(
        atoms, xtb, "s-", lw=2.4, ms=6, color=colors["xtb"],
        label="native xTB 6.7.1",
    )
    axes[0].set_xlabel("Number of atoms")
    axes[0].set_ylabel("Energy + analytic gradient (s)")
    axes[0].set_title("Absolute wall time")
    axes[0].legend(frameon=True)
    axes[0].set_xticks(atoms)
    axes[0].set_xticklabels([str(int(value)) for value in atoms])
    if large_thread_data is not None:
        thread_data = large_thread_data["measurements"]
        thread_time_key = "seconds"
        thread_title = f"MATRIX throughput ({large_thread_data['atoms']} atoms)"
    else:
        thread_time_key = "matrix_seconds"
        thread_title = "MATRIX throughput"
    if thread_data:
        thread_axes = axes[0].inset_axes([0.57, 0.07, 0.39, 0.34])
        thread_count = np.asarray([item["threads"] for item in thread_data])
        thread_time = np.asarray([item[thread_time_key] for item in thread_data])
        thread_speedup = thread_time[0] / thread_time
        thread_axes.plot(thread_count, thread_speedup, "o-", color="#166534", lw=1.8)
        thread_axes.plot(thread_count, thread_count, ":", color="#6b7280", lw=1.2)
        thread_axes.set_title(thread_title, fontsize=8)
        thread_axes.set_xlabel("threads", fontsize=7)
        thread_axes.set_ylabel("speedup", fontsize=7)
        thread_axes.tick_params(labelsize=7)
        thread_axes.set_xticks(thread_count)

    axes[1].plot(
        large_atoms, large_matrix, "o-", lw=2.4, ms=7, color=colors["matrix"],
        label="MATRIX-GFN2 sparse route",
    )
    axes[1].plot(
        large_atoms, fit, "--", lw=2.0, color="#166534",
        label=fr"power-law fit: $N^{{{fit_slope:.2f}}}$",
    )
    axes[1].plot(
        large_atoms, linear_reference, ":", lw=2.0, color="#6b7280",
        label="ideal linear reference",
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Number of atoms")
    axes[1].set_ylabel("Energy + analytic gradient (s)")
    axes[1].set_title("Large sparse-system stress test")
    axes[1].legend(frameon=True)
    axes[1].text(
        0.04, 0.06,
        fr"last doubling: $N^{{{final_doubling_slope:.2f}}}$; "
        "isolated CH$_4$ fragments",
        transform=axes[1].transAxes, fontsize=9, color="#374151",
    )

    figure.suptitle(
        "MATRIX-GFN2 versus native xTB: crossover to the linear sparse regime",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.005,
        "One thread; left: completed small-system xTB cases. Right: native xTB does not complete the tested large systems; MATRIX-GFN2 sparse route.",
        ha="center",
        fontsize=9,
        color="#374151",
    )
    figure.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    figure.savefig(PDF_OUTPUT, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
