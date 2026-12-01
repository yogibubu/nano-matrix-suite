#!/usr/bin/env python3
"""Generate the data figures used by the LOCK JCP manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIGURES = HERE / "figures"
MALON = ROOT / "examples" / "lock" / "malonaldehyde_pes"
DMTP = ROOT / "examples" / "lock" / "dmtp_pi_qm" / "qm_predicate_refinement"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GRAY = "#666666"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def finish(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def hierarchy() -> None:
    data = load(MALON / "cdms_j50_hierarchy.json")
    candidates = data["candidates"]
    labels = [item["label"].replace("+", " + ") for item in candidates]
    holdout = np.array([item["holdout_rms_MHz"] for item in candidates])
    prospective = np.array([item["prospective_rms_MHz"] for item in candidates])
    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 3.25), constrained_layout=True)
    left = ax.bar(x - width / 2, holdout, width, color=BLUE, label=r"Holdout, $J\leq50$")
    right = ax.bar(x + width / 2, prospective, width, color=ORANGE, label=r"Prospective, $J=51$--60")
    ax.set_yscale("log")
    ax.set_ylim(0.045, 2.25)
    ax.set_ylabel("Frequency RMS / MHz")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", which="both", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.bar_label(left, labels=[f"{v:.3f}" for v in holdout], padding=3, fontsize=8)
    ax.bar_label(right, labels=[f"{v:.3f}" for v in prospective], padding=3, fontsize=8)
    ax.annotate(
        "selected",
        xy=(x[-1] + width / 2, prospective[-1]),
        xytext=(x[-1] + 0.48, 1.25),
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8},
        fontsize=8,
        color=GRAY,
        ha="center",
    )
    finish(fig, "malonaldehyde_model_hierarchy")


def residuals() -> None:
    data = load(MALON / "cdms_j50_full_residual_analysis.json")
    by_j = data["groups"]["J_max"]
    j_values = np.array(sorted(int(key) for key in by_j))
    rms = np.array([by_j[str(j)]["rms_MHz"] for j in j_values])
    families = data["groups"]["parent_family"]
    names = ["state-0", "state-1", "tunneling-changing"]
    pretty = ["state 0", "state 1", "tunneling-changing"]
    family_rms = np.array([families[name]["rms_MHz"] for name in names])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.05), gridspec_kw={"width_ratios": [1.45, 1]}, constrained_layout=True)
    ax1.plot(j_values, rms, marker="o", ms=4.2, lw=1.7, color=BLUE)
    ax1.fill_between(j_values, 0, rms, color=BLUE, alpha=0.10)
    ax1.set_xlabel(r"Upper-state $J$")
    ax1.set_ylabel("Prospective RMS / MHz")
    ax1.set_xticks(j_values)
    ax1.grid(color="#dddddd", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, ha="left", va="top", fontweight="bold")

    colors = [BLUE, GREEN, ORANGE]
    bars = ax2.barh(np.arange(3), family_rms, color=colors)
    ax2.set_yticks(np.arange(3), pretty)
    ax2.invert_yaxis()
    ax2.set_xlabel("Prospective RMS / MHz")
    ax2.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.bar_label(bars, labels=[f"{v:.3f}" for v in family_rms], padding=3, fontsize=8)
    ax2.set_xlim(0, 0.70)
    ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, ha="left", va="top", fontweight="bold")
    finish(fig, "malonaldehyde_prospective_residuals")


def dmtp_shifts() -> None:
    data = load(DMTP / "QM_vs_fitted_parameters.json")
    data = [item for item in data if "derived" not in item["quantity"]]
    delta_k = next(item for item in data if item["quantity"] == "delta_K")
    regular = [item for item in data if item is not delta_k]
    labels = [item["quantity"] for item in regular]
    labels = [
        label.replace("mean diagonal F", r"mean $F_{ii}$")
        .replace("mean F12", r"mean $F_{12}$")
        .replace("RMS rho_", r"RMS $\rho_") + ("$" if "rho_" in label else "")
        for label in labels
    ]
    labels = [label.replace("c_phi", r"$c_{\phi_") + ("}$" if "c_phi" in label else "") for label in labels]
    labels = [label.replace("Delta_", r"$\Delta_") + ("$" if "Delta_" in label else "") for label in labels]
    labels = [label.replace("delta_J", r"$\delta_J$") for label in labels]
    values = np.array([item["change_percent"] for item in regular])
    colors = np.where(values >= 0, BLUE, ORANGE)
    y = np.arange(len(values))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 4.5), gridspec_kw={"width_ratios": [3.7, 1]}, constrained_layout=True)
    bars = ax1.barh(y, values, color=colors)
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.axvline(0, color="#333333", lw=0.7)
    ax1.set_xlabel("Change from QM initial value / %")
    ax1.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.text(0.01, 0.99, "(a)", transform=ax1.transAxes, ha="left", va="top", fontweight="bold")
    for bar, value in zip(bars, values):
        align = "left" if value >= 0 else "right"
        offset = 0.45 if value >= 0 else -0.45
        ax1.text(value + offset, bar.get_y() + bar.get_height() / 2, f"{value:+.1f}", va="center", ha=align, fontsize=7.5)
    ax1.set_xlim(min(-23, values.min() - 3), max(14, values.max() + 3))

    value = delta_k["change_percent"]
    ax2.bar([0], [value], color=RED, width=0.55)
    ax2.set_xticks([0], [r"$\delta_K$"])
    ax2.set_ylim(0, 520)
    ax2.set_ylabel("Change from QM initial value / %")
    ax2.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.text(0, value + 12, f"{value:+.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.text(0.04, 0.99, "(b)", transform=ax2.transAxes, ha="left", va="top", fontweight="bold")
    finish(fig, "dmtp_qm_to_fit_shifts")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    hierarchy()
    residuals()
    dmtp_shifts()


if __name__ == "__main__":
    main()
