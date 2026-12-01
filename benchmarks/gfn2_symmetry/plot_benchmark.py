#!/usr/bin/env python3
"""Plot measured MATRIX-GFN2 full versus symmetry-blocked ISCF timings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    records = payload["records"]
    labels = [
        f'{item["system"]}  ({item["point_group"]}, {item["ao_dimension"]} AO)'
        for item in records
    ]
    full = np.asarray([item["full_iscf_seconds"] for item in records])
    blocked = np.asarray([item["blocked_iscf_seconds"] for item in records])
    dimensions = np.asarray([item["ao_dimension"] for item in records])
    speedup = full / blocked
    memory = np.asarray([item["memory_reduction"] for item in records])
    y = np.arange(len(records))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
        }
    )
    figure, (timing_axis, scaling_axis) = plt.subplots(
        1, 2, figsize=(7.2, 4.35), gridspec_kw={"width_ratios": (1.55, 1.0)}
    )
    height = 0.36
    timing_axis.barh(y - height / 2, full, height, color="#4C78A8", label="full matrix")
    timing_axis.barh(
        y + height / 2,
        blocked,
        height,
        color="#E07A5F",
        label="symmetry blocks",
    )
    timing_axis.set_xscale("log")
    timing_axis.set_yticks(y, labels)
    timing_axis.invert_yaxis()
    timing_axis.set_xlabel("median ISCF wall time / s (log scale)")
    timing_axis.set_title("(a) Measured ISCF time")
    timing_axis.grid(axis="x", which="both", color="#D9D9D9", linewidth=0.6)
    timing_axis.legend(frameon=False, loc="upper right")

    groups = [item["point_group"] for item in records]
    palette = {
        group: color
        for group, color in zip(
            dict.fromkeys(groups),
            ("#4C78A8", "#59A14F", "#F28E2B", "#B07AA1", "#E15759", "#76B7B2"),
            strict=False,
        )
    }
    for index, item in enumerate(records):
        scaling_axis.scatter(
            dimensions[index],
            speedup[index],
            s=18.0 + 5.0 * memory[index],
            color=palette[item["point_group"]],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        if item["system"].startswith("Oh-"):
            scaling_axis.annotate(
                item["system"],
                (dimensions[index], speedup[index]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
            )
    for group, color in palette.items():
        scaling_axis.scatter([], [], color=color, label=group, s=28)
    scaling_axis.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
    scaling_axis.set_xlabel("complete AO dimension")
    scaling_axis.set_ylabel(r"ISCF speedup $t_{\rm full}/t_{\rm block}$")
    scaling_axis.set_title("(b) Speedup and storage reduction")
    scaling_axis.grid(color="#E5E5E5", linewidth=0.6)
    scaling_axis.legend(frameon=False, ncol=1, loc="upper right")
    scaling_axis.text(
        0.02,
        0.02,
        "marker area scales with\nfull/block matrix-memory ratio",
        transform=scaling_axis.transAxes,
        fontsize=7,
        va="bottom",
    )
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
