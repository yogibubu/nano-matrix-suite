#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
payload = json.loads((root / "results.json").read_text(encoding="utf-8"))
sizes = np.asarray([item["orbitals"] for item in payload["records"]])
timings = np.asarray([item["total_seconds"] for item in payload["records"]])
sparse_workspace = np.asarray(
    [item["orbital_coefficient_nonzeros"] + item["metric_nonzeros"] for item in payload["records"]]
)
figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
axes[0].loglog(sizes, timings, "o-", label="graph + gradient adjoint")
axes[0].loglog(sizes, timings[0] * sizes / sizes[0], "--", label=r"$O(N)$")
axes[0].set(xlabel="Localized orbitals", ylabel="Wall time / s")
axes[0].text(
    0.05,
    0.88,
    rf"all $N^{{{payload['total_time_exponent']:.2f}}}$; tail "
    rf"$N^{{{payload['asymptotic_total_time_exponent']:.2f}}}$",
    transform=axes[0].transAxes,
)
axes[0].legend(frameon=False, loc="lower right")
axes[1].loglog(sizes, sparse_workspace / 1.0e3, "o-", color="#3B7A57")
axes[1].loglog(
    sizes,
    sparse_workspace[0] / 1.0e3 * sizes / sizes[0],
    "--",
    color="#7A3B57",
    label=r"$O(N)$",
)
axes[1].set(xlabel="Localized orbitals", ylabel="Sparse workspace / thousand elements")
axes[1].text(
    0.05,
    0.88,
    rf"fit $N^{{{payload['sparse_workspace_exponent']:.2f}}}$",
    transform=axes[1].transAxes,
)
axes[1].legend(frameon=False)
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(root / "sf_tda_gradient_scaling.png", dpi=220)
figure.savefig(root / "sf_tda_gradient_scaling.pdf")
