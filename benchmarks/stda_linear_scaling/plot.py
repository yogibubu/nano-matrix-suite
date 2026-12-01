#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
payload = json.loads((root / "results.json").read_text(encoding="utf-8"))
atoms = np.asarray([item["atoms"] for item in payload["records"]])
times = np.asarray([item["tda_seconds"] for item in payload["records"]])
nonzeros = np.asarray([item["operator_nonzeros"] for item in payload["records"]])
figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
axes[0].loglog(atoms, times, "o-", color="#135D8C", label="localized sTDA")
axes[0].loglog(atoms, times[0] * atoms / atoms[0], "--", color="#D0702D", label=r"$O(N)$")
axes[0].set(xlabel="Atoms", ylabel="Wall time / s")
axes[0].legend(frameon=False)
axes[0].text(0.05, 0.88, rf"fit $N^{{{payload['tda_exponent']:.3f}}}$", transform=axes[0].transAxes)
axes[1].plot(atoms, nonzeros / atoms, "o-", color="#3B7A57")
axes[1].set(xlabel="Atoms", ylabel="Operator nonzeros / atom")
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(root / "stda_linear_scaling.png", dpi=220)
figure.savefig(root / "stda_linear_scaling.pdf")
