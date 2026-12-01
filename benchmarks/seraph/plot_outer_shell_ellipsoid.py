"""Plot a composite/outer-solvent cluster with its simulation ellipsoid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xyz", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--solute-atoms", type=int, default=12)
    ap.add_argument("--first-shell-atoms", type=int, default=12)
    args = ap.parse_args()
    lines = args.xyz.read_text().splitlines()
    n = int(lines[0])
    xyz = np.asarray([[float(v) for v in row.split()[1:4]] for row in lines[2:2+n]])
    semiaxes = np.asarray(json.loads(args.manifest.read_text())["semiaxes_angstrom"])
    idx = np.arange(n)
    fig = plt.figure(figsize=(9, 7), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*xyz[idx < args.solute_atoms].T, s=42, c="crimson", label="uracil", depthshade=False)
    first = (idx >= args.solute_atoms) & (idx < args.solute_atoms + args.first_shell_atoms)
    ax.scatter(*xyz[first].T, s=24, c="royalblue", label="first shell", depthshade=False)
    ax.scatter(*xyz[idx >= args.solute_atoms + args.first_shell_atoms].T,
               s=5, c="lightsteelblue", alpha=.28, label="outer bath", depthshade=False)
    u = np.linspace(0, 2*np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    ex = semiaxes[0] * np.outer(np.cos(u), np.sin(v))
    ey = semiaxes[1] * np.outer(np.sin(u), np.sin(v))
    ez = semiaxes[2] * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(ex, ey, ez, rstride=3, cstride=3, color="darkorange", linewidth=.7,
                      alpha=.65, label="simulation ellipsoid")
    ax.set_title("Uracil + 4 H₂O: simulation ellipsoid")
    ax.legend(loc="upper left")
    # Remove the reference cuboid while retaining the molecular artists and
    # the ellipsoid itself.
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("white")
        axis.line.set_color("white")
        axis.set_ticks([])
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, transparent=False)


if __name__ == "__main__":
    main()
