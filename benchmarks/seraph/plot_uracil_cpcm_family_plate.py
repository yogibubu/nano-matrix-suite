"""Editorial multipanel plate for the uracil four-water solution families."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _read_xyz(path: Path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2+n]]
    return np.asarray([[float(v) for v in row[1:4]] for row in rows])


def _ellipsoid(ax, semiaxes):
    u = np.linspace(0, 2*np.pi, 36)
    v = np.linspace(0, np.pi, 20)
    x = semiaxes[0] * np.outer(np.cos(u), np.sin(v))
    y = semiaxes[1] * np.outer(np.sin(u), np.sin(v))
    z = semiaxes[2] * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, rstride=3, cstride=3, color="#d97706",
                      linewidth=.42, alpha=.55)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--family-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--solute-atoms", type=int, default=12)
    ap.add_argument("--first-shell-waters", type=int, default=4)
    args = ap.parse_args()
    records = json.loads(args.records.read_text())["records"]
    tight_energies = np.asarray([float(r["tight_total_energy_hartree"]) for r in records])
    tight_relative = (tight_energies - np.min(tight_energies)) * 627.509474
    nfamily = len(records)
    # Two columns keep the molecular arrangements legible in the final
    # manuscript-width figure; the sixth slot is intentionally left blank.
    ncols = 2
    nrows = int(np.ceil(nfamily / ncols))
    fig = plt.figure(figsize=(13.5, 12.0), dpi=220,
                     facecolor="white")
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    cmap_solute = "#b91c1c"
    cmap_first = "#2563eb"
    cmap_outer = "#93c5fd"
    max_axis = 0.0
    plots = []
    for i, record in enumerate(records):
        manifest = args.family_root / f"family_{i+1:02d}" / "uracil_4w.json"
        data = json.loads(manifest.read_text())
        xyz = _read_xyz(args.family_root / f"family_{i+1:02d}" / "uracil_4w_4shell.xyz")
        max_axis = max(max_axis, max(data["semiaxes_angstrom"]))
        plots.append((record, data, xyz))
    lim = 1.07 * max_axis
    for i, (record, data, xyz) in enumerate(plots):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        idx = np.arange(len(xyz))
        ax.scatter(*xyz[idx < args.solute_atoms].T, s=19, c=cmap_solute,
                   alpha=.96, depthshade=False)
        first_atoms = args.first_shell_waters * 3
        first_oxygen = xyz[args.solute_atoms:args.solute_atoms+first_atoms:3]
        ax.scatter(*first_oxygen.T, s=28, c=cmap_first, alpha=.98,
                   depthshade=False)
        outer = xyz[args.solute_atoms+first_atoms:]
        outer_oxygen = outer.reshape(-1, 3, 3).mean(axis=1)
        ax.scatter(*outer_oxygen.T, s=2.2, c=cmap_outer, alpha=.18,
                   depthshade=False)
        _ellipsoid(ax, data["semiaxes_angstrom"])
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=19, azim=34)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor("white")
            axis.line.set_color("white")
            axis.set_ticks([])
        dE = float(tight_relative[i])
        density = float(data["cropped_density_angstrom3"])
        ax.set_title(f"{letters[i]}  Family {i+1}   ΔE$_{{\\mathrm{{tight}}}}$ = {dE:.2f} kcal mol⁻¹\n"
                     f"ρ = {density:.4f} Å⁻³", fontsize=11, pad=3,
                     fontweight="semibold")
    for j in range(nfamily, nrows*ncols):
        ax = fig.add_subplot(nrows, ncols, j+1)
        ax.axis("off")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=cmap_solute, label="uracil"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=cmap_first, label="first shell (4 H₂O)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=cmap_outer, alpha=.65, label="outer bath"),
        plt.Line2D([], [], color="#d97706", linewidth=1.2, label="simulation ellipsoid"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .005), fontsize=10)
    fig.suptitle("Uracil microsolvation in water: CPCM first-shell families and outer solvent",
                 fontsize=16, fontweight="bold", y=.975)
    fig.text(.5, .935, "Each panel is one CYPHER medoid; ΔE is from the common tight CPCM+wall+cavitation reranking, and the orange boundary is defined by uracil + 4 H₂O.",
             ha="center", fontsize=10, color="#374151")
    fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.095, wspace=.02, hspace=.20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white")


if __name__ == "__main__":
    main()
