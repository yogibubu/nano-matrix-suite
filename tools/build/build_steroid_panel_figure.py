#!/usr/bin/env python3
"""Build the reproducible steroid-series validation figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from matrix_chem.topology.cycle_basis import elementary_cycle_basis
from matrix_switch import build_molecule_depiction_layout, parse_smiles
from matrix_switch.model import SwitchMolecularGraph


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "benchmarks" / "smith" / "steroid_polycyclic_reconstruction"
FIGURES = ROOT / "docs" / "papers" / "figures"
ORDER = ("estradiol", "testosterone", "progesterone", "cortisol", "aldosterone")
DISPLAY = {
    "estradiol": r"17$\beta$-estradiol",
    "testosterone": "Testosterone",
    "progesterone": "Progesterone",
    "cortisol": "Cortisol",
    "aldosterone": "Aldosterone",
}
COLORS = {"D5": "#63C7CF", "B6": "#E7B55A"}


def _target_rings(graph: SwitchMolecularGraph) -> dict[str, tuple[int, ...]]:
    rings, diagnostics = elementary_cycle_basis(
        graph,
        allowed_atoms=set(range(graph.natoms)),
    )
    if not diagnostics.complete:
        raise ValueError("SWITCH could not construct a complete steroid ring basis")
    adjacency = [set() for _ring in rings]
    for left in range(len(rings)):
        for right in range(left + 1, len(rings)):
            if len(set(rings[left]).intersection(rings[right])) >= 2:
                adjacency[left].add(right)
                adjacency[right].add(left)
    d_ring = next(index for index, ring in enumerate(rings) if len(ring) == 5)
    c_ring = next(index for index in adjacency[d_ring] if len(rings[index]) == 6)
    b_ring = next(
        index
        for index in adjacency[c_ring]
        if index != d_ring and len(rings[index]) == 6
    )
    return {"D5": rings[d_ring], "B6": rings[b_ring]}


def _draw_bond(axis, left: np.ndarray, right: np.ndarray, order: float) -> None:
    vector = right - left
    norm = np.linalg.norm(vector)
    normal = np.asarray((-vector[1], vector[0])) / max(norm, 1.0e-12)
    if order >= 1.8:
        offset = 0.045 * normal
        axis.plot(*(np.vstack((left + offset, right + offset)).T), color="#263746", lw=1.25)
        axis.plot(*(np.vstack((left - offset, right - offset)).T), color="#263746", lw=1.25)
    else:
        axis.plot(*(np.vstack((left, right)).T), color="#263746", lw=1.55)


def main() -> int:
    summary = json.loads((BENCHMARK / "results" / "summary.json").read_text())
    records = {
        (record["case"], record["target"]): record for record in summary["cases"]
    }
    figure, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), constrained_layout=True)
    flat = axes.ravel()
    for panel, name in enumerate(ORDER):
        axis = flat[panel]
        smiles = (BENCHMARK / "data" / f"{name}.smi").read_text().split()[0]
        graph = parse_smiles(smiles)
        layout = build_molecule_depiction_layout(
            graph,
            size=(800, 600),
            explicit_hydrogens=False,
        )
        coordinates = np.asarray(layout.coordinates, dtype=float)
        coordinates -= coordinates.mean(axis=0)
        targets = _target_rings(graph)
        for target in ("B6", "D5"):
            vertices = coordinates[np.asarray(targets[target], dtype=int)]
            center = vertices.mean(axis=0)
            angles = np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
            vertices = vertices[np.argsort(angles)]
            axis.add_patch(
                Polygon(vertices, closed=True, facecolor=COLORS[target], edgecolor="none", alpha=0.28)
            )
            axis.text(*center, target[0], ha="center", va="center", fontsize=8.5,
                      weight="bold", color="#314757")
        for bond in graph.bonds:
            _draw_bond(
                axis,
                coordinates[bond.left],
                coordinates[bond.right],
                float(bond.order),
            )
        for atom in graph.atoms:
            symbol = atom.symbol
            if symbol != "C":
                x, y = coordinates[atom.index]
                axis.text(x, y, symbol, ha="center", va="center", fontsize=10,
                          weight="bold", color="#B33A3A",
                          bbox={"boxstyle": "circle,pad=0.12", "fc": "white", "ec": "none"})
        d_record = records[(name, "D5")]
        b_record = records[(name, "B6")]
        maximum_rms = max(d_record["angle_rms_degrees"], b_record["angle_rms_degrees"])
        axis.set_title(f"{chr(97 + panel)})  {DISPLAY[name]}", loc="left", fontsize=11.5, weight="bold")
        axis.text(
            0.5,
            -0.02,
            f"D/B evaluations: {d_record['evaluations']}/{b_record['evaluations']}   "
            f"max RMS: {maximum_rms:.2f}$^\\circ$",
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#4D5D68",
        )
        span = np.ptp(coordinates, axis=0)
        margin = 0.16 * max(span)
        axis.set_xlim(coordinates[:, 0].min() - margin, coordinates[:, 0].max() + margin)
        axis.set_ylim(coordinates[:, 1].min() - margin, coordinates[:, 1].max() + margin)
        axis.set_aspect("equal")
        axis.axis("off")
    legend = flat[5]
    legend.axis("off")
    legend.text(0.05, 0.82, "One protocol, ten reconstructions", fontsize=15,
                weight="bold", color="#263746")
    legend.text(0.05, 0.66, "6-6-6-5 fused steroid nucleus", fontsize=11, color="#4D5D68")
    legend.add_patch(Polygon(((0.06, 0.49), (0.14, 0.49), (0.14, 0.57), (0.06, 0.57)),
                             transform=legend.transAxes, facecolor=COLORS["D5"], edgecolor="none", alpha=0.55))
    legend.text(0.18, 0.53, "terminal D-ring target", transform=legend.transAxes,
                va="center", fontsize=10)
    legend.add_patch(Polygon(((0.06, 0.36), (0.14, 0.36), (0.14, 0.44), (0.06, 0.44)),
                             transform=legend.transAxes, facecolor=COLORS["B6"], edgecolor="none", alpha=0.55))
    legend.text(0.18, 0.40, "central B-ring target", transform=legend.transAxes,
                va="center", fontsize=10)
    legend.text(0.05, 0.22, "10/10 accepted", fontsize=14, weight="bold", color="#287A67")
    legend.text(0.05, 0.11, r"max CP residual $< 4.8\times10^{-12}$ Å",
                fontsize=10, color="#4D5D68")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(FIGURES / f"steroid_hormone_reconstruction.{suffix}", dpi=320,
                       bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
