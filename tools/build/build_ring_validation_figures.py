#!/usr/bin/env python3
"""Build publication figures for the general-ring SONIC validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.patheffects as path_effects
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import (  # noqa: E402
    build_topology_objects,
    read_geometry,
    topology_snapshot_from_xyzin,
)
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_smith import build_gic_definition_from_xyzin  # noqa: E402


RESULTS = ROOT / "benchmarks" / "smith" / "ring_validation" / "results"
RECONSTRUCTION_RESULTS = (
    ROOT / "benchmarks" / "smith" / "ring_reconstruction_comparison" / "results"
)
OUTPUT = ROOT / "docs" / "papers" / "figures"

NAVY = "#12304a"
AMBER = "#d89422"
TEAL = "#15958f"
VIOLET = "#7857a6"
BLUE = "#397ab7"
GREY = "#6b7379"
LIGHT_GREY = "#d9dcde"
WARM_WHITE = "#fcfbf8"

FAMILY_STYLE = {
    "cremer_pople_cartesian": ("Cremer–Pople", NAVY, "o"),
    "triangular_flap": ("balanced-flap SONIC", TEAL, "o"),
    "charm": ("CHARM", AMBER, "s"),
    "local_u_fourier": ("local-$U$", VIOLET, "^"),
    "legacy_dihedral_fourier": ("legacy dihedrals", GREY, "x"),
}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.2,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "figure.facecolor": WARM_WHITE,
            "axes.facecolor": "#f6f9fa",
            "savefig.facecolor": WARM_WHITE,
            "pdf.fonttype": 42,
        }
    )


def _save(figure: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.035)
    figure.savefig(OUTPUT / f"{stem}.png", dpi=450, bbox_inches="tight", pad_inches=0.035)
    plt.close(figure)


def _polish_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("#f6f9fa")
    axis.grid(axis="y", color="#dbe7eb", lw=0.65, alpha=0.9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#92a8b2")
    axis.spines[["left", "bottom"]].set_linewidth(0.75)
    axis.tick_params(color="#92a8b2", length=2.8)
    axis.title.set_color(NAVY)


def build_scaling_figure() -> None:
    rows = _rows(RESULTS / "conditioning" / "summary.csv")
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)
    panels = (
        ("condition_median", "median condition number", True),
        ("coupling_median", "stretch/bend coupling", False),
        ("atom_support_mean", "atoms per coordinate row", False),
    )
    for family, (label, color, marker) in FAMILY_STYLE.items():
        selected = sorted(
            (row for row in rows if row["model"] == family),
            key=lambda row: int(row["ring_size"]),
        )
        if not selected:
            continue
        sizes = np.asarray([int(row["ring_size"]) for row in selected])
        for axis, (field, ylabel, logarithmic) in zip(axes, panels, strict=True):
            values = np.asarray([float(row[field]) for row in selected])
            axis.plot(
                sizes,
                values,
                color=color,
                marker=marker,
                ms=3.2,
                lw=1.75,
                alpha=0.72 if family == "legacy_dihedral_fourier" else 1.0,
                ls="--" if family == "legacy_dihedral_fourier" else "-",
                label=label,
            )
            if logarithmic:
                axis.set_yscale("log")
            axis.set_xlabel("ring size, $N$")
            axis.set_ylabel(ylabel)
            axis.set_xticks((5, 8, 12, 16))
            _polish_axis(axis)
    axes[0].set_title("A  Numerical chart")
    axes[1].set_title("B  Mechanical separation")
    axes[2].set_title("C  Locality")
    axes[2].legend(
        frameon=True,
        fancybox=True,
        facecolor="white",
        edgecolor="#dbe7eb",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.02),
    )
    figure.suptitle(
        "The ring grows; the balanced-flap SONIC remains a four-atom object",
        color=NAVY,
        fontsize=10.2,
        y=1.06,
    )
    _save(figure, "ring_coordinate_scaling")


def _projection(coordinates: np.ndarray) -> np.ndarray:
    centered = coordinates - np.mean(coordinates, axis=0)
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    return centered @ vh[:2].T


def _representative_flaps(contract: Path) -> list[tuple[int, ...]]:
    definition = build_gic_definition_from_xyzin(
        contract,
        symmetrize=False,
        ring_puckering_model="triangular_flap",
    )
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    flaps = []
    for coordinate in definition.gics:
        if coordinate.family != "RING_PUCKER_COMPONENT":
            continue
        primitive = primitive_by_id[coordinate.primitive_id]
        atoms = tuple(int(atom) - 1 for atom in primitive.atoms)
        if len(atoms) == 4:
            flaps.append(atoms)
    if len(flaps) <= 1:
        return flaps
    return [flaps[0], flaps[-1]]


def _draw_molecule(axis: plt.Axes, system: str, title: str) -> None:
    card = FancyBboxPatch(
        (0.015, 0.015),
        0.97,
        0.97,
        boxstyle="round,pad=0.018,rounding_size=0.04",
        transform=axis.transAxes,
        facecolor="#f5f9fa",
        edgecolor="#d8e7e8",
        linewidth=0.8,
        zorder=-5,
    )
    card.set_path_effects(
        [path_effects.SimplePatchShadow(offset=(1.0, -1.0), alpha=0.10), path_effects.Normal()]
    )
    axis.add_patch(card)
    xyz = RESULTS / "references" / f"{system}.xyz"
    contract = RESULTS / "backtransformation" / "contracts" / f"{system}_triangular_flap.xyzin"
    geometry = read_geometry(xyz)
    points = _projection(np.asarray(geometry.coordinates_angstrom, dtype=float))
    snapshot = topology_snapshot_from_xyzin(contract)
    for left, right in snapshot["bonds"]:
        left -= 1
        right -= 1
        heavy = geometry.atoms[left] != "H" and geometry.atoms[right] != "H"
        axis.plot(
            points[[left, right], 0],
            points[[left, right], 1],
            color=NAVY if heavy else LIGHT_GREY,
            lw=1.25 if heavy else 0.45,
            zorder=1,
        )
    flaps = _representative_flaps(contract)
    for index, atoms in enumerate(flaps):
        color = TEAL if index == 0 else AMBER
        first, hinge_left, hinge_right, last = atoms
        for triangle in ((first, hinge_left, hinge_right), (hinge_left, hinge_right, last)):
            axis.add_patch(
                Polygon(
                    points[list(triangle)],
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.16,
                    lw=1.0,
                    zorder=2,
                )
            )
        axis.plot(
            points[[hinge_left, hinge_right], 0],
            points[[hinge_left, hinge_right], 1],
            color=color,
            lw=2.5,
            solid_capstyle="round",
            zorder=3,
        )
        axis.scatter(points[list(atoms), 0], points[list(atoms), 1], s=15, color=color, zorder=4)
    atom_colors = {"C": NAVY, "O": "#b33b32", "N": BLUE, "S": AMBER, "H": LIGHT_GREY}
    for index, atom in enumerate(geometry.atoms):
        axis.scatter(
            points[index, 0],
            points[index, 1],
            s=18 if atom != "H" else 4,
            color=atom_colors.get(atom, GREY),
            edgecolor=WARM_WHITE,
            linewidth=0.35,
            zorder=5,
        )
    ring_rows = len(
        [
            coordinate
            for coordinate in build_gic_definition_from_xyzin(contract).gics
            if coordinate.family == "RING_PUCKER_COMPONENT"
        ]
    )
    axis.set_title(title, color=NAVY, pad=3.0, fontweight="bold")
    axis.text(
        0.5,
        -0.02,
        f"{snapshot['ring_count']} cycle{'s' if snapshot['ring_count'] != 1 else ''} / {ring_rows} independent rows",
        transform=axis.transAxes,
        ha="center",
        va="top",
        color=GREY,
        fontsize=6.7,
    )
    axis.set_aspect("equal")
    axis.axis("off")


def _draw_toc_molecule(
    axis: plt.Axes,
    system: str,
    *,
    center: tuple[float, float],
    width: float,
    highlight: bool = False,
    alpha: float = 1.0,
) -> None:
    xyz = RESULTS / "references" / f"{system}.xyz"
    contract = RESULTS / "backtransformation" / "contracts" / f"{system}_triangular_flap.xyzin"
    geometry = read_geometry(xyz)
    heavy = np.asarray([atom != "H" for atom in geometry.atoms])
    points = _projection(np.asarray(geometry.coordinates_angstrom, dtype=float))
    heavy_points = points[heavy]
    span = max(float(np.ptp(heavy_points[:, 0])), float(np.ptp(heavy_points[:, 1])), 1.0e-8)
    points = (points - np.mean(heavy_points, axis=0)) * (width / span)
    points += np.asarray(center)
    snapshot = topology_snapshot_from_xyzin(contract)
    for left, right in snapshot["bonds"]:
        left -= 1
        right -= 1
        if not (heavy[left] and heavy[right]):
            continue
        axis.plot(
            points[[left, right], 0],
            points[[left, right], 1],
            color=NAVY,
            lw=2.0 if width > 1.0 else 1.25,
            alpha=alpha,
            solid_capstyle="round",
            zorder=2,
        )
    if highlight:
        flaps = _representative_flaps(contract)
        if flaps:
            first, hinge_left, hinge_right, last = flaps[0]
            for triangle, color in (
                ((first, hinge_left, hinge_right), TEAL),
                ((hinge_left, hinge_right, last), AMBER),
            ):
                axis.add_patch(
                    Polygon(
                        points[list(triangle)],
                        closed=True,
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.24,
                        lw=1.1,
                        zorder=3,
                    )
                )
            axis.plot(
                points[[hinge_left, hinge_right], 0],
                points[[hinge_left, hinge_right], 1],
                color=TEAL,
                lw=3.8,
                solid_capstyle="round",
                zorder=4,
            )
    for index, atom in enumerate(geometry.atoms):
        if atom == "H":
            continue
        axis.scatter(
            points[index, 0],
            points[index, 1],
            s=22 if width > 1.0 else 11,
            color=NAVY,
            edgecolor=WARM_WHITE,
            linewidth=0.55,
            alpha=alpha,
            zorder=5,
        )


def build_toc_figure() -> None:
    artwork = OUTPUT / "ring_coordinates_toc_art_v2.png"
    if not artwork.exists():
        raise FileNotFoundError(f"missing graphical TOC artwork: {artwork}")
    pixels = plt.imread(artwork)
    target_aspect = 3.33 / 1.88
    source_height, source_width = pixels.shape[:2]
    crop_height = int(round(source_width / target_aspect))
    if crop_height > source_height:
        crop_width = int(round(source_height * target_aspect))
        left = (source_width - crop_width) // 2
        pixels = pixels[:, left : left + crop_width]
    else:
        bottom = (source_height - crop_height) // 2
        pixels = pixels[bottom : bottom + crop_height]
    figure = plt.figure(figsize=(3.33, 1.88))
    axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axis.imshow(pixels, interpolation="lanczos", aspect="auto")
    axis.axis("off")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "ring_coordinates_toc.pdf", dpi=600, pad_inches=0)
    figure.savefig(OUTPUT / "ring_coordinates_toc.png", dpi=600, pad_inches=0)
    plt.close(figure)


def build_flap_construction_figure() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.65), gridspec_kw={"width_ratios": (1.2, 1.0)})
    figure.subplots_adjust(left=0.035, right=0.975, bottom=0.12, top=0.80, wspace=0.14)
    _draw_molecule(axes[0], "cyclohexane", "A  Curvilinear working geometry")
    axis = axes[1]
    card = FancyBboxPatch(
        (0.015, 0.015), 0.97, 0.97,
        boxstyle="round,pad=0.018,rounding_size=0.04",
        transform=axis.transAxes, facecolor="#f5f9fa", edgecolor="#d8e7e8",
        linewidth=0.8, zorder=-5,
    )
    card.set_path_effects(
        [path_effects.SimplePatchShadow(offset=(1.0, -1.0), alpha=0.10), path_effects.Normal()]
    )
    axis.add_patch(card)
    angles = np.deg2rad([90, 30, -30, -90, -150, 150])
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    axis.plot(*np.vstack((points, points[0])).T, color=NAVY, lw=2.0, zorder=2)
    root = points[[0, 2, 4]]
    axis.add_patch(Polygon(root, closed=True, facecolor=TEAL, edgecolor=TEAL, alpha=0.15, lw=1.4))
    for left, right in ((0, 2), (2, 4), (4, 0)):
        axis.plot(points[[left, right], 0], points[[left, right], 1], color=TEAL, lw=3.0, zorder=3)
    for index, point in enumerate(points):
        axis.scatter(*point, s=105, color="white", edgecolor=NAVY, linewidth=1.3, zorder=4)
        axis.text(*point, str(index), color=NAVY, fontsize=8.0, ha="center", va="center", zorder=5)
    axis.annotate(
        "one signed flap per dual-tree edge",
        xy=(0.0, -0.02), xytext=(0.0, -1.35), ha="center", color=GREY, fontsize=7.0,
        arrowprops={"arrowstyle": "-|>", "color": AMBER, "lw": 1.25},
    )
    axis.set_xlim(-1.35, 1.35)
    axis.set_ylim(-1.55, 1.20)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title("B  Balanced root triangle (0, 2, 4)", color=NAVY, fontweight="bold", pad=3.0)
    figure.suptitle(
        "A deterministic topology becomes a sparse four-atom coordinate",
        color=NAVY, fontsize=10.5, fontweight="bold", y=0.96,
    )
    _save(figure, "ring_flap_construction")


def build_topology_gallery() -> None:
    systems = (
        ("cyclopentane", "five-membered"),
        ("cyclohexane", "six-membered"),
        ("cyclohexadecane", "macrocycle"),
        ("azulene", "fused aromatic"),
        ("decalin", "fused saturated"),
        ("spiro_4_5_decane", "spiro"),
        ("norbornane", "bridged"),
        ("cubane", "cage"),
    )
    figure, axes = plt.subplots(2, 4, figsize=(7.2, 4.15), constrained_layout=False)
    figure.subplots_adjust(left=0.025, right=0.985, bottom=0.14, top=0.82, wspace=0.10, hspace=0.26)
    for axis, (system, title) in zip(axes.reshape(-1), systems, strict=True):
        _draw_molecule(axis, system, title)
    figure.suptitle(
        "One local construction, from ordinary rings to shared-atom topologies",
        color=NAVY,
        fontsize=10.4,
        fontweight="bold",
        y=0.965,
    )
    figure.text(
        0.5,
        0.025,
        "Representative flaps remain local; global rank reduction resolves shared atoms and cage constraints.",
        ha="center",
        color=GREY,
        fontsize=7.2,
    )
    _save(figure, "ring_sonic_topology_gallery")


def build_operational_figure() -> None:
    hessian_rows = _rows(RESULTS / "hessian_locality" / "samples.csv")
    back_rows = _rows(RESULTS / "backtransformation" / "samples.csv")
    systems = (
        "cyclopentane",
        "tetrahydrofuran",
        "cyclohexane",
        "oxane",
        "cycloheptane",
        "cyclooctane",
        "cyclononane",
        "cyclodecane",
        "cyclododecane",
        "cyclohexadecane",
        "azulene",
        "decalin",
        "spiro_4_5_decane",
        "norbornane",
    )
    labels = ("C5", "THF", "C6", "Ox", "C7", "C8", "C9", "C10", "C12", "C16", "Az", "Dec", "Spi", "Nbn")
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), constrained_layout=True)
    for family in (
        "cremer_pople_cartesian",
        "triangular_flap",
        "charm",
        "local_u_fourier",
    ):
        label, color, marker = FAMILY_STYLE[family]
        medians = []
        for system in systems:
            values = [
                float(row["normalized_ring_skeleton_rms"])
                for row in hessian_rows
                if row["system"] == system and row["family"] == family
            ]
            medians.append(float(np.median(values)))
        axes[0].plot(range(len(systems)), medians, color=color, marker=marker, ms=4.0, lw=1.65, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xticks(range(len(systems)), labels, rotation=45, ha="right")
    axes[0].axvline(9.5, color=LIGHT_GREY, lw=0.8)
    axes[0].text(4.5, 0.97, "monocycles", transform=axes[0].get_xaxis_transform(), ha="center", va="top", color=GREY, fontsize=6.8)
    axes[0].text(11.7, 0.97, "complex topology", transform=axes[0].get_xaxis_transform(), ha="center", va="top", color=GREY, fontsize=6.8)
    axes[0].set_ylabel("normalized ring–skeleton Hessian coupling")
    _polish_axis(axes[0])
    axes[0].set_title("A  xTB Hessian locality")

    for family in (
        "cremer_pople_cartesian",
        "triangular_flap",
        "charm",
        "local_u_fourier",
        "legacy_dihedral_fourier",
    ):
        label, color, marker = FAMILY_STYLE[family]
        selected = [row for row in back_rows if row["family"] == family and int(row["active_b_rows"]) > 0]
        axes[1].scatter(
            [int(row["active_b_rows"]) for row in selected],
            [max(float(row["coordinate_residual_norm"]), 1.0e-17) for row in selected],
            s=20,
            marker=marker,
            color=color,
            alpha=0.78,
            label=label,
        )
    axes[1].set_yscale("log")
    axes[1].axhline(1.0e-8, color=LIGHT_GREY, lw=0.9, ls="--")
    axes[1].text(12.8, 1.5e-8, "acceptance threshold", ha="right", va="bottom", color=GREY, fontsize=6.6)
    axes[1].set_xlabel("active rows of $B$ (ring rows only)")
    axes[1].set_ylabel("final coordinate residual")
    _polish_axis(axes[1])
    axes[1].set_title("B  Selective back-transformation")
    axes[1].legend(
        frameon=True, fancybox=True, facecolor="white", edgecolor="#dbe7eb",
        loc="upper right", fontsize=6.4, ncol=2,
    )
    figure.suptitle(
        "Sparse in the Wilson matrix, weakly mixed in the force field",
        color=NAVY,
        fontsize=10.4,
        fontweight="bold",
        y=1.04,
    )
    _save(figure, "ring_sonic_operational_validation")


def build_reconstruction_comparison_figure() -> None:
    rows = _rows(RECONSTRUCTION_RESULTS / "cyclooctane_table_iii.csv")
    figure = plt.figure(figsize=(7.2, 2.7), constrained_layout=True)
    grid = figure.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 1.24))
    axes = [figure.add_subplot(grid[0, index]) for index in range(3)]

    for axis, conformation, title in zip(
        axes[:2], ("BB", "C"), ("A  Boat–boat targets", "B  Chair targets"), strict=True
    ):
        selected = [row for row in rows if row["conformation"] == conformation]
        amplitude = [float(row["amplitude_angstrom"]) for row in selected]
        published = [float(row["published_rra_angle_rms_degrees"]) for row in selected]
        matrix = [float(row["matrix_angle_rms_degrees"]) for row in selected]
        axis.plot(
            amplitude,
            published,
            color=GREY,
            marker="o",
            ms=4.2,
            lw=1.55,
            ls="--",
            label="published RRA",
        )
        axis.plot(
            amplitude,
            matrix,
            color=TEAL,
            marker="o",
            ms=4.5,
            lw=2.05,
            label="Present reconstruction",
        )
        axis.fill_between(amplitude, matrix, published, color=TEAL, alpha=0.12)
        axis.set_xlabel("target amplitude, $Q$ (Å)")
        axis.set_ylabel("ring-angle RMS change (deg)")
        axis.set_title(title, loc="left", fontweight="bold")
        _polish_axis(axis)
    axes[0].legend(
        frameon=True,
        fancybox=True,
        facecolor="white",
        edgecolor="#dbe7eb",
        loc="upper right",
        fontsize=6.8,
    )
    axes[1].annotate(
        "4.40° → 3.15°",
        xy=(0.8, 3.1517),
        xytext=(0.62, 1.0),
        color=NAVY,
        fontsize=7.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )

    scope_axis = axes[2]
    scope_axis.set_xlim(0, 1)
    scope_axis.set_ylim(-0.7, 4.8)
    scope_axis.axis("off")
    scope_axis.set_title("C  Demonstrated scope", loc="left", fontweight="bold", color=NAVY)
    rows_scope = (
        ("ring size", "5–8", "4–16"),
        ("unequal / rigid bonds", "explicit", "C=C validated"),
        ("substituent repositioning", "dedicated", "validated"),
        ("substituent × polycycle", "not shown", "validated"),
        ("symmetry reduction", "future work", "validated"),
        ("fused / spiro", "future work", "validated"),
        ("bridged / cage", "not shown", "validated"),
    )
    scope_axis.text(0.59, 4.35, "RRA", color=GREY, ha="center", fontsize=7.2, fontweight="bold")
    scope_axis.text(0.85, 4.35, "THIS WORK", color=TEAL, ha="center", fontsize=7.2, fontweight="bold")
    for index, (label, rra, matrix) in enumerate(rows_scope):
        y = 3.65 - 0.62 * index
        background = FancyBboxPatch(
            (0.01, y - 0.29),
            0.98,
            0.58,
            boxstyle="round,pad=0.018,rounding_size=0.04",
            facecolor="white" if index % 2 == 0 else "#edf5f6",
            edgecolor="#dbe7eb",
            lw=0.5,
        )
        scope_axis.add_patch(background)
        scope_axis.text(0.04, y, label, va="center", color=NAVY, fontsize=5.45)
        scope_axis.text(0.59, y, rra, va="center", ha="center", color=GREY, fontsize=5.15)
        scope_axis.text(
            0.85,
            y,
            matrix,
            va="center",
            ha="center",
            color=TEAL,
            fontsize=5.15,
            fontweight="bold",
        )
    figure.suptitle(
        "Same cyclooctane targets, lower distortion—and complete-molecule control",
        color=NAVY,
        fontsize=10.4,
        fontweight="bold",
        y=1.04,
    )
    _save(figure, "ring_reconstruction_comparison")


def build_complete_molecule_reconstruction_figure() -> None:
    """Show the actual detach/reconstruct/reposition/validate workflow."""

    case = "3S-5S-dichloro-1-2-dithiolane"
    base = ROOT / "benchmarks" / "smith" / "rra_substituted_cases"
    source = read_geometry(base / "data" / f"{case}.smi")
    product = read_geometry(base / "results" / case / "ring-reconstructed.xyz")
    numbers = tuple(int(atomic_number(atom) or 0) for atom in source.atoms)
    _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
        source.coordinates_angstrom,
        numbers,
    )
    ring = tuple(int(atom) for atom in ringset.rings[0].atoms)
    ring_set = set(ring)
    initial = np.asarray(source.coordinates_angstrom, dtype=float)
    final = np.asarray(product.coordinates_angstrom, dtype=float)
    initial_center = np.mean(initial[list(ring)], axis=0)
    final_center = np.mean(final[list(ring)], axis=0)
    mobile = final[list(ring)] - final_center
    reference = initial[list(ring)] - initial_center
    left, _singular, right = np.linalg.svd(mobile.T @ reference)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    aligned_final = (final - final_center) @ rotation + initial_center
    _u, _s, axes = np.linalg.svd(reference, full_matrices=False)
    basis = axes[:2].T
    initial_2d = (initial - initial_center) @ basis
    final_2d = (aligned_final - initial_center) @ basis

    figure = plt.figure(figsize=(7.25, 2.35))
    grid = figure.add_gridspec(1, 5, width_ratios=(1.08, 0.92, 0.92, 1.08, 0.85), wspace=0.10)
    molecule_axes = [figure.add_subplot(grid[0, index]) for index in range(4)]
    validation = figure.add_subplot(grid[0, 4])
    stages = (
        ("1", "complete reference", initial_2d, "full"),
        ("2", "detach components", initial_2d, "faded"),
        ("3", "bare target ring", final_2d, "ring"),
        ("4", "proper reattachment", final_2d, "full"),
    )
    colors = {"H": "#c9ced1", "C": NAVY, "S": AMBER, "CL": TEAL}
    sizes = {"H": 12.0, "C": 35.0, "S": 48.0, "CL": 52.0}
    normalized_bonds = tuple(tuple(sorted((int(a), int(b)))) for a, b in graph.bonds)
    ring_bonds = {
        tuple(sorted((ring[index], ring[(index + 1) % len(ring)])))
        for index in range(len(ring))
    }
    for axis, (number, title, coordinates, mode) in zip(
        molecule_axes,
        stages,
        strict=True,
    ):
        axis.set_aspect("equal")
        axis.axis("off")
        card = FancyBboxPatch(
            (0.01, 0.03),
            0.98,
            0.91,
            transform=axis.transAxes,
            boxstyle="round,pad=0.018,rounding_size=0.04",
            facecolor="#f5f9fa",
            edgecolor="#d8e7e8",
            lw=0.7,
            zorder=-10,
        )
        axis.add_patch(card)
        for bond in normalized_bonds:
            visible = mode == "full" or bond in ring_bonds
            alpha = 1.0 if visible else (0.14 if mode == "faded" else 0.0)
            if alpha == 0.0:
                continue
            points = coordinates[list(bond)]
            axis.plot(
                points[:, 0],
                points[:, 1],
                color=TEAL if bond in ring_bonds else "#68777d",
                lw=2.3 if bond in ring_bonds else 1.25,
                alpha=alpha,
                solid_capstyle="round",
                zorder=1,
            )
        for index, atom in enumerate(source.atoms):
            visible = mode == "full" or index in ring_set
            alpha = 1.0 if visible else (0.16 if mode == "faded" else 0.0)
            if alpha == 0.0:
                continue
            symbol = atom.upper()
            axis.scatter(
                coordinates[index, 0],
                coordinates[index, 1],
                s=sizes.get(symbol, 30.0),
                color=colors.get(symbol, VIOLET),
                edgecolor="white",
                linewidth=0.55,
                alpha=alpha,
                zorder=3,
            )
        x_min, x_max = float(np.min(coordinates[:, 0])), float(np.max(coordinates[:, 0]))
        y_min, y_max = float(np.min(coordinates[:, 1])), float(np.max(coordinates[:, 1]))
        span = max(x_max - x_min, y_max - y_min)
        x_center, y_center = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        axis.set_xlim(x_center - 0.60 * span, x_center + 0.60 * span)
        # Reserve the lower part of each card for the stage label.  The
        # asymmetric limits move the molecular drawing upward so neither
        # substituents nor bonds are hidden by text.
        axis.set_ylim(y_center - 0.78 * span, y_center + 0.55 * span)
        axis.text(0.08, 0.88, number, transform=axis.transAxes, color=AMBER, fontweight="bold")
        axis.text(
            0.50,
            0.055,
            title,
            transform=axis.transAxes,
            ha="center",
            color=NAVY,
            fontsize=6.2,
            fontweight="bold",
            bbox={"facecolor": "#f5f9fa", "edgecolor": "none", "pad": 0.8},
        )

    summary = json.loads((base / "results" / "summary.json").read_text(encoding="utf-8"))
    record = next(item for item in summary["cases"] if item["case"] == case)
    validation.axis("off")
    seal = FancyBboxPatch(
        (0.04, 0.08),
        0.92,
        0.80,
        transform=validation.transAxes,
        boxstyle="round,pad=0.025,rounding_size=0.08",
        facecolor="#e9f6f3",
        edgecolor=TEAL,
        lw=1.2,
    )
    validation.add_patch(seal)
    validation.text(
        0.50,
        0.78,
        "5  FINAL CHECK",
        ha="center",
        color=NAVY,
        fontsize=6.8,
        fontweight="bold",
    )
    validation.text(0.50, 0.66, "ACCEPTED", ha="center", color=TEAL, fontweight="bold")
    validation.text(0.50, 0.50, "full graph  ✓", ha="center", color=NAVY, fontsize=6.5)
    validation.text(0.50, 0.40, "chirality  ✓", ha="center", color=NAVY, fontsize=6.5)
    validation.text(
        0.50,
        0.27,
        f"bond error\n{record['maximum_molecular_bond_error_angstrom']:.1e} Å",
        ha="center",
        color=GREY,
        fontsize=5.9,
    )
    for left_axis, right_axis in zip(molecule_axes[:-1], molecule_axes[1:], strict=True):
        figure.text(
            0.5 * (left_axis.get_position().x1 + right_axis.get_position().x0),
            0.50,
            "→",
            ha="center",
            va="center",
            color=AMBER,
            fontsize=13,
            fontweight="bold",
        )
    figure.suptitle(
        "Automatic ring reconstruction—without losing the molecule",
        color=NAVY,
        fontsize=10.3,
        fontweight="bold",
        y=0.98,
    )
    figure.text(
        0.50,
        0.015,
        "3S,5S-dichloro-1,2-dithiolane · published RRA target · proper local-frame transport",
        ha="center",
        color=GREY,
        fontsize=6.4,
    )
    _save(figure, "complete_molecule_ring_reconstruction")


def main() -> None:
    _style()
    build_toc_figure()
    build_flap_construction_figure()
    build_scaling_figure()
    build_topology_gallery()
    build_operational_figure()
    build_reconstruction_comparison_figure()
    build_complete_molecule_reconstruction_figure()
    print(f"Wrote publication figures to {OUTPUT}")


if __name__ == "__main__":
    main()
