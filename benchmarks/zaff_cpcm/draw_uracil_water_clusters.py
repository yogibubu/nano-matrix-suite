#!/usr/bin/env python3
"""Draw optimized uracil microsolvates with hydrogen bonds and PCA axes."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"C": "#42464d", "H": "#e9edf2", "N": "#356bd6", "O": "#d94b55"}
RADII = {"C": 62.0, "H": 22.0, "N": 68.0, "O": 72.0}
COVALENT = {"C": 0.76, "H": 0.31, "N": 0.71, "O": 0.66}
LOWEST_FREQUENCY = {
    4: 24.72,
    5: 21.06,
    6: 20.89,
    8: 15.48,
    10: 17.62,
    12: 20.81,
    14: 11.01,
}
ENERGY = {
    4: -3.866719108139,
    5: -4.206917220850,
    6: -4.546840870106,
    8: -5.318638289953,
    10: -6.002271837693,
    12: -6.694587542006,
    14: -7.377915405136,
}
ITERATIONS = {4: 100, 5: 122, 6: 188, 8: 185, 10: 220, 12: 839, 14: 270}


def ellipsoid_surface(
    center: np.ndarray,
    axes: np.ndarray,
    semiaxes: np.ndarray,
    latitude_count: int = 13,
    longitude_count: int = 25,
) -> np.ndarray:
    latitude = np.linspace(0.0, np.pi, latitude_count)
    longitude = np.linspace(0.0, 2.0 * np.pi, longitude_count)
    u, v = np.meshgrid(longitude, latitude)
    unit = np.stack(
        (
            np.sin(v) * np.cos(u),
            np.sin(v) * np.sin(u),
            np.cos(v),
        ),
        axis=-1,
    )
    return center + (unit * semiaxes) @ axes.T


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    atoms = [line.split()[0] for line in lines[2 : 2 + count]]
    xyz = np.asarray(
        [[float(value) for value in line.split()[1:4]] for line in lines[2 : 2 + count]]
    )
    return atoms, xyz


def molecule(index: int) -> int:
    return 0 if index < 12 else 1 + (index - 12) // 3


def covalent_bonds(atoms: list[str], xyz: np.ndarray) -> list[tuple[int, int]]:
    bonds = []
    for left in range(len(atoms)):
        for right in range(left + 1, len(atoms)):
            cutoff = 1.22 * (COVALENT[atoms[left]] + COVALENT[atoms[right]])
            distance = float(np.linalg.norm(xyz[left] - xyz[right]))
            if 0.35 < distance <= cutoff:
                bonds.append((left, right))
    return bonds


def hydrogen_bonds(
    atoms: list[str], xyz: np.ndarray, bonds: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    attached = {}
    for left, right in bonds:
        if atoms[left] == "H" and atoms[right] in {"N", "O"}:
            attached[left] = right
        elif atoms[right] == "H" and atoms[left] in {"N", "O"}:
            attached[right] = left
    contacts = []
    for hydrogen, donor in attached.items():
        donor_vector = xyz[donor] - xyz[hydrogen]
        for acceptor, element in enumerate(atoms):
            if element != "O" or acceptor == donor:
                continue
            if molecule(acceptor) == molecule(hydrogen):
                continue
            ha = xyz[acceptor] - xyz[hydrogen]
            distance = float(np.linalg.norm(ha))
            if distance > 2.50:
                continue
            angle = np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(donor_vector, ha)
                        / (np.linalg.norm(donor_vector) * distance),
                        -1.0,
                        1.0,
                    )
                )
            )
            if angle >= 135.0:
                contacts.append((hydrogen, acceptor))
    return contacts


def principal_axes(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.mean(xyz, axis=0)
    _values, vectors = np.linalg.eigh(np.cov((xyz - center).T))
    local = (xyz - center) @ vectors
    semiaxes = np.max(np.abs(local), axis=0) + 1.4
    order = np.argsort(semiaxes)[::-1]
    return center, vectors[:, order], semiaxes[order]


def _project(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    azimuth = np.radians(-58.0)
    elevation = np.radians(22.0)
    rotation_z = np.asarray(
        [
            [np.cos(azimuth), -np.sin(azimuth), 0.0],
            [np.sin(azimuth), np.cos(azimuth), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(elevation), -np.sin(elevation)],
            [0.0, np.sin(elevation), np.cos(elevation)],
        ]
    )
    rotated = (xyz - np.mean(xyz, axis=0)) @ rotation_z.T @ rotation_x.T
    return rotated[:, :2], rotated[:, 2]


def _svg_line(
    points: np.ndarray,
    left: int,
    right: int,
    css_class: str,
) -> str:
    return (
        f'<line class="{css_class}" x1="{points[left, 0]:.2f}" '
        f'y1="{points[left, 1]:.2f}" x2="{points[right, 0]:.2f}" '
        f'y2="{points[right, 1]:.2f}"/>'
    )


def write_html_visual(root: Path, output: Path, counts: tuple[int, ...]) -> None:
    """Write a theme-aware inline SVG emphasizing the hydrogen-bond network."""
    width = 1200.0
    panel_width = width / len(counts)
    fragments = [
        '<div id="uracil-water-shells" style="width:100%;color:var(--foreground);">',
        '<svg viewBox="0 0 1200 330" width="100%" role="img" '
        'aria-labelledby="uw-title uw-desc" style="display:block;overflow:visible">',
        "<title id=\"uw-title\">Uracil-water microsolvation shells</title>",
        "<desc id=\"uw-desc\">Five optimized uracil-water clusters. Thick dashed "
        "gold lines highlight hydrogen bonds; thin violet lines show principal "
        "ellipsoidal extents.</desc>",
        "<style>",
        ".uw-label{fill:var(--foreground);font:600 15px ui-sans-serif,system-ui,sans-serif}",
        ".uw-meta{fill:var(--muted-foreground);font:12px ui-sans-serif,system-ui,sans-serif}",
        ".uw-covalent{stroke:var(--muted-foreground);stroke-width:2;opacity:.72}",
        ".uw-hbond{stroke:var(--viz-series-4);stroke-width:4;stroke-dasharray:8 5;opacity:.98}",
        ".uw-axis{stroke:var(--viz-series-5);stroke-width:1.5;opacity:.42}",
        ".uw-shell{fill:var(--viz-series-5);fill-opacity:.075;stroke:var(--viz-series-5);stroke-width:2;stroke-opacity:.72}",
        ".uw-atom{stroke:var(--foreground);stroke-width:.8}",
        ".uw-c{fill:var(--muted-foreground)}.uw-h{fill:var(--background)}",
        ".uw-n{fill:var(--viz-series-1)}.uw-o{fill:var(--viz-series-2)}",
        "</style>",
    ]
    radii = {"C": 5.3, "H": 3.1, "N": 5.8, "O": 6.1}
    for panel, count in enumerate(counts):
        atoms, xyz = read_xyz(root / f"uracil_{count}w_gfnff_optimized.xyz")
        bonds = covalent_bonds(atoms, xyz)
        contacts = hydrogen_bonds(atoms, xyz, bonds)
        center, axes, semiaxes = principal_axes(xyz)
        projected, depth = _project(xyz)
        span = max(float(np.ptp(projected[:, 0])), float(np.ptp(projected[:, 1])), 1.0)
        scale = 176.0 / span
        projected = projected * scale
        projected[:, 0] += panel * panel_width + panel_width / 2.0
        projected[:, 1] = 166.0 - projected[:, 1]
        fragments.append(f'<g aria-label="uracil with {count} waters">')
        surface = ellipsoid_surface(center, axes, semiaxes).reshape(-1, 3)
        combined_projection, _ = _project(np.vstack((xyz, surface)))
        shell_points = combined_projection[len(xyz) :] * scale
        shell_points[:, 0] += panel * panel_width + panel_width / 2.0
        shell_points[:, 1] = 166.0 - shell_points[:, 1]
        from scipy.spatial import ConvexHull

        hull = ConvexHull(shell_points)
        shell_path = " ".join(
            f"{shell_points[index, 0]:.2f},{shell_points[index, 1]:.2f}"
            for index in hull.vertices
        )
        fragments.append(f'<polygon class="uw-shell" points="{shell_path}"/>')
        for axis_index in range(3):
            endpoints = np.stack(
                (
                    center - axes[:, axis_index] * semiaxes[axis_index],
                    center + axes[:, axis_index] * semiaxes[axis_index],
                )
            )
            axis_points, _ = _project(np.vstack((xyz, endpoints)))
            axis_points = axis_points[-2:] * scale
            axis_points[:, 0] += panel * panel_width + panel_width / 2.0
            axis_points[:, 1] = 166.0 - axis_points[:, 1]
            fragments.append(
                f'<line class="uw-axis" x1="{axis_points[0, 0]:.2f}" '
                f'y1="{axis_points[0, 1]:.2f}" x2="{axis_points[1, 0]:.2f}" '
                f'y2="{axis_points[1, 1]:.2f}"/>'
            )
        fragments.extend(_svg_line(projected, left, right, "uw-covalent") for left, right in bonds)
        fragments.extend(_svg_line(projected, hydrogen, acceptor, "uw-hbond") for hydrogen, acceptor in contacts)
        for atom_index in np.argsort(depth):
            element = atoms[atom_index]
            fragments.append(
                f'<circle class="uw-atom uw-{element.lower()}" '
                f'cx="{projected[atom_index, 0]:.2f}" cy="{projected[atom_index, 1]:.2f}" '
                f'r="{radii[element]:.1f}"/>'
            )
        x_center = panel * panel_width + panel_width / 2.0
        label = html.escape(f"uracil·(H₂O){count}")
        fragments.append(
            f'<text class="uw-label" x="{x_center:.1f}" y="272" '
            f'text-anchor="middle">{label}</text>'
        )
        fragments.append(
            f'<text class="uw-meta" x="{x_center:.1f}" y="291" text-anchor="middle">'
            f'{len(contacts)} H-bonds · Hessian minimum</text>'
        )
        fragments.append(
            f'<text class="uw-meta" x="{x_center:.1f}" y="307" text-anchor="middle">'
            f'νmin {LOWEST_FREQUENCY[count]:.2f} cm⁻¹ · '
            f'axis ratio {semiaxes[0] / semiaxes[-1]:.2f}</text></g>'
        )
    fragments.extend(
        [
            '<g transform="translate(397,323)">',
            '<line class="uw-hbond" x1="0" y1="0" x2="34" y2="0"/>',
            '<text class="uw-meta" x="42" y="4">hydrogen bond</text>',
            '<line class="uw-axis" x1="190" y1="0" x2="224" y2="0"/>',
            '<text class="uw-meta" x="232" y="4">fitted ellipsoid and axes</text>',
            "</g></svg></div>",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(fragments) + "\n", encoding="utf-8")


def draw(
    root: Path,
    output: Path,
    summary_path: Path,
    html_output: Path | None = None,
    counts: tuple[int, ...] = (4, 5, 6, 8, 10),
) -> None:
    figure = plt.figure(figsize=(3.2 * len(counts), 4.6), constrained_layout=True)
    summary = {}
    for panel, count in enumerate(counts, start=1):
        atoms, xyz = read_xyz(root / f"uracil_{count}w_gfnff_optimized.xyz")
        bonds = covalent_bonds(atoms, xyz)
        contacts = hydrogen_bonds(atoms, xyz, bonds)
        center, axes, semiaxes = principal_axes(xyz)
        axis = figure.add_subplot(1, len(counts), panel, projection="3d")
        shell = ellipsoid_surface(center, axes, semiaxes)
        axis.plot_surface(
            shell[:, :, 0],
            shell[:, :, 1],
            shell[:, :, 2],
            color="#8c62c8",
            alpha=0.055,
            linewidth=0.0,
            shade=False,
        )
        axis.plot_wireframe(
            shell[:, :, 0],
            shell[:, :, 1],
            shell[:, :, 2],
            rstride=3,
            cstride=4,
            color="#8c62c8",
            alpha=0.23,
            linewidth=0.45,
        )
        for left, right in bonds:
            segment = xyz[[left, right]]
            axis.plot(*segment.T, color="#7d838c", lw=1.1, alpha=0.8)
        for hydrogen, acceptor in contacts:
            segment = xyz[[hydrogen, acceptor]]
            axis.plot(
                *segment.T,
                color="#e0a11b",
                lw=2.2,
                ls=(0, (2.0, 1.4)),
                alpha=0.95,
            )
        for element in ("C", "N", "O", "H"):
            selected = np.asarray([value == element for value in atoms])
            axis.scatter(
                *xyz[selected].T,
                s=RADII[element],
                c=COLORS[element],
                edgecolors="#20242a",
                linewidths=0.35,
                depthshade=True,
            )
        for index in range(3):
            vector = axes[:, index] * semiaxes[index]
            segment = np.stack((center - vector, center + vector))
            axis.plot(*segment.T, color="#8c62c8", lw=0.8, alpha=0.45)
        span = float(np.max(np.ptp(xyz, axis=0))) + 1.0
        axis.set_xlim(center[0] - span / 2.0, center[0] + span / 2.0)
        axis.set_ylim(center[1] - span / 2.0, center[1] + span / 2.0)
        axis.set_zlim(center[2] - span / 2.0, center[2] + span / 2.0)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.view_init(elev=22.0, azim=-58.0)
        axis.set_axis_off()
        axis.set_title(
            f"uracil·(H₂O)$_{{{count}}}$\n"
            f"{len(contacts)} H-bonds · Hessian minimum\n"
            f"νmin {LOWEST_FREQUENCY[count]:.2f} cm⁻¹",
            fontsize=10,
            pad=2,
        )
        summary[str(count)] = {
            "gfnff_energy_hartree": ENERGY[count],
            "optimization_iterations": ITERATIONS[count],
            "hydrogen_bond_count": len(contacts),
            "lowest_frequency_cm-1": LOWEST_FREQUENCY[count],
            "principal_semiaxes_angstrom": semiaxes.tolist(),
            "axis_ratio": float(semiaxes[0] / semiaxes[-1]),
            "imaginary_frequencies": 0,
        }
    figure.text(
        0.5,
        0.01,
        "covalent bonds: gray  ·  hydrogen bonds: gold dashed  ·  fitted ellipsoid and principal axes: violet",
        ha="center",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, transparent=False)
    plt.close(figure)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if html_output is not None:
        write_html_visual(root, html_output, counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--html", type=Path)
    parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=[4, 5, 6, 8, 10],
    )
    args = parser.parse_args()
    draw(
        args.structures,
        args.output,
        args.summary,
        args.html,
        tuple(args.counts),
    )


if __name__ == "__main__":
    main()
