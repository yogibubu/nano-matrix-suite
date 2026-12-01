"""Plot gas-cluster and CPCM first-shell 2-thiouracil composition scans."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import isotropic_cartesian_limits, read_xyz_atoms_coords  # noqa: E402
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402


HERE = Path(__file__).resolve().parent
GAS_RESULTS = Path(
    os.environ.get(
        "SERAPH_THIOURACIL_GAS_RESULTS",
        HERE / "thiouracil_gas_phase" / "sentinel_ga_results_gas_phase.json",
    )
).expanduser().resolve()
SOLUTION_RESULTS = Path(
    os.environ.get(
        "SERAPH_THIOURACIL_SOLUTION_RESULTS",
        HERE
        / "thiouracil_solution_cpcm"
        / "sentinel_ga_results_cpcm_shell.json",
    )
).expanduser().resolve()
OUTPUT = Path(
    os.environ.get(
        "SERAPH_THIOURACIL_PROFILE_PLOT",
        HERE / "thiouracil_gas_solution_profiles.png",
    )
).expanduser().resolve()


def _records(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["cases"][0]["composition_scan"])


def _bonds(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    *,
    solute_atoms: int = 12,
):
    """Return solute covalent bonds and explicit intramolecular water bonds."""
    for left in range(solute_atoms):
        left_radius = covalent_radius(atomic_number(elements[left]) or 0) or 0.75
        for right in range(left):
            right_radius = (
                covalent_radius(atomic_number(elements[right]) or 0) or 0.75
            )
            if np.linalg.norm(coordinates[left] - coordinates[right]) <= 1.22 * (
                left_radius + right_radius
            ):
                yield left, right
    solvent_elements = elements[solute_atoms:]
    if len(solvent_elements) % 3 or any(
        solvent_elements[offset : offset + 3] != ("O", "H", "H")
        for offset in range(0, len(solvent_elements), 3)
    ):
        raise ValueError("expected contiguous O-H-H water blocks after 2-thiouracil")
    for offset in range(solute_atoms, len(elements), 3):
        for hydrogen in (offset + 1, offset + 2):
            distance = float(np.linalg.norm(coordinates[offset] - coordinates[hydrogen]))
            if not 0.85 <= distance <= 1.15:
                raise ValueError(
                    f"distorted water O-H distance {distance:.6f} angstrom "
                    f"at atoms {offset + 1}/{hydrogen + 1}"
                )
            yield offset, hydrogen


def _set_equal_axes(axis, coordinates: np.ndarray) -> None:
    """Preserve Cartesian lengths in a Matplotlib 3-D projection."""
    x_limits, y_limits, z_limits = isotropic_cartesian_limits(coordinates)
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_zlim(*z_limits)
    axis.set_box_aspect((1.0, 1.0, 1.0))


def _resolved_xyz(record: dict[str, object], results_path: Path) -> Path:
    path = Path(str(record["xyz"]))
    if path.is_absolute():
        return path
    root_path = ROOT / path
    return root_path if root_path.is_file() else results_path.parent / path.name


def main() -> None:
    scans = (
        ("gas cluster", GAS_RESULTS, _records(GAS_RESULTS)),
        ("solution first shell", SOLUTION_RESULTS, _records(SOLUTION_RESULTS)),
    )
    figure = plt.figure(figsize=(18.0, 7.2))
    colors = {
        "C": "#4a4a4a",
        "N": "#3156a4",
        "O": "#c9362b",
        "S": "#d39b24",
        "H": "#dddddd",
    }
    sizes = {"C": 42, "N": 52, "O": 58, "S": 72, "H": 17}
    summary = []
    for row, (label, results_path, records) in enumerate(scans):
        for column, record in enumerate(records):
            axis = figure.add_subplot(2, 5, row * 5 + column + 1, projection="3d")
            elements_raw, coordinates, _comment = read_xyz_atoms_coords(
                _resolved_xyz(record, results_path)
            )
            elements = tuple(elements_raw)
            coordinates = np.asarray(coordinates, dtype=float)
            for left, right in _bonds(elements, coordinates):
                segment = coordinates[[left, right]]
                axis.plot(
                    segment[:, 0],
                    segment[:, 1],
                    segment[:, 2],
                    color="#777777",
                    linewidth=1.0,
                    zorder=1,
                )
            for symbol in ("C", "N", "O", "S", "H"):
                indices = [
                    index for index, value in enumerate(elements) if value == symbol
                ]
                if indices:
                    axis.scatter(
                        coordinates[indices, 0],
                        coordinates[indices, 1],
                        coordinates[indices, 2],
                        s=sizes[symbol],
                        c=colors[symbol],
                        edgecolors="#222222",
                        linewidths=0.2,
                        depthshade=True,
                        zorder=2,
                    )
            count = int(record["water_count"])
            cpcm = float(record["cpcm_reaction_energy_hartree"])
            coverage = float(record["direct_shell_coverage"])
            elapsed = float(record["wall_seconds"])
            axis.set_title(
                f"{label}: {count} H$_2$O\n"
                f"$C_{{net}}$={coverage:.3f}; "
                f"$E_{{CPCM}}$={cpcm:+.4f} Eh; {elapsed:.1f} s",
                fontsize=9,
            )
            axis.view_init(elev=24, azim=-58)
            _set_equal_axes(axis, coordinates)
            axis.set_axis_off()
            summary.append(
                {
                    "profile": label,
                    **record,
                }
            )
    figure.suptitle(
        "2-thiouracil composition scan: gas clusters versus CPCM first shells",
        fontsize=14,
    )
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(figure)
    summary_path = OUTPUT.with_suffix(".json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT)
    print(summary_path)


if __name__ == "__main__":
    main()
