#!/usr/bin/env python3
"""Build deterministic uracil microsolvation starting structures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import tip3p_fb_parameters


URACIL = (
    ("N", (0.034509, -0.948516, 0.0)),
    ("C", (-1.213029, -0.367386, 0.0)),
    ("N", (-1.172370, 1.013725, 0.0)),
    ("C", (-0.006833, 1.735987, 0.0)),
    ("C", (1.198045, 1.140548, 0.0)),
    ("C", (1.280510, -0.312591, 0.0)),
    ("H", (0.045176, -1.957460, 0.0)),
    ("O", (-2.248106, -0.993386, 0.0)),
    ("H", (-2.068585, 1.467619, 0.0)),
    ("H", (-0.128111, 2.808452, 0.0)),
    ("H", (2.114798, 1.705023, 0.0)),
    ("O", (2.302264, -0.965169, 0.0)),
)


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _acceptor_water(
    acceptor: np.ndarray, bonded_atom: np.ndarray, sign: float
) -> tuple[tuple[str, np.ndarray], ...]:
    water = tip3p_fb_parameters()
    outward = _unit(acceptor - bonded_atom)
    oxygen = acceptor + 2.80 * outward
    toward_acceptor = -outward
    perpendicular = np.array([0.0, 0.0, sign])
    theta = np.radians(water.hoh_angle_degree)
    first = oxygen + water.oh_distance_angstrom * toward_acceptor
    second_direction = (
        np.cos(theta) * toward_acceptor + np.sin(theta) * perpendicular
    )
    second = oxygen + water.oh_distance_angstrom * second_direction
    return (("O", oxygen), ("H", first), ("H", second))


def _donor_water(
    nitrogen: np.ndarray, hydrogen: np.ndarray, sign: float
) -> tuple[tuple[str, np.ndarray], ...]:
    water = tip3p_fb_parameters()
    outward = _unit(hydrogen - nitrogen)
    oxygen = hydrogen + 1.80 * outward
    half = np.radians(water.hoh_angle_degree) / 2.0
    perpendicular = np.array([0.0, 0.0, sign])
    first_direction = np.cos(half) * outward + np.sin(half) * perpendicular
    second_direction = np.cos(half) * outward - np.sin(half) * perpendicular
    return (
        ("O", oxygen),
        ("H", oxygen + water.oh_distance_angstrom * first_direction),
        ("H", oxygen + water.oh_distance_angstrom * second_direction),
    )


def _cap_water(
    oxygen_position: tuple[float, float, float],
) -> tuple[tuple[str, np.ndarray], ...]:
    water = tip3p_fb_parameters()
    oxygen = np.asarray(oxygen_position, dtype=float)
    inward = _unit(np.array([0.0, 0.25, 0.0]) - oxygen)
    trial = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(inward, trial))) > 0.9:
        trial = np.array([1.0, 0.0, 0.0])
    perpendicular = _unit(np.cross(inward, trial))
    theta = np.radians(water.hoh_angle_degree)
    second_direction = (
        np.cos(theta) * inward + np.sin(theta) * perpendicular
    )
    return (
        ("O", oxygen),
        ("H", oxygen + water.oh_distance_angstrom * inward),
        ("H", oxygen + water.oh_distance_angstrom * second_direction),
    )


def cluster(water_count: int) -> tuple[tuple[str, np.ndarray], ...]:
    if water_count not in {4, 5, 6, 8, 10, 12, 14}:
        raise ValueError(
            "the uracil benchmark supports 4, 5, 6, 8, 10, 12 or 14 waters"
        )
    xyz = np.asarray([position for _element, position in URACIL], dtype=float)
    waters = (
        _acceptor_water(xyz[7], xyz[1], 1.0),
        _acceptor_water(xyz[11], xyz[5], -1.0),
        _donor_water(xyz[0], xyz[6], 1.0),
        _donor_water(xyz[2], xyz[8], -1.0),
    )
    sites = tuple((element, np.asarray(position)) for element, position in URACIL)
    for molecule in waters:
        sites += molecule
    cap_positions = (
        (0.0, 0.25, 3.0),
        (0.0, 0.25, -3.0),
        (2.8, 2.5, 1.8),
        (-2.8, 2.5, -1.8),
        (2.8, -2.5, -1.8),
        (-2.8, -2.5, 1.8),
        (-3.3, 0.2, 2.2),
        (3.3, 0.2, -2.2),
        (0.0, 3.4, -2.4),
        (0.0, -3.4, 2.4),
    )
    for oxygen_position in cap_positions[: water_count - 4]:
        sites += _cap_water(oxygen_position)
    return sites


def _write_xyz(path: Path, sites: tuple[tuple[str, np.ndarray], ...]) -> None:
    lines = [str(len(sites)), f"uracil + {int((len(sites) - 12) / 3)} TIP3P-FB waters"]
    lines.extend(
        f"{element:2s} {position[0]: .10f} {position[1]: .10f} {position[2]: .10f}"
        for element, position in sites
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for count in (4, 5, 6, 8, 10, 12, 14):
        _write_xyz(
            args.output_directory / f"uracil_{count}w_initial.xyz",
            cluster(count),
        )


if __name__ == "__main__":
    main()
