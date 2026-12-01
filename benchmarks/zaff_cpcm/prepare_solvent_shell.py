#!/usr/bin/env python3
"""Prepare reproducible ellipsoidal shells from documented solvent lattices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (
    available_molecular_solvent_lattices,
    build_molecular_solvent_shell,
)


def _read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_count = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + atom_count]]
    if len(records) != atom_count or any(len(record) < 4 for record in records):
        raise ValueError(f"incomplete XYZ structure: {path}")
    return (
        tuple(record[0] for record in records),
        np.asarray([[float(value) for value in record[1:4]] for record in records]),
    )


def _write_xyz(
    path: Path,
    solute_elements: tuple[str, ...],
    solute_coordinates: np.ndarray,
    solvent_elements: tuple[str, ...],
    solvent_coordinates: np.ndarray,
    comment: str,
) -> None:
    atom_count = len(solute_elements) + len(solvent_coordinates) * len(solvent_elements)
    lines = [str(atom_count), comment]
    for element, coordinate in zip(solute_elements, solute_coordinates, strict=True):
        lines.append(
            f"{element:<2s} {coordinate[0]:16.9f} {coordinate[1]:16.9f} "
            f"{coordinate[2]:16.9f}"
        )
    for molecule in solvent_coordinates:
        for element, coordinate in zip(solvent_elements, molecule, strict=True):
            lines.append(
                f"{element:<2s} {coordinate[0]:16.9f} {coordinate[1]:16.9f} "
                f"{coordinate[2]:16.9f}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solute-xyz", type=Path)
    parser.add_argument("--solvent-xyz", type=Path)
    parser.add_argument("--template")
    parser.add_argument("--number-density", type=float)
    parser.add_argument("--padding", type=float, default=18.0)
    parser.add_argument("--density-tolerance", type=float, default=0.01)
    parser.add_argument("--density-compensation-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=61453)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--list-templates", action="store_true")
    args = parser.parse_args()
    templates = available_molecular_solvent_lattices()
    if args.list_templates:
        print(
            json.dumps(
                [
                    {
                        "name": item.name,
                        "solvent": item.solvent,
                        "lattice": item.lattice,
                        "orientation_policy": item.orientation_policy,
                        "provenance_doi": item.provenance_doi,
                    }
                    for item in templates
                ],
                indent=2,
            )
        )
        return
    required = (
        args.solute_xyz,
        args.solvent_xyz,
        args.template,
        args.number_density,
        args.output,
    )
    if any(value is None for value in required):
        parser.error(
            "--solute-xyz, --solvent-xyz, --template, --number-density and "
            "--output are required unless --list-templates is used"
        )
    solute_elements, solute_coordinates = _read_xyz(args.solute_xyz)
    solvent_elements, solvent_coordinates = _read_xyz(args.solvent_xyz)
    build = build_molecular_solvent_shell(
        solute_elements,
        solute_coordinates,
        solvent_elements,
        solvent_coordinates,
        template_name=args.template,
        number_density_angstrom3=args.number_density,
        padding_angstrom=args.padding,
        density_tolerance_fraction=args.density_tolerance,
        density_compensation_max_iterations=args.density_compensation_iterations,
        seed=args.seed,
    )
    _write_xyz(
        args.output,
        build.solute_elements,
        build.solute_coordinates_angstrom,
        build.solvent_elements,
        build.solvent_coordinates_angstrom,
        (
            f"ZAFF {build.template_name}; shape={build.shape}; "
            f"molecules={len(build.solvent_coordinates_angstrom)}; seed={build.seed}"
        ),
    )
    metadata_path = args.metadata or args.output.with_suffix(".json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "schema": build.schema,
                "template": build.template_name,
                "shape": build.shape,
                "semiaxes_angstrom": build.semiaxes_angstrom.tolist(),
                "solvent_molecule_count": len(build.solvent_coordinates_angstrom),
                "target_number_density_angstrom3": args.number_density,
                "nominal_number_density_angstrom3": (
                    build.nominal_number_density_angstrom3
                ),
                "parent_lattice_number_density_angstrom3": (
                    build.parent_lattice_number_density_angstrom3
                ),
                "ellipsoid_volume_angstrom3": build.ellipsoid_volume_angstrom3,
                "fill_volume_angstrom3": build.fill_volume_angstrom3,
                "density_volume_basis": build.density_volume_basis,
                "target_molecule_count": build.target_molecule_count,
                "density_relative_error": build.density_relative_error,
                "density_compensation_iterations": (
                    build.density_compensation_iterations
                ),
                "padding_angstrom": args.padding,
                "seed": build.seed,
                "canonical_rotation": build.canonical_rotation.tolist(),
                "canonical_origin_angstrom": build.canonical_origin_angstrom.tolist(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
