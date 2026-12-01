"""Build reusable large solvent-bath snapshots for SERAPH embedding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from matrix_architect import build_molecular_solvent_shell
from matrix_chem.geometry_io import read_xyz_atoms_coords
from matrix_zaff import glob_solvent_model


DEFAULTS = {
    "water": ("water-fcc-reference", 0.0334),
    "ammonia": ("ammonia-fcc-reference", 0.0400),
    "acetonitrile": ("generic-fcc-reference", 0.0115),
    "carbon-tetrachloride": ("generic-fcc-reference", 0.0062),
    "chloroform": ("generic-fcc-reference", 0.0075),
    "methanol": ("generic-fcc-reference", 0.0149),
}

_ELEMENTS = {
    1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 17: "Cl", 35: "Br", 53: "I"
}


def _write_xyz(path: Path, elements: tuple[str, ...], coordinates: np.ndarray, comment: str) -> None:
    lines = [str(len(elements)), comment]
    lines.extend(f"{e:2s} {x: .10f} {y: .10f} {z: .10f}" for e, (x, y, z) in zip(elements, coordinates, strict=True))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solvent", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--template-xyz", type=Path, default=None,
                    help="rigid XYZ template; optional for GLOB solvents")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--radius", type=float, default=30.0, help="reference-bath semiaxis padding in Å")
    ap.add_argument("--density", type=float, default=None)
    ap.add_argument("--seed", type=int, default=61453)
    args = ap.parse_args()
    lattice, default_density = DEFAULTS[args.solvent]
    density = float(args.density if args.density is not None else default_density)
    if args.template_xyz is None:
        model = glob_solvent_model(args.solvent.replace("-", "_"))
        template_elements = tuple(_ELEMENTS[int(z)] for z in model.record["atomic_numbers"])
        template_coords = model.reference_coordinates_angstrom
    else:
        template_elements, template_coords, _ = read_xyz_atoms_coords(args.template_xyz)
    # A dummy helium marks the hole that will later receive a composite.
    build = build_molecular_solvent_shell(
        ("He",), np.zeros((1, 3)), template_elements, template_coords,
        template_name=lattice, number_density_angstrom3=density,
        padding_angstrom=float(args.radius), seed=args.seed,
        density_tolerance_fraction=0.10,
    )
    coordinates = build.solvent_coordinates_angstrom.reshape(-1, 3)
    elements = tuple(build.solvent_elements) * len(build.solvent_coordinates_angstrom)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_xyz(args.output, elements, coordinates, f"SERAPH reference solvent bath: {args.solvent}")
    manifest = args.output.with_suffix(".json")
    manifest.write_text(json.dumps({
        "schema": "seraph.reference-solvent-bath.v1",
        "solvent": args.solvent,
        "template": (str(args.template_xyz.resolve()) if args.template_xyz is not None
                      else f"matrix_zaff:{args.solvent}:reference_coordinates_angstrom"),
        "lattice": lattice,
        "density_angstrom3": density,
        "seed": args.seed,
        "semiaxes_angstrom": build.semiaxes_angstrom.tolist(),
        "molecule_count": len(build.solvent_coordinates_angstrom),
        "hole_definition": "whole-molecule exclusion around the dummy solute",
    }, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
