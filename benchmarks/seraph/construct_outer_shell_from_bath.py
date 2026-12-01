"""Insert a first-shell composite into a common solvent bath and crop it.

The operation is molecule-preserving: clashing water molecules are removed as
whole rigid fragments and the final crop is an ellipsoid defined by the
principal-axis extents of the inserted composite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem.geometry_io import read_xyz_atoms_coords


VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
       "Cl": 1.75, "Br": 1.85, "I": 1.98}


def _write_xyz(path: Path, elements: list[str], coords: np.ndarray, comment: str) -> None:
    lines = [str(len(elements)), comment]
    lines.extend(f"{e:2s} {x: .10f} {y: .10f} {z: .10f}"
                 for e, (x, y, z) in zip(elements, coords, strict=True))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--composite-xyz", type=Path, required=True)
    ap.add_argument("--bath-xyz", type=Path, required=True)
    ap.add_argument("--water-template-xyz", type=Path, required=True)
    ap.add_argument("--output-prefix", type=Path, required=True)
    ap.add_argument("--shell-count", type=int, default=3)
    ap.add_argument("--delta-vdw-factor", type=float, default=1.0)
    ap.add_argument("--solute-atom-count", type=int, required=True)
    args = ap.parse_args()
    if args.shell_count < 1 or args.solute_atom_count < 1:
        raise SystemExit("shell-count and solute-atom-count must be positive")

    comp_e, comp_xyz, _ = read_xyz_atoms_coords(args.composite_xyz)
    bath_e, bath_xyz, _ = read_xyz_atoms_coords(args.bath_xyz)
    water_e, water_xyz, _ = read_xyz_atoms_coords(args.water_template_xyz)
    if len(bath_e) % len(water_e):
        raise SystemExit("reference bath is not an integer number of solvent molecules")
    if len(comp_e) < args.solute_atom_count:
        raise SystemExit("composite is shorter than solute-atom-count")

    center = np.mean(comp_xyz, axis=0)
    centered = comp_xyz - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axes_matrix = vt.T
    comp_local = centered @ axes_matrix
    spans = np.ptp(comp_local, axis=0)
    solvent_radius = max(VDW.get(str(e), 1.7) for e in water_e)
    solvent_diameter = 2.0 * solvent_radius
    semiaxes = 0.5 * spans + args.shell_count * solvent_diameter + args.delta_vdw_factor * solvent_radius

    water_count = len(water_e)
    bath_molecules = bath_xyz.reshape(-1, water_count, 3)
    bath_local = (bath_molecules - center) @ axes_matrix
    comp_radii = np.asarray([VDW.get(str(e), 1.7) for e in comp_e])
    water_radii = np.asarray([VDW.get(str(e), 1.7) for e in water_e])

    kept_hole = []
    kept_crop = []
    for idx, molecule in enumerate(bath_local):
        # A whole molecule is excluded if any atom overlaps the composite.
        distances = np.linalg.norm(molecule[:, None, :] - comp_local[None, :, :], axis=2)
        clash = np.any(distances < 0.92 * (water_radii[:, None] + comp_radii[None, :]))
        if clash:
            continue
        kept_hole.append(idx)
        if np.all(np.sum((molecule / semiaxes) ** 2, axis=1) < 0.999 ** 2):
            kept_crop.append(idx)

    hole_xyz = bath_molecules[kept_hole].reshape(-1, 3)
    crop_xyz = bath_molecules[kept_crop].reshape(-1, 3)
    comp_out = comp_xyz.copy()
    hole_elements = list(comp_e) + list(np.tile(water_e, len(kept_hole)))
    crop_elements = list(comp_e) + list(np.tile(water_e, len(kept_crop)))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    hole_path = args.output_prefix.with_name(args.output_prefix.name + "_large_hole.xyz")
    crop_path = args.output_prefix.with_name(
        args.output_prefix.name + f"_{args.shell_count}shell.xyz"
    )
    _write_xyz(hole_path, hole_elements, np.vstack((comp_out, hole_xyz)),
               "uracil + 4 H2O inserted in common reference-water bath; whole-water hole")
    _write_xyz(crop_path, crop_elements, np.vstack((comp_out, crop_xyz)),
               f"composite plus cropped outer water cluster; principal-axis {args.shell_count}-shell ellipsoid")

    volume = 4.0 * np.pi * float(np.prod(semiaxes)) / 3.0
    manifest = {
        "schema": "seraph.outer-shell-insertion.v1",
        "composite": str(args.composite_xyz.resolve()),
        "reference_bath": str(args.bath_xyz.resolve()),
        "solute_atom_count": args.solute_atom_count,
        "first_shell_water_count": (len(comp_e) - args.solute_atom_count) // len(water_e),
        "shell_count": args.shell_count,
        "delta_vdw_factor": args.delta_vdw_factor,
        "semiaxes_angstrom": semiaxes.tolist(),
        "water_vdw_radius_angstrom": solvent_radius,
        "large_bath_molecule_count": len(bath_molecules),
        "hole_molecule_count": len(kept_hole),
        "cropped_molecule_count": len(kept_crop),
        "cropped_density_angstrom3": len(kept_crop) / volume,
        "target_reference_density_angstrom3": 0.0334,
        "crop_volume_angstrom3": volume,
        "hole_file": str(hole_path),
        "cropped_file": str(crop_path),
    }
    args.output_prefix.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
