"""Add isotope-specific transverse harmonic ZPE to the curvilinear LOCK path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf import cartesian_path_transverse_modes
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_rovib import converge_curvilinear_tunneling_splitting, isotopic_masses_amu
from matrix_smith import (
    CurvilinearTunnelingPath,
    reconstruct_curvilinear_isotopologue,
    replace_curvilinear_path_energies,
)


CM_PER_HARTREE = 219474.6313705
ISOTOPOLOGUES = {
    "HCOOH-HCOOH": {},
    "DCOOH-HCOOH": {2: 2},
    "DCOOH-DCOOH": {2: 2, 7: 2},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--hessians", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--electronic-profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    parent = CurvilinearTunnelingPath.from_dict(payload["path"])
    if args.electronic_profile is not None:
        electronic = json.loads(args.electronic_profile.read_text(encoding="utf-8"))
        parent = replace_curvilinear_path_energies(
            parent,
            electronic["symmetrized_energies_hartree"],
            electronic_model=str(electronic["electronic_model"]),
            metadata={"electronic_profile": str(args.electronic_profile)},
        )
    reference = read_gaussian_fchk(args.reference)
    symbols = tuple(
        {1: "H", 6: "C", 8: "O"}[int(number)] for number in reference.atomic_numbers
    )
    archive = np.load(args.hessians)
    indices = np.asarray(archive["indices"], dtype=int)
    hessians = np.asarray(archive["hessians_hartree_per_bohr2"], dtype=float)
    expected = np.arange(parent.center_index, len(parent.coordinates))
    if not np.array_equal(indices, expected) or len(hessians) != len(indices):
        raise ValueError("Hessian archive does not cover the complete positive path branch")

    records: dict[str, object] = {}
    for label, substitutions in ISOTOPOLOGUES.items():
        masses = isotopic_masses_amu(symbols, substitutions)
        path = reconstruct_curvilinear_isotopologue(
            parent, masses, label=label, substitutions=substitutions
        )
        coordinates = np.asarray(path.coordinates, dtype=float)
        geometries = np.asarray(path.geometries_angstrom, dtype=float)
        tangent = np.gradient(geometries, coordinates, axis=0, edge_order=2)
        saddle_modes = cartesian_normal_modes_from_hessian(
            hessians[0], masses, geometries[path.center_index], source="path saddle"
        )
        unstable = np.flatnonzero(saddle_modes.frequencies_cm < 0.0)
        if len(unstable) != 1:
            raise RuntimeError(f"{label} saddle has {len(unstable)} unstable normal modes")
        tangent[path.center_index] = saddle_modes.cartesian_directions[unstable[0]]
        positive_zpe = []
        mode_records = []
        for archive_index, path_index in enumerate(indices):
            modes = cartesian_path_transverse_modes(
                hessians[archive_index],
                geometries[path_index],
                masses,
                tangent[path_index],
            )
            if modes.negative_mode_count:
                raise RuntimeError(
                    f"{label} image {path_index} has {modes.negative_mode_count} "
                    "unstable transverse modes"
                )
            positive_zpe.append(modes.zero_point_energy_cm)
            mode_records.append(
                {
                    "path_index": int(path_index),
                    "coordinate_sqrt_amu_angstrom": float(coordinates[path_index]),
                    "zpe_cm-1": modes.zero_point_energy_cm,
                    "minimum_frequency_cm-1": float(np.min(modes.frequencies_cm)),
                    "maximum_frequency_cm-1": float(np.max(modes.frequencies_cm)),
                    "mode_count": int(len(modes.frequencies_cm)),
                }
            )
        positive_zpe_array = np.asarray(positive_zpe, dtype=float)
        full_zpe = np.concatenate((positive_zpe_array[:0:-1], positive_zpe_array))
        if len(full_zpe) != len(coordinates):
            raise AssertionError("symmetric transverse ZPE reconstruction has invalid length")
        correction = full_zpe / CM_PER_HARTREE
        electronic = converge_curvilinear_tunneling_splitting(
            path,
            grid_sizes=(321, 481, 641, 801, 1001, 1201),
            tolerance_MHz=0.01,
            maximum_boundary_probability=1.0e-8,
            outer_wall_hartree=0.012,
        )
        adiabatic = converge_curvilinear_tunneling_splitting(
            path,
            grid_sizes=(641, 801, 1001, 1201, 1601, 2001, 2401),
            tolerance_MHz=0.01,
            maximum_boundary_probability=1.0e-8,
            outer_wall_hartree=0.012,
            adiabatic_correction_hartree=correction,
        )
        records[label] = {
            "substitutions_one_based": substitutions,
            "electronic_splitting_MHz": electronic.splitting_MHz,
            "adiabatic_splitting_MHz": adiabatic.splitting_MHz,
            "adiabatic_grid_sizes": list(adiabatic.grid_sizes),
            "adiabatic_splittings_MHz": list(adiabatic.splittings_MHz),
            "adiabatic_grid_size": adiabatic.grid_sizes[-1],
            "adiabatic_converged": adiabatic.converged,
            "adiabatic_boundary_probability": adiabatic.boundary_probabilities[-1],
            "zpe_saddle_minus_electronic_minimum_cm-1": float(
                positive_zpe_array[0]
                - positive_zpe_array[
                    int(np.argmin(np.asarray(path.energies_hartree)[path.center_index :]))
                ]
            ),
            "transverse_modes": mode_records,
        }
    result = {
        "schema": "matrix.lock.formic_acid_dimer_adiabatic_isotopologues.v1",
        "model": "isotope-specific path-transverse Cartesian harmonic ZPE",
        "electronic_model": dict(parent.metadata or {}).get("electronic_model", "path default"),
        "isotopologues": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
