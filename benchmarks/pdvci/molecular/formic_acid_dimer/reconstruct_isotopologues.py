"""Reconstruct mass-specific SMITH paths and converge their LOCK splittings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib import converge_curvilinear_tunneling_splitting, isotopic_masses_amu
from matrix_smith import CurvilinearTunnelingPath, reconstruct_curvilinear_isotopologue


ISOTOPOLOGUES = {
    "HCOOH-HCOOH": {},
    # Atom 2 is the formyl hydrogen of the positive-x monomer.  C2x, the
    # well-exchange operation, leaves it fixed and therefore remains a valid
    # isotopologue symmetry operation.
    "DCOOH-HCOOH": {2: 2},
    "DCOOH-DCOOH": {2: 2, 7: 2},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    parent = CurvilinearTunnelingPath.from_dict(payload["path"])
    fchk = read_gaussian_fchk(args.reference)
    symbols = tuple(
        {1: "H", 6: "C", 8: "O"}[int(atomic_number)]
        for atomic_number in fchk.atomic_numbers
    )
    results: dict[str, object] = {}
    for label, substitutions in ISOTOPOLOGUES.items():
        masses = isotopic_masses_amu(symbols, substitutions)
        path = reconstruct_curvilinear_isotopologue(
            parent,
            masses,
            label=label,
            substitutions=substitutions,
        )
        convergence = converge_curvilinear_tunneling_splitting(
            path,
            grid_sizes=(321, 481, 641, 801, 1001, 1201),
            tolerance_MHz=0.01,
            outer_wall_hartree=0.012,
        )
        results[label] = {
            "substitutions_one_based": substitutions,
            "atom_masses_amu": list(path.atom_masses_amu),
            "path_range_sqrt_amu_angstrom": [path.coordinates[0], path.coordinates[-1]],
            "kinetic_metric_range": [min(path.kinetic_metric), max(path.kinetic_metric)],
            "grid_sizes": list(convergence.grid_sizes),
            "splittings_MHz": list(convergence.splittings_MHz),
            "boundary_probabilities": list(convergence.boundary_probabilities),
            "converged": convergence.converged,
            "final_splitting_MHz": convergence.splitting_MHz,
        }
    output = {
        "schema": "matrix.lock.formic_acid_dimer_isotopologues.v1",
        "electronic_path": str(args.path),
        "reconstruction": (
            "common Born-Oppenheimer Cartesian valley; isotope-specific Eckart alignment, "
            "mass arc length, kinetic metric, and LOCK grid"
        ),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
