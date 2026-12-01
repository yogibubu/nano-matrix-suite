"""Prepare B3LYP/6-31+G* CM5/Mayer records for SERAPH case studies."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_pyscf.population import population_observables_from_pyscf  # noqa: E402


def main() -> None:
    from pyscf import dft, gto

    output = ROOT / "benchmarks/seraph/microsolvation"
    output.mkdir(parents=True, exist_ok=True)
    geometry_root = (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
    )
    for name in ("imidazole", "uracil"):
        source = geometry_root / f"{name}.xyz"
        elements, coordinates, _comment = read_xyz_atoms_coords(source)
        molecule = gto.M(
            atom=[
                (element, tuple(xyz))
                for element, xyz in zip(elements, coordinates, strict=True)
            ],
            basis="6-31+g*",
            unit="Angstrom",
            charge=0,
            spin=0,
            verbose=3,
        )
        mean_field = dft.RKS(molecule)
        mean_field.xc = "b3lyp"
        mean_field.grids.level = 3
        mean_field.conv_tol = 1.0e-10
        energy = float(mean_field.kernel())
        if not mean_field.converged:
            raise RuntimeError(f"{name} B3LYP density did not converge")
        observables = population_observables_from_pyscf(
            molecule,
            mean_field.make_rdm1(),
            grid_level=4,
        )
        record = {
            "schema": "matrix.seraph.microsolvation_solute.v1",
            "name": name,
            "geometry_source": str(source.relative_to(ROOT)),
            "electronic_level": (
                "B3LYP/6-31+G*; D3BJ is density-independent and does not "
                "alter CM5/Mayer observables"
            ),
            "energy_hartree": energy,
            "cm5_charges_e": observables.cm5_charges.tolist(),
            "hirshfeld_charges_e": observables.hirshfeld_charges.tolist(),
            "mayer_bond_orders": observables.mayer_bond_orders.tolist(),
            "cm5_sum_e": float(np.sum(observables.cm5_charges)),
        }
        (output / f"{name}_cm5_mayer.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
