"""Check an anchor-free, geometry-current local MP2-like pair term.

This is a derivative and invariance diagnostic, not a fitted force field.
The expensive PySCF ERI and GFN2 response are evaluated at every geometry.
"""

from __future__ import annotations

import copy
import json

import numpy as np

from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from audit_true_bond_eri import _audit_case
from certify_true_eri_orbital_response import (
    DATA, DIAGNOSTIC_SCF, _analytic_case, _prepare_analytic,
)


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geometry_current_eri_20261003.json"
STEP_BOHR = 1e-4


def _energy(raw, bond):
    audited = _audit_case(raw, calculator_kwargs=DIAGNOSTIC_SCF)
    measured = next(row for row in audited["bonds"]
                    if row["atoms_zero_based"] == list(bond))
    coupling = measured["eri_ia_ia_hartree"]
    gap = measured["local_gap_hartree"]
    return -0.5 * coupling * coupling / gap


def _energy_gradient(raw, bond):
    coordinates = np.asarray(raw["coordinates_angstrom"])
    gradient = np.zeros_like(coordinates)
    energy = None
    prepared = _prepare_analytic(raw)
    for atom in range(len(coordinates)):
        for component in range(3):
            direction = np.zeros_like(coordinates)
            direction[atom, component] = 1.0
            measurement = _analytic_case(raw, bond, direction, prepared=prepared)
            coupling = measurement["coupling_hartree"]
            gap = measurement["gap_hartree"]
            current_energy = -0.5 * coupling * coupling / gap
            if energy is None:
                energy = current_energy
            elif abs(energy - current_energy) > 1e-10:
                raise RuntimeError("inconsistent energy between derivative directions")
            coupling_derivative = measurement[
                "analytic_coupling_derivative_hartree_per_bohr"
            ]
            gap_derivative = measurement[
                "analytic_gap_derivative_hartree_per_bohr"
            ]
            gradient[atom, component] = (
                -coupling * coupling_derivative / gap
                + 0.5 * coupling * coupling * gap_derivative / gap**2
            )
    return energy, gradient


def main():
    source = json.loads(DATA.read_text())
    water = next(case for case in source["cases"]
                 if case["id"] == "LCB26:harmonic:water")
    h2 = {
        "id": "synthetic:H2:0.74angstrom", "split": "diagnostic",
        "symbols": ["H", "H"], "charge": 0, "multiplicity": 1,
        "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "bonds": [{"atoms_zero_based": [0, 1], "distance_bohr":
                   0.74 * ANGSTROM_TO_BOHR, "pauling_order": 1.0}],
    }
    displaced_water = copy.deepcopy(water)
    displaced_water["id"] = "LCB26:harmonic:water:bond_displaced_0.05angstrom"
    displaced_coordinates = np.asarray(water["coordinates_angstrom"], dtype=float)
    bond_axis = displaced_coordinates[1] - displaced_coordinates[0]
    displaced_coordinates[1] += 0.05 * bond_axis / np.linalg.norm(bond_axis)
    displaced_water["coordinates_angstrom"] = displaced_coordinates.tolist()
    rows = []
    for raw, bond in ((h2, (0, 1)), (water, (0, 1)),
                      (displaced_water, (0, 1))):
        energy, gradient = _energy_gradient(raw, bond)
        numerical = np.zeros_like(gradient)
        for atom in range(len(gradient)):
            for component in range(3):
                values = []
                for sign in (-1, 1):
                    moved = copy.deepcopy(raw)
                    coordinates = np.asarray(raw["coordinates_angstrom"], dtype=float)
                    coordinates[atom, component] += (
                        sign * STEP_BOHR / ANGSTROM_TO_BOHR
                    )
                    moved["coordinates_angstrom"] = coordinates.tolist()
                    values.append(_energy(moved, bond))
                numerical[atom, component] = (values[1] - values[0]) / (2 * STEP_BOHR)
        positions = np.asarray(raw["coordinates_angstrom"]) * ANGSTROM_TO_BOHR
        rows.append({
            "id": raw["id"], "bond_atoms_zero_based": list(bond),
            "energy_hartree": energy,
            "analytic_gradient_hartree_per_bohr": gradient.tolist(),
            "numerical_gradient_hartree_per_bohr": numerical.tolist(),
            "max_gradient_absolute_error_hartree_per_bohr": float(
                np.max(np.abs(gradient - numerical))
            ),
            "net_force_norm_hartree_per_bohr": float(
                np.linalg.norm(np.sum(gradient, axis=0))
            ),
            "torque_norm_hartree": float(np.linalg.norm(
                np.sum(np.cross(positions, gradient), axis=0)
            )),
        })
        if (rows[-1]["max_gradient_absolute_error_hartree_per_bohr"] > 1e-7
                or rows[-1]["net_force_norm_hartree_per_bohr"] > 1e-8
                or rows[-1]["torque_norm_hartree"] > 1e-8):
            raise RuntimeError(f"geometry-current certificate failed: {raw['id']}")
        print(raw["id"], rows[-1]["max_gradient_absolute_error_hartree_per_bohr"],
              flush=True)
    report = {
        "schema": "matrix.localized_gfn2_geometry_current_eri.v1",
        "expression": "E=-K(R)^2/[2 Delta(R)] with K=(ia|ia) and local occupied-virtual gap Delta, both recomputed from GFN2 at each geometry",
        "status": "unfitted derivative diagnostic; no equilibrium or speed claim",
        "diagnostic_scf_tolerances": DIAGNOSTIC_SCF,
        "finite_difference_step_bohr": STEP_BOHR,
        "cases": rows,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
