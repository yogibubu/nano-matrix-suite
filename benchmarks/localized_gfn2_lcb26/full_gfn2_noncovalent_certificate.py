"""Certify the complete GFN2 noncovalent route on an LCB26 water dimer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_fragment_ndo import (
    FragmentSpec,
    evaluate_full_gfn2_noncovalent_interaction,
)
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR


ROOT = Path(__file__).resolve().parents[2]
WATER = ROOT / "data/lcb26/harmonic/MP2_def2-TZVP/water.json"
REPORT = ROOT / "docs/reports/localized_gfn2_full_noncovalent_water_dimer_20261003.json"
FD_STEP_ANGSTROM = 1.0e-4


def main() -> None:
    record = json.loads(WATER.read_text())
    monomer = np.asarray(
        record["mp2_optimized_coordinates_angstrom_in_lcb26_frame"], dtype=float
    )
    dimer = np.vstack((monomer, monomer + np.asarray((0.0, 3.0, 0.0))))
    symbols = tuple(record["atoms"]) * 2
    fragments = (
        FragmentSpec("water-1", (0, 1, 2)),
        FragmentSpec("water-2", (3, 4, 5)),
    )
    result = evaluate_full_gfn2_noncovalent_interaction(symbols, dimer, fragments)
    direct = GFN2Calculator(
        symbols, temperature_kelvin=0.0, density_solver="diagonalization",
    ).evaluate(
        dimer, compute_bond_orders=False, collect_telemetry=False,
    )
    if not direct.converged:
        raise RuntimeError("direct GFN2 water-dimer calculation did not converge")
    complex_energy_error = abs(result.complex_energy_hartree - direct.energy_hartree)
    complex_gradient_error = float(np.max(np.abs(
        result.complex_gradient_hartree_per_bohr - direct.gradient_hartree_per_bohr
    )))
    if complex_energy_error > 1.0e-9 or complex_gradient_error > 1.0e-7:
        raise RuntimeError("full noncovalent route differs from direct GFN2")

    coordinate = (3, 1)
    displaced = []
    for direction in (1.0, -1.0):
        shifted = dimer.copy()
        shifted[coordinate] += direction * FD_STEP_ANGSTROM
        displaced.append(evaluate_full_gfn2_noncovalent_interaction(
            symbols, shifted, fragments
        ).interaction_energy_hartree)
    numerical_gradient = (displaced[0] - displaced[1]) / (
        2.0 * FD_STEP_ANGSTROM * ANGSTROM_TO_BOHR
    )
    analytic_gradient = float(result.interaction_gradient_hartree_per_bohr[coordinate])
    derivative_error = abs(numerical_gradient - analytic_gradient)
    if derivative_error > 1.0e-5:
        raise RuntimeError(f"noncovalent interaction gradient error: {derivative_error:.3g}")
    report = {
        "schema": "matrix.localized_gfn2_full_noncovalent_certificate.v1",
        "source_record": str(WATER.relative_to(ROOT)),
        "complex": "two LCB26 MP2 water geometries, second translated 3.0 angstrom along y",
        "symbols": symbols,
        "coordinates_angstrom": dimer.tolist(),
        "complex_energy_hartree": result.complex_energy_hartree,
        "isolated_energy_hartree": result.isolated_energy_hartree,
        "interaction_energy_hartree": result.interaction_energy_hartree,
        "complex_energy_error_vs_direct_gfn2_hartree": complex_energy_error,
        "complex_gradient_max_error_vs_direct_gfn2_hartree_per_bohr": complex_gradient_error,
        "finite_difference": {
            "atom_zero_based": coordinate[0],
            "axis": "y",
            "step_angstrom": FD_STEP_ANGSTROM,
            "numerical_gradient_hartree_per_bohr": numerical_gradient,
            "analytic_gradient_hartree_per_bohr": analytic_gradient,
            "absolute_error_hartree_per_bohr": derivative_error,
        },
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "interaction_energy_hartree": result.interaction_energy_hartree,
        "complex_energy_error_hartree": complex_energy_error,
        "complex_gradient_max_error_hartree_per_bohr": complex_gradient_error,
        "interaction_gradient_fd_error_hartree_per_bohr": derivative_error,
    }, indent=2))


if __name__ == "__main__":
    main()
