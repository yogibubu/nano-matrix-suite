"""Reuse the saved H2CO field for a C=O/CH local-tail diagnostic.

The three retained modes omit the bends and their Fermi partners.  This is
therefore a reduced-field diagnostic, not a prediction of the full spectrum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_trinity import SonicPropertyDerivatives, SonicVPT2Input
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum

from benchmarks.trinity_esalci_water_b3lyp.morse_completion import (
    bond_parameters, diagonalize,
)


ROOT = Path(__file__).resolve().parent
MODES = (3, 4, 5)  # C=O, symmetric CH, antisymmetric CH


def subset(tensor: np.ndarray, *, leading: int = 0) -> np.ndarray:
    indices = ((slice(None),) * leading
               + np.ix_(*([np.asarray(MODES)] * (tensor.ndim - leading))))
    return np.asarray(tensor[indices])


def run() -> dict:
    saved = np.load(ROOT / "field_diagnostic.npz")
    comparison = json.loads((ROOT / "comparison.json").read_text())
    names = ("harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
             "metric_first_sonic", "metric_second_sonic")
    field = SonicVPT2Input(**{
        name: subset(saved[f"esalci_{name}"]) for name in names
    }, pseudopotential_cm=float(saved["esalci_pseudopotential_cm"]))
    dipole = SonicPropertyDerivatives(**{
        name: subset(saved[f"esalci_dipole_{name}"], leading=1)
        for name in ("first", "second", "third")
    })
    transform = np.asarray(
        comparison["esalci_acquisition"]["sonic_displacements_per_dimensionless_mode"]
    )[:, MODES]
    rows = np.zeros((3, 6))
    rows[0, 0] = 1
    rows[1, 1:3] = (1, 1) / np.sqrt(2)
    rows[2, 1:3] = (1, -1) / np.sqrt(2)
    bonds = bond_parameters(field, transform, rows, 3)

    pt = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    spectrum = sonic_gvpt2_spectrum(pt, dipole=dipole, field=field,
                                    transition_order="second")
    quartic = diagonalize(field, [], 11, dipole=dipole)
    sextic = diagonalize(field, bonds, 11, order=6, dipole=dipole)
    full = diagonalize(field, bonds, 12, dipole=dipole)
    earlier = diagonalize(field, bonds, 11)
    rows_out = []
    for mode in range(3):
        state = tuple(int(i == mode) for i in range(3))
        index = spectrum.states.index(state)
        rows_out.append({
            "mode": ("CO", "CH_symmetric", "CH_antisymmetric")[mode],
            "vpt2_cm": float(pt.fundamentals_cm[mode]),
            "vpt2_ir_km_mol": float(spectrum.ir_intensities_km_mol[index]),
            "quartic_variational": quartic[mode],
            "sextic_variational": sextic[mode],
            "full_local_tail_variational": full[mode],
            "full_tail_basis_11_to_12_change_cm": (
                full[mode]["frequency_cm"] - earlier[mode]["frequency_cm"]),
        })
    result = {
        "schema": "matrix.trinity.h2co_reduced_local_tail.v1",
        "field": "saved B3LYP/6-31G(d) ESALC-I single-mode Hessian field",
        "retained_modes": list(MODES),
        "omitted_modes": [0, 1, 2],
        "caution": "Reduced three-mode diagnostic; Fermi partners and other bends are absent.",
        "rows": rows_out,
    }
    (ROOT / "morse_reduced_control.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
