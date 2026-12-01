"""OH-only H2O2 control using one persistently saved ESALC-I field."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity import SonicPropertyDerivatives, SonicVPT2Input
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_single_mode_protocol

from benchmarks.trinity_esalci_h2o2_b3lyp.compare import (
    B3LYPH2O2, MASSES, Z, align_eckart, h2o2_chart,
)
from benchmarks.trinity_esalci_water_b3lyp.morse_completion import (
    bond_parameters, diagonalize,
)


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / "tests/fixtures/trinity_h2o2_esalci_field_h016.npz"
MODES = (4, 5)


def acquire() -> None:
    reference = json.loads((ROOT / "comparison_single_mode.json").read_text())
    geometry_angstrom = np.asarray(reference["optimized_geometry_angstrom"])
    geometry, b, _ = h2o2_chart(geometry_angstrom)
    backend = B3LYPH2O2()
    xyz = geometry_angstrom / BOHR_TO_ANGSTROM
    backend.reference_xyz = align_eckart(xyz, xyz) * BOHR_TO_ANGSTROM
    origin = backend.point(backend.reference_xyz, hessian=True)
    if abs(origin["energy"] - reference["optimized_energy_hartree"]) > 1e-7:
        raise ValueError("saved H2O2 reference SCF energy differs")
    backend.reference_gradient = origin["gradient"].copy()
    result = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=Z, masses_amu=MASSES, frozen_esalci_b=b,
        geometry_at_s=geometry, evaluator=backend.evaluate,
        dipole_at_s=lambda s: backend.dipole(geometry(s)),
        step_dimensionless=0.16, dipole_step_dimensionless=0.16,
        geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
    )
    field = result.acquired.field
    dipole = result.dipole_derivatives
    arrays = {name: np.asarray(getattr(field, name)) for name in (
        "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
        "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
    )}
    arrays.update({f"dipole_{name}": np.asarray(getattr(dipole, name))
                   for name in ("first", "second", "third")})
    arrays["displacement_per_q"] = np.asarray(
        result.acquired.acquisition["sonic_displacements_per_dimensionless_mode"])
    arrays["optimized_energy_hartree"] = origin["energy"]
    arrays["step_dimensionless"] = 0.16
    arrays["method"] = "B3LYP/6-31G*"
    arrays["backend"] = "PySCF RKS"
    arrays["hessian_evaluations"] = backend.hessian_count
    arrays["scf_evaluations"] = backend.scf_count
    np.savez_compressed(ARCHIVE, **arrays)


def run(*, acquire_if_missing: bool = False) -> dict:
    if not ARCHIVE.exists():
        if not acquire_if_missing:
            raise FileNotFoundError(f"{ARCHIVE} absent; run once with --acquire")
        acquire()
    saved = np.load(ARCHIVE)

    def slice_modes(value, leading=0):
        indices = ((slice(None),) * leading
                   + np.ix_(*([np.asarray(MODES)] * (value.ndim - leading))))
        return np.asarray(value[indices])

    field = SonicVPT2Input(**{
        name: slice_modes(saved[name]) for name in (
            "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
            "metric_first_sonic", "metric_second_sonic")
    }, pseudopotential_cm=float(saved["pseudopotential_cm"]))
    dipole = SonicPropertyDerivatives(**{
        name: slice_modes(saved[f"dipole_{name}"], 1)
        for name in ("first", "second", "third")
    })
    rows = np.zeros((2, 6))
    rows[0, :2] = np.array((1, 1)) / np.sqrt(2)
    rows[1, :2] = np.array((1, -1)) / np.sqrt(2)
    bonds = bond_parameters(field, saved["displacement_per_q"][:, MODES], rows, 2)
    pt = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    spectrum = sonic_gvpt2_spectrum(pt, field=field, dipole=dipole,
                                    transition_order="second")
    quartic = diagonalize(field, [], 16, dipole=dipole)
    sextic = diagonalize(field, bonds, 16, order=6, dipole=dipole)
    full = diagonalize(field, bonds, 16, dipole=dipole)
    previous = diagonalize(field, bonds, 15)
    report = {
        "schema": "matrix.trinity.h2o2_reduced_oh_tail.v1",
        "field_archive": str(ARCHIVE),
        "retained_modes": list(MODES),
        "omitted_modes": [0, 1, 2, 3],
        "caution": "OH-only reduced diagnostic; torsion, bends, OO stretch and their couplings are absent.",
        "rows": [],
    }
    for mode in range(2):
        state = tuple(int(i == mode) for i in range(2))
        index = spectrum.states.index(state)
        report["rows"].append({
            "mode": ("OH_symmetric", "OH_antisymmetric")[mode],
            "vpt2_cm": float(pt.fundamentals_cm[mode]),
            "vpt2_ir_km_mol": float(spectrum.ir_intensities_km_mol[index]),
            "quartic_variational": quartic[mode],
            "sextic_variational": sextic[mode],
            "full_local_tail_variational": full[mode],
            "full_tail_basis_15_to_16_change_cm": (
                full[mode]["frequency_cm"] - previous[mode]["frequency_cm"]),
        })
    (ROOT / "morse_reduced_control.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(acquire_if_missing=args.acquire), indent=2))
