"""Complete pair-mode H2O2 quartic and dipole-cubic acquisition."""

from __future__ import annotations

import json

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity import (
    SonicPropertyDerivatives, SonicVPT2Input, solve_sonic_gvpt2,
    sonic_gvpt2_spectrum,
)
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_protocol

from benchmarks.trinity_esalci_h2o2_b3lyp.analytic_dipole_control import (
    G16H2O2, ROOT, STEP,
)
from benchmarks.trinity_esalci_h2o2_b3lyp.compare import (
    MASSES, Z, align_eckart, cartesian_modes, compact, h2o2_chart,
)


OUT = ROOT / "full_field_control.json"
ARCHIVE = ROOT / "analytic_dipole_field.npz"
FULL_ARCHIVE = ROOT / "full_analytic_dipole_field.npz"
FIELD_NAMES = (
    "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
    "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
)


def field_from_saved(saved, side):
    return SonicVPT2Input(**{
        name: np.asarray(saved[f"{side}_{name}"]) for name in FIELD_NAMES
    })


def dipole_from_saved(saved, side):
    return SonicPropertyDerivatives(**{
        name: np.asarray(saved[f"{side}_dipole_{name}"])
        for name in ("first", "second", "third")
    })


def spectrum(field, dipole):
    solved = solve_sonic_gvpt2(field, max_quanta=2, max_states=30,
                              resonance_policy="none")
    result = sonic_gvpt2_spectrum(
        solved, field=field, dipole=dipole, transition_order="second")
    return solved, result


def run() -> dict:
    previous = json.loads((ROOT / "comparison_single_mode.json").read_text())
    xyz = np.asarray(previous["optimized_geometry_angstrom"], dtype=float)
    reference = align_eckart(xyz / BOHR_TO_ANGSTROM, xyz / BOHR_TO_ANGSTROM)
    geometry_i, b, _ = h2o2_chart(xyz)
    backend = G16H2O2(reference)
    point0 = backend.point(backend.reference_xyz)
    backend.reference_gradient = np.asarray(point0["gradient"]).copy()
    esalci = run_esalci_gvpt2_protocol(
        atomic_numbers=Z, masses_amu=MASSES, frozen_esalci_b=b,
        geometry_at_s=geometry_i, evaluator=backend.evaluate,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
        quartic_policy="complete",
    )
    modes = cartesian_modes(point0["hessian"])

    def geometry_c(s):
        return align_eckart(reference + (modes @ s).reshape(4, 3), reference)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry_c, masses_amu=MASSES,
        evaluator=backend.evaluate, coordinate_count=6,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=True, return_field=True,
    )
    displacement_c = np.asarray(
        acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])

    def dipole_jacobian_c(s):
        h = 1e-4
        tangent = np.column_stack([
            ((geometry_c(s + h * np.eye(6)[j]) - geometry_c(s - h * np.eye(6)[j]))
             / (2 * h)).reshape(-1) for j in range(6)
        ])
        point = backend.point(geometry_c(s) * BOHR_TO_ANGSTROM)
        return point["dipole_jacobian"] @ tangent

    dipole_c = acquire_modal_property_derivatives_from_gradients(
        dipole_jacobian_c, displacement_c, component_count=3,
        step_dimensionless=STEP, single_mode_only=False,
    )
    full = {
        "esalci": (esalci.acquired.field, esalci.dipole_derivatives),
        "esalcc": (acquired_c.field, dipole_c),
    }
    np.savez_compressed(
        FULL_ARCHIVE,
        **{f"{side}_{name}": np.asarray(getattr(field, name))
           for side, (field, _) in full.items() for name in FIELD_NAMES},
        **{f"{side}_dipole_{name}": np.asarray(getattr(dipole, name))
           for side, (_, dipole) in full.items()
           for name in ("first", "second", "third")},
    )
    rows = {}
    with np.load(ARCHIVE) as saved:
        for side, (field_full, dipole_full) in full.items():
            field_reduced = field_from_saved(saved, side)
            dipole_reduced = dipole_from_saved(saved, side)
            field_full_f4 = SonicVPT2Input(**{
                name: getattr(field_full if name == "quartic_sonic" else field_reduced, name)
                for name in FIELD_NAMES
            })
            field_full_g2 = SonicVPT2Input(**{
                name: getattr(field_full if name == "metric_second_sonic" else field_reduced, name)
                for name in FIELD_NAMES
            })
            variants = {
                "single_mode": (field_reduced, dipole_reduced),
                "full_field_reduced_dipole": (field_full, dipole_reduced),
                "reduced_field_full_dipole": (field_reduced, dipole_full),
                "full_f4_reduced_g2_full_dipole": (field_full_f4, dipole_full),
                "reduced_f4_full_g2_full_dipole": (field_full_g2, dipole_full),
                "full_field_and_dipole": (field_full, dipole_full),
            }
            output = {}
            for label, (force_field, property_field) in variants.items():
                solved, spec = spectrum(force_field, property_field)
                output[label] = compact(solved, spec, property_field)
            rows[side] = output
    final_i = rows["esalci"]["full_field_and_dipole"]
    final_c = rows["esalcc"]["full_field_and_dipole"]
    frequency_residual = float(np.max(abs(
        np.asarray(final_i["harmonic_cm"]) - np.asarray(final_c["harmonic_cm"]))))
    if frequency_residual > 0.01:
        raise AssertionError("complete I/C harmonic identity failed")
    report = {
        "schema": "matrix.trinity.h2o2_full_analytic_field_control.v1",
        "method": "G16.C02 B3LYP/6-31G(d)",
        "step_dimensionless": STEP,
        "stencil": "reference, +/- single modes and four +/- combinations per mode pair",
        "new_g16_points": backend.new_points,
        "cached_g16_points": backend.cached_points,
        "distinct_g16_points": len(backend.memory),
        "harmonic_identity_residual_cm": frequency_residual,
        "esalci_acquisition": esalci.acquired.acquisition,
        "esalcc_acquisition": acquired_c.acquisition,
        "variants": rows,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    report = run()
    print(json.dumps({
        "new_g16_points": report["new_g16_points"],
        "cached_g16_points": report["cached_g16_points"],
        "harmonic_identity_residual_cm": report["harmonic_identity_residual_cm"],
        "oo_intensity_km_mol": {
            side: {variant: data["fundamental_ir_km_mol"][1]
                   for variant, data in values.items()}
            for side, values in report["variants"].items()
        },
    }, indent=2))
