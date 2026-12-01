"""Matched single-mode ESALC-I/C PT2D benchmark for acetic acid and uracil."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, MolecularGeometry, analyze_molecular_symmetry
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_smith import (
    build_eckart_constrained_gic_chart, read_gic_definition_from_xyzin,
)
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import (
    acquire_sonic_vpt2_from_cartesian_evaluator, sonic_vpt2_x_matrix,
)
from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients
from matrix_trinity.keymaker_esalci_gvpt2 import (
    _eckart_projected_cartesian_modes,
    _fundamental_polyad_spectrum_states,
    run_esalci_gvpt2_gdv_frame_protocol,
    run_esalci_gvpt2_smith_metric_eckart_protocol,
)
from matrix_trinity.sparse_stencil import SparseModeContributionCache
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints, compact


ROOT = Path(__file__).resolve().parent
STEP = 0.16
ATOMS = {1: "H", 6: "C", 7: "N", 8: "O"}
MASSES = {1: 1.00782503223, 6: 12.0, 7: 14.00307400443, 8: 15.99491461957}


def _json_default(value: object) -> object:
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def run(name: str, *, metric_only: bool = False, cache_only: bool = False,
        cartesian_only: bool = False, gdv_step: bool = False) -> dict:
    if name not in ("acetic_acid", "uracil"):
        raise ValueError("unknown benchmark molecule")
    if gdv_step and cartesian_only:
        from .punch_checkpoint_validation import validate

        return validate(name)
    folder = ROOT / name
    reference_data = read_gaussian_fchk(folder / "reference/reference.fchk")
    xyz_bohr = np.asarray(reference_data.cartesian_coordinates_bohr).reshape(-1, 3)
    xyz_angstrom = xyz_bohr * BOHR_TO_ANGSTROM
    atomic_numbers = np.asarray(reference_data.atomic_numbers, dtype=int)
    masses = np.array([MASSES[int(z)] for z in atomic_numbers])
    atoms = tuple(ATOMS[int(z)] for z in atomic_numbers)
    mode_count = 3 * len(atoms) - 6
    frozen = read_gic_definition_from_xyzin(folder / "definition.xyzin")
    if frozen.rank != mode_count:
        raise ValueError("SMITH chart has the wrong vibrational rank")
    smith_chart = build_eckart_constrained_gic_chart(
        frozen, xyz_angstrom, masses,
    )
    geometry = lambda s: (
        smith_chart.geometry_at_displacement_angstrom(s) / BOHR_TO_ANGSTROM
    )
    b = BOHR_TO_ANGSTROM * smith_chart.frozen_b_per_angstrom
    derivative = build_sparse_gic_b_matrix_derivative(
        frozen, coordinates_angstrom=xyz_angstrom,
    )
    if derivative.numerical_fallback_primitives:
        raise ValueError("SMITH B-prime is not fully analytic")
    report = {
        "molecule": name,
        "method": "B3LYP-D3BJ/6-31G*",
        "backend": "G16.C02",
        "step_dimensionless": STEP,
        "internal_coordinate_count": mode_count,
        "smith_b_rank": int(np.linalg.matrix_rank(b)),
        "smith_b_smallest_singular_value": float(np.linalg.svd(b, compute_uv=False)[-1]),
        "smith_bprime_analytic": True,
    }
    if metric_only:
        return report

    backend = ElectronicPoints(
        folder, xyz_bohr, atoms, allow_new=not cache_only,
        fixed_frame=gdv_step,
    )
    if gdv_step and not backend.grid_orientation_fixed:
        raise RuntimeError(
            "Separate Gaussian symmetry-following Hessian jobs do not hold the "
            "DFT grid orientation fixed; use the single-job Freq=Anharm field"
        )
    reference = backend.point(xyz_angstrom)
    backend.gradient0 = np.asarray(reference["gradient"]).copy()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=xyz_angstrom),
        distance_tolerance=1e-8, inertia_tolerance=1e-8, max_rotation_order=6,
    )
    electronic = SymmetryStencilEvaluator(
        backend.evaluate, xyz_angstrom, masses, symmetry.operations,
        tolerance_angstrom=1e-8, gradient_offset=backend.gradient0,
    )
    digest = hashlib.sha256()
    digest.update((folder / "reference/reference.fchk").read_bytes())
    digest.update((folder / "definition.xyzin").read_bytes())
    digest.update(str(STEP).encode())
    digest.update(backend.cache_route.encode())
    digest.update(b"rectilinear-esalcc-v3")
    digest.update(b"gdv-massweighted-step" if gdv_step else b"uniform-dimensionless-step")
    namespace = digest.hexdigest()
    options = dict(max_quanta=2, max_states=600, resonance_policy="fermi_auto",
                   fermi_basis_policy="tars_auto")
    internal_protocol = (run_esalci_gvpt2_gdv_frame_protocol if gdv_step
                         else run_esalci_gvpt2_smith_metric_eckart_protocol)
    acquired_i = None if cartesian_only else internal_protocol(
        smith_definition=frozen,
        **({"fixed_cartesian_frame": backend.fixed_frame} if gdv_step else {}),
        atomic_numbers=atomic_numbers, masses_amu=masses, frozen_esalci_b=b,
        geometry_at_s=geometry, evaluator=electronic,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        mode_contribution_cache=SparseModeContributionCache(
            folder / "mode_contributions/esalci", namespace=namespace,
        ),
        spectrum_state_policy="fundamentals_polyads",
        include_rovibrational=False, **options,
    )
    frequencies, cartesian_modes = _eckart_projected_cartesian_modes(
        (np.asarray(reference["hessian"]) if gdv_step else
         lower_to_symmetric(reference_data.cartesian_hessian_lower)),
        xyz_bohr, masses, 3,
    )
    def cart_geometry(s: np.ndarray) -> np.ndarray:
        return xyz_bohr + (cartesian_modes @ np.asarray(s)).reshape(-1, 3)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=masses,
        evaluator=electronic, coordinate_count=mode_count,
        mode_contribution_cache=SparseModeContributionCache(
            folder / "mode_contributions/esalcc", namespace=namespace,
        ),
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        step_mass_weighted_angstrom=0.01 if gdv_step else None,
        cubic_estimator_policy="hessian_mean" if gdv_step else "hessian_gradient_mean",
        complete_quartic=False, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    result_c = solve_sonic_gvpt2(acquired_c.field, **options)
    field_c = acquired_c.field
    np.savez_compressed(
        folder / ("esalcc_gdv_field_diagnostics.npz" if gdv_step
                  else "esalcc_field_diagnostics.npz"),
        harmonic_sonic=field_c.harmonic_sonic,
        cubic_sonic=field_c.cubic_sonic,
        quartic_sonic=field_c.quartic_sonic,
        metric_first_sonic=field_c.metric_first_sonic,
        metric_second_sonic=field_c.metric_second_sonic,
        x_matrix_cm=sonic_vpt2_x_matrix(field_c),
    )
    transform = np.asarray(acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])

    def cart_property_gradient(s: np.ndarray) -> np.ndarray:
        position = cart_geometry(s)
        value = electronic(position * BOHR_TO_ANGSTROM)
        epsilon = 1e-4
        tangent = np.column_stack([
            ((cart_geometry(s + epsilon * np.eye(mode_count)[j])
              - cart_geometry(s - epsilon * np.eye(mode_count)[j])) / (2 * epsilon)).reshape(-1)
            for j in range(mode_count)
        ])
        return np.asarray(value.dipole_derivatives_au_per_bohr) @ tangent

    dipole_c = acquire_modal_property_derivatives_from_gradients(
        cart_property_gradient, transform, component_count=3,
        step_dimensionless=np.asarray(acquired_c.acquisition["mode_steps_dimensionless"]),
        single_mode_only=True,
    )
    spectrum_c = sonic_gvpt2_spectrum(
        _fundamental_polyad_spectrum_states(result_c), dipole=dipole_c,
        field=acquired_c.field, transition_order="second",
    )
    harmonic_residual = None if acquired_i is None else float(np.max(abs(
        np.sort(acquired_i.gvpt2.frequencies_cm) - np.sort(frequencies)
    )))
    if harmonic_residual is not None and harmonic_residual > 0.01:
        raise ValueError(f"harmonic ESALC-I/C identity failed: {harmonic_residual}")
    report.update({
        "reference_energy_hartree": float(reference["energy"]),
        "reference_gradient_max_hartree_per_bohr": float(np.max(abs(backend.gradient0))),
        "point_group": symmetry.point_group,
        "harmonic_identity_residual_cm": harmonic_residual,
        "esalci": None if acquired_i is None else compact(
            acquired_i.gvpt2, acquired_i.spectrum,
            acquired_i.dipole_derivatives),
        "esalcc": compact(result_c, spectrum_c, dipole_c),
        "esalcc_acquisition": acquired_c.acquisition,
        "new_electronic_points": backend.new,
        "reused_electronic_points": backend.reused,
        "symmetry_reused_electronic_points": electronic.reused,
    })
    output = "comparison_gdv_step.json" if gdv_step else "comparison.json"
    (folder / output).write_text(json.dumps(report, default=_json_default, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("acetic_acid", "uracil"))
    parser.add_argument("--metric-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--cartesian-only", action="store_true")
    parser.add_argument("--gdv-step", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.name, metric_only=args.metric_only,
                         cache_only=args.cache_only, cartesian_only=args.cartesian_only,
                         gdv_step=args.gdv_step),
                     default=_json_default, indent=2))
