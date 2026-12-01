"""Matched ESALC-I/C GVPT2 and rovibrational test for glycine I."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, MolecularGeometry, analyze_molecular_symmetry
from matrix_gaussian import read_gaussian_fchk
from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, build_gic_b_matrix
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import (
    acquire_modal_property_derivatives_from_gradients,
)
from matrix_trinity.keymaker_esalci_gvpt2 import (
    _eckart_projected_cartesian_modes,
    _fundamental_polyad_spectrum_states,
    run_esalci_gvpt2_smith_metric_eckart_protocol,
)
from matrix_trinity.sonic_rovibrational import acquire_sonic_rovibrational_constants
from matrix_trinity.sparse_stencil import SparseModeContributionCache
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_formic_d3bj.compare import (
    ElectronicPoints, align_eckart, chart, compact,
)


ROOT = Path(__file__).resolve().parent
ATOMS = ("C", "O", "O", "H", "C", "H", "H", "N", "H", "H")
MASSES = np.array((12.0, 15.99491461957, 15.99491461957, 1.00782503223,
                   12.0, 1.00782503223, 1.00782503223, 14.00307400443,
                   1.00782503223, 1.00782503223))
STEP = 0.16


def _json_default(value):
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def glycine_definition(xyz: np.ndarray) -> GICDefinition:
    """Nonredundant bond/angle/dihedral chart for the common glycine atom order."""
    refs = {
        2: (1,), 3: (1, 2), 4: (3, 1, 2), 5: (1, 3, 2),
        6: (5, 1, 3), 7: (5, 1, 6), 8: (5, 1, 6),
        9: (8, 5, 1), 10: (8, 5, 9),
    }
    family = {"R": "STRETCH", "A": "BEND", "D": "TORSION"}
    items = [(kind, (atom,) + refs[atom][:index + 1])
             for atom in range(2, 11)
             for index, kind in enumerate(("R", "A", "D"))
             if len(refs[atom]) > index]
    primitives = tuple(
        GICPrimitive(f"P{i}", f"P{i}", family[kind], kind, atoms)
        for i, (kind, atoms) in enumerate(items, 1)
    )
    gics = tuple(FrozenGIC(
        f"G{i}", p.name, p.family, "A", p.identifier, p.gaussian_expression(),
    ) for i, p in enumerate(primitives, 1))
    definition = GICDefinition(
        backend="matrix-smith-native.v1", point_group="C1", symmetrize=False,
        target_rank=len(gics), rank=len(gics), candidate_count=len(gics),
        reference_coordinates_angstrom=tuple(map(tuple, xyz)),
        primitives=primitives, gics=gics,
    )
    if len(gics) != 24 or np.linalg.matrix_rank(
            np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=xyz).rows)) != 24:
        raise ValueError("glycine internal chart is not full rank")
    return definition


def run(*, metric_only: bool = False, cache_only: bool = False,
        folder: Path = ROOT, conformer: str = "glycine I") -> dict:
    folder = Path(folder)
    reference = read_gaussian_fchk(folder / "reference/reference.fchk")
    if tuple(int(z) for z in reference.atomic_numbers) != (6, 8, 8, 1, 6, 1, 1, 7, 1, 1):
        raise ValueError("glycine reference atom order changed")
    xyz_bohr = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    xyz = xyz_bohr * BOHR_TO_ANGSTROM
    frozen = glycine_definition(xyz)
    geometry, b = chart(frozen, xyz, MASSES)
    derivative = build_sparse_gic_b_matrix_derivative(frozen, coordinates_angstrom=xyz)
    if derivative.numerical_fallback_primitives:
        raise ValueError("glycine Smith B-prime is not fully analytic")
    report = {
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02",
        "conformer": conformer, "step_dimensionless": STEP,
        "metric_step_dimensionless": 0.02,
        "internal_coordinate_count": 24,
        "smith_b_rank": int(np.linalg.matrix_rank(b)),
        "smith_bprime_analytic": True,
    }
    if metric_only:
        return report
    points = ElectronicPoints(folder, xyz_bohr, ATOMS, allow_new=not cache_only)
    point0 = points.point(xyz)
    points.gradient0 = np.asarray(point0["gradient"]).copy()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=ATOMS, coordinates_angstrom=xyz),
        distance_tolerance=1e-8, inertia_tolerance=1e-8, max_rotation_order=6,
    )
    electronic = SymmetryStencilEvaluator(
        points.evaluate, xyz, MASSES, symmetry.operations,
        tolerance_angstrom=1e-8, gradient_offset=points.gradient0,
    )
    signature = hashlib.sha256()
    signature.update(f"B3LYP-D3BJ/6-31G* {conformer} single-mode v1".encode())
    signature.update(np.ascontiguousarray(xyz).tobytes())
    signature.update(np.ascontiguousarray(b).tobytes())
    signature.update(Path(__file__).read_bytes())
    namespace = signature.hexdigest()
    cache_i = SparseModeContributionCache(
        folder / "mode_contributions/esalci", namespace=namespace,
    )
    cache_c = SparseModeContributionCache(
        folder / "mode_contributions/esalcc", namespace=namespace,
    )
    internal = run_esalci_gvpt2_smith_metric_eckart_protocol(
        smith_definition=frozen,
        atomic_numbers=np.asarray(reference.atomic_numbers),
        masses_amu=MASSES, frozen_esalci_b=b,
        geometry_at_s=geometry, evaluator=electronic,
        mode_contribution_cache=cache_i,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=500, resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
        spectrum_state_policy="fundamentals_polyads",
    )
    n = 24
    hessian = np.asarray(point0["hessian"])
    _, modes = _eckart_projected_cartesian_modes(hessian, xyz_bohr, MASSES, 3)
    center = np.average(xyz_bohr, axis=0, weights=MASSES)

    def cart_geometry(s: np.ndarray) -> np.ndarray:
        moved = xyz_bohr + (modes @ np.asarray(s)).reshape(-1, 3)
        return align_eckart(moved, xyz_bohr, MASSES) + center

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=MASSES,
        evaluator=electronic, coordinate_count=n,
        mode_contribution_cache=cache_c,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    cartesian = solve_sonic_gvpt2(
        acquired_c.field, max_quanta=2, max_states=500,
        resonance_policy="fermi_auto", fermi_basis_policy="tars_auto",
    )
    transform = np.asarray(acquired_c.acquisition[
        "sonic_displacements_per_dimensionless_mode"])

    def cart_dipole_gradient(s: np.ndarray) -> np.ndarray:
        point = electronic(cart_geometry(s) * BOHR_TO_ANGSTROM)
        h = 1e-4
        tangent = np.column_stack([
            ((cart_geometry(s + h * np.eye(n)[j])
              - cart_geometry(s - h * np.eye(n)[j])) / (2 * h)).reshape(-1)
            for j in range(n)
        ])
        return np.asarray(point.dipole_derivatives_au_per_bohr) @ tangent

    dipole_c = acquire_modal_property_derivatives_from_gradients(
        cart_dipole_gradient, transform, component_count=3,
        step_dimensionless=STEP, single_mode_only=True,
    )
    spectrum_c = sonic_gvpt2_spectrum(
        _fundamental_polyad_spectrum_states(cartesian), dipole=dipole_c,
        field=acquired_c.field, transition_order="second",
    )
    rovib_c = acquire_sonic_rovibrational_constants(
        acquired_c, geometry_at_s=cart_geometry, masses_amu=MASSES,
    )
    rovib_i = internal.rovibrational
    if rovib_i is None:
        raise RuntimeError("ESALC-I protocol omitted rovibrational constants")
    frequency_residual = float(np.max(abs(
        np.sort(internal.gvpt2.frequencies_cm) - np.sort(cartesian.frequencies_cm))))
    report.update({
        "reference_energy_hartree": float(point0["energy"]),
        "reference_gradient_max_hartree_per_bohr": float(np.max(abs(points.gradient0))),
        "new_electronic_points": points.new,
        "reused_electronic_points": points.reused,
        "symmetry_reused_electronic_points": electronic.reused,
        "harmonic_frequency_residual_cm": frequency_residual,
        "esalci": compact(internal.gvpt2, internal.spectrum, internal.dipole_derivatives),
        "esalcc": compact(cartesian, spectrum_c, dipole_c),
        "rovibrational": {
            "be_cm_i": rovib_i.equilibrium_b_cm.tolist(),
            "be_cm_c": rovib_c.equilibrium_b_cm.tolist(),
            "delta_b_cm_i": rovib_i.delta_b_cm.tolist(),
            "delta_b_cm_c": rovib_c.delta_b_cm.tolist(),
            "b0_cm_i": rovib_i.ground_b_cm.tolist(),
            "b0_cm_c": rovib_c.ground_b_cm.tolist(),
            "tau_prime_cm_i": rovib_i.tau_prime_cm.tolist(),
            "tau_prime_cm_c": rovib_c.tau_prime_cm.tolist(),
        },
    })
    if frequency_residual > 0.01:
        raise ValueError("glycine ESALC-I/C harmonic identity failed")
    (folder / "comparison.json").write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        run(metric_only=args.metric_only, cache_only=args.cache_only),
        indent=2, default=_json_default,
    ))
