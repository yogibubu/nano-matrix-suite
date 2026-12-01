"""Single-mode H2O2 control with analytic G16 dipole Jacobians."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity import (project_sonic_property_derivatives,
                            solve_sonic_gvpt2, sonic_gvpt2_spectrum)
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import (
    acquire_modal_property_derivatives_from_gradients,
)
from matrix_trinity.keymaker_esalci_gvpt2 import (
    run_esalci_gvpt2_single_mode_protocol, symmetry_project_dipole_jacobian,
)
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator

from benchmarks.trinity_esalci_h2o2_b3lyp.compare import (
    ATOMS, CHART_ACTION, COMPONENT_ACTION, MASSES, Z, align_eckart,
    cartesian_modes, compact, h2o2_chart,
)


ROOT = Path(__file__).resolve().parent
ROUTE = "#p B3LYP/6-31G(d) Freq=NoRaman Int=UltraFine output=pickett"
REPORT = ROOT / "analytic_dipole_control.json"
STEP = 0.16


class G16H2O2:
    def __init__(self, reference_bohr: np.ndarray) -> None:
        self.reference_xyz = np.asarray(reference_bohr) * BOHR_TO_ANGSTROM
        self.reference_gradient: np.ndarray | None = None
        self.cache_dir = ROOT / "analytic_point_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.memory: dict[str, dict] = {}
        self.new_points = 0
        self.cached_points = 0

    def point(self, xyz_angstrom: np.ndarray) -> dict:
        xyz = np.asarray(xyz_angstrom, dtype=float).reshape(4, 3)
        if np.max(abs(xyz - self.reference_xyz)) < 1e-10:
            xyz = self.reference_xyz
        key = hashlib.sha256(ROUTE.encode() + np.ascontiguousarray(xyz).tobytes()).hexdigest()
        if key in self.memory:
            return self.memory[key]
        path = self.cache_dir / f"{key}.npz"
        if path.exists():
            with np.load(path) as saved:
                if np.max(abs(saved["xyz"] - xyz)) > 1e-12:
                    raise ValueError("H2O2 point-cache geometry collision")
                record = {name: saved[name] for name in
                          ("energy", "gradient", "hessian", "dipole_jacobian")}
            record["energy"] = float(record["energy"])
            self.cached_points += 1
        else:
            record = self._run_point(xyz, key)
            temporary = self.cache_dir / f"{key}.tmp"
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, **record)
            temporary.replace(path)
            self.new_points += 1
            print(f"G16 H2O2: {self.new_points} new point(s)", flush=True)
        self.memory[key] = record
        return record

    def _run_point(self, xyz: np.ndarray, key: str) -> dict:
        if os.environ.get("MATRIX_H2O2_CACHE_ONLY") == "1":
            raise RuntimeError(f"H2O2 point {key} absent from cache")
        workdir = Path(os.environ.get("MATRIX_H2O2_G16_WORKDIR",
                                      "/tmp/matrix-h2o2-g16-analytic")) / key
        workdir.mkdir(parents=True, exist_ok=True)
        lines = ["%chk=point.chk", "%nprocshared=2", "%mem=2GB", ROUTE,
                 "", "H2O2 analytic dipole control", "", "0 1"]
        lines.extend(f"{atom} {x:.12f} {y:.12f} {z:.12f}"
                     for atom, (x, y, z) in zip(ATOMS, xyz, strict=True))
        (workdir / "point.gjf").write_text("\n".join(lines) + "\n\n")
        gdv, formchk = shutil.which("gdv"), shutil.which("formchk")
        if not gdv or not formchk:
            raise RuntimeError("gdv and formchk are required")
        subprocess.run((gdv, "point.gjf"), cwd=workdir, check=True, timeout=300,
                       stdout=subprocess.DEVNULL)
        log = (workdir / "point.log").read_text(errors="replace")
        if "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"G16 point failed: {workdir / 'point.log'}")
        subprocess.run((formchk, "point.chk", "point.fchk"), cwd=workdir,
                       check=True, timeout=30, stdout=subprocess.DEVNULL)
        data = read_gaussian_fchk(workdir / "point.fchk")
        if tuple(data.atomic_numbers) != (8, 8, 1, 1):
            raise ValueError("G16 reordered H2O2 atoms")
        observed = np.asarray(data.cartesian_coordinates_bohr) * BOHR_TO_ANGSTROM
        source, target = xyz - xyz.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - target)) > 2e-7:
            raise ValueError("G16 standard orientation cannot be mapped to input")
        transform = np.kron(np.eye(4), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        jacobian = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(12, 3).T
        return {
            "energy": float(data.total_energy_hartree),
            "gradient": gradient,
            "hessian": 0.5 * (hessian + hessian.T),
            "dipole_jacobian": rotation @ jacobian @ transform,
        }

    def evaluate(self, xyz_angstrom: np.ndarray) -> SimpleNamespace:
        point = self.point(xyz_angstrom)
        if self.reference_gradient is None:
            raise RuntimeError("reference gradient not set")
        return SimpleNamespace(
            gradient_hartree_per_bohr=point["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=point["hessian"],
            dipole_derivatives_au_per_bohr=point["dipole_jacobian"],
        )


def run(*, reference_only: bool = False) -> dict:
    previous = json.loads((ROOT / "comparison_single_mode.json").read_text())
    xyz = np.asarray(previous["optimized_geometry_angstrom"], dtype=float)
    reference = align_eckart(xyz / BOHR_TO_ANGSTROM, xyz / BOHR_TO_ANGSTROM)
    geometry_i, b, _ = h2o2_chart(xyz)
    backend = G16H2O2(reference)
    point0 = backend.point(backend.reference_xyz)
    action_cart = np.zeros((12, 12))
    for atom, partner in enumerate((1, 0, 3, 2)):
        action_cart[3 * atom:3 * atom + 3,
                    3 * partner:3 * partner + 3] = COMPONENT_ACTION
    source_hessian = np.asarray(point0["hessian"], dtype=float)
    point0["hessian"] = 0.5 * (
        source_hessian + action_cart.T @ source_hessian @ action_cart
    )
    point0["hessian"] = 0.5 * (point0["hessian"] + point0["hessian"].T)
    source_jacobian = np.asarray(point0["dipole_jacobian"], dtype=float)
    point0["dipole_jacobian"] = 0.5 * (
        source_jacobian + COMPONENT_ACTION.T @ source_jacobian @ action_cart
    )
    backend.reference_gradient = np.asarray(point0["gradient"]).copy()
    pilot = {
        "g16_energy_hartree": float(point0["energy"]),
        "pyscf_energy_hartree": previous["optimized_energy_hartree"],
        "energy_difference_hartree": float(point0["energy"] - previous["optimized_energy_hartree"]),
        "g16_gradient_max_hartree_per_bohr": float(np.max(abs(point0["gradient"]))),
        "g16_hessian_max_hartree_per_bohr2": float(np.max(abs(point0["hessian"]))),
        "g16_dipole_jacobian_max_au_per_bohr": float(np.max(abs(point0["dipole_jacobian"]))),
    }
    if reference_only:
        return pilot
    symmetric_evaluator = SymmetryStencilEvaluator(
        backend.evaluate, backend.reference_xyz, MASSES,
        (SimpleNamespace(rotation=COMPONENT_ACTION.T,
                         permutation=(2, 1, 4, 3)),),
        gradient_offset=backend.reference_gradient,
    )
    esalci = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=Z, masses_amu=MASSES, frozen_esalci_b=b,
        geometry_at_s=geometry_i, evaluator=symmetric_evaluator,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
        reference_symmetry_operations=((action_cart, COMPONENT_ACTION),),
        dipole_symmetry_operations=((CHART_ACTION, COMPONENT_ACTION),),
    )
    modes = cartesian_modes(point0["hessian"])

    def geometry_c(s: np.ndarray) -> np.ndarray:
        return align_eckart(reference + (modes @ s).reshape(4, 3), reference)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry_c, masses_amu=MASSES,
        evaluator=symmetric_evaluator, coordinate_count=6,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    gvpt2_c = solve_sonic_gvpt2(acquired_c.field, max_quanta=2,
                                max_states=30, resonance_policy="none")

    def tangent(chart, s):
        h = 1e-4
        return np.column_stack([
            ((chart(s + h * np.eye(6)[j]) - chart(s - h * np.eye(6)[j]))
             / (2 * h)).reshape(-1) for j in range(6)
        ])

    def dipole_jacobian_c(s):
        return (symmetric_evaluator(geometry_c(s) * BOHR_TO_ANGSTROM).dipole_derivatives_au_per_bohr
                @ tangent(geometry_c, s))

    displacement_i = np.asarray(
        esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"])
    displacement_c = np.asarray(
        acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])
    mode_action_i = np.linalg.solve(displacement_i, CHART_ACTION @ displacement_i)
    cart_modal = tangent(geometry_c, np.zeros(6)) @ displacement_c
    mode_action_c = np.linalg.lstsq(cart_modal, action_cart @ cart_modal, rcond=None)[0]
    action_c_residual = float(np.max(abs(action_cart @ cart_modal - cart_modal @ mode_action_c)))
    mode_action_c = np.diag(np.sign(np.diag(mode_action_c)))
    chart_action_c = displacement_c @ mode_action_c @ np.linalg.inv(displacement_c)
    dipole_c = acquire_modal_property_derivatives_from_gradients(
        symmetry_project_dipole_jacobian(
            dipole_jacobian_c, ((chart_action_c, COMPONENT_ACTION),), 6,
        ), displacement_c, component_count=3,
        step_dimensionless=STEP, single_mode_only=True,
    )
    spectrum_c = sonic_gvpt2_spectrum(gvpt2_c, field=acquired_c.field,
                                      dipole=dipole_c, transition_order="second")
    projected_i = project_sonic_property_derivatives(
        esalci.dipole_derivatives, mode_action_i, COMPONENT_ACTION)
    projected_c = project_sonic_property_derivatives(
        dipole_c, mode_action_c, COMPONENT_ACTION)
    spectrum_i_projected = sonic_gvpt2_spectrum(
        esalci.gvpt2, field=esalci.acquired.field, dipole=projected_i,
        transition_order="second")
    spectrum_c_projected = sonic_gvpt2_spectrum(
        gvpt2_c, field=acquired_c.field, dipole=projected_c,
        transition_order="second")
    harmonic_frequency_residual = float(np.max(abs(
        np.sort(esalci.gvpt2.frequencies_cm) - np.sort(gvpt2_c.frequencies_cm))))
    harmonic_ir_i = np.asarray(compact(
        esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives)["harmonic_ir_km_mol"])
    harmonic_ir_c = np.asarray(compact(
        gvpt2_c, spectrum_c, dipole_c)["harmonic_ir_km_mol"])
    harmonic_ir_residual = float(np.max(abs(harmonic_ir_i - harmonic_ir_c)))
    if harmonic_frequency_residual > 0.01 or harmonic_ir_residual > 1e-3:
        raise AssertionError("ESALC-I/ESALC-C harmonic frequency or IR identity failed")
    field_names = ("harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
                   "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm")
    np.savez_compressed(ROOT / "analytic_dipole_field.npz",
        **{f"{label}_{name}": np.asarray(getattr(field, name))
           for label, field in (("esalci", esalci.acquired.field), ("esalcc", acquired_c.field))
           for name in field_names},
        **{f"{label}_dipole_{name}": np.asarray(getattr(dipole, name))
           for label, dipole in (("esalci", esalci.dipole_derivatives),
                                 ("esalcc", dipole_c))
           for name in ("first", "second", "third")},
        esalci_displacement_per_q=displacement_i,
        esalcc_displacement_per_q=displacement_c)
    result = {
        "schema": "matrix.trinity.h2o2_analytic_dipole_control.v1",
        "method": "B3LYP/6-31G(d)", "backend": "G16.C02 (gdv executable)",
        "route": ROUTE, "step_dimensionless": STEP,
        "derivative_stencil": "origin and +/-0.16 on each single normal mode; analytic Hessian and dipole Jacobian",
        "reference": pilot,
        "harmonic_identity_residual_cm": harmonic_frequency_residual,
        "harmonic_ir_identity_residual_km_mol": harmonic_ir_residual,
        "esalci_raw": compact(esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives),
        "esalcc_raw": compact(gvpt2_c, spectrum_c, dipole_c),
        "esalci_projected": compact(esalci.gvpt2, spectrum_i_projected, projected_i),
        "esalcc_projected": compact(gvpt2_c, spectrum_c_projected, projected_c),
        "esalcc_symmetry_action_residual": action_c_residual,
        "new_g16_points": backend.new_points,
        "reused_g16_points": backend.cached_points,
        "distinct_g16_points": len(backend.memory),
    }
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(reference_only=os.environ.get("MATRIX_H2O2_REFERENCE_ONLY") == "1"),
                     indent=2))
