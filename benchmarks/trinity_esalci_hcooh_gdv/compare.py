"""Matched trans-HCOOH ESALC-I/ESALC-C GVPT2 and IR benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.coordinate_gauge import quadratic_chart_connection, transport_fermi_polyad
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, acquire_modal_property_derivatives_from_gradients,
)
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_single_mode_protocol


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reference/reference.fchk"
OUT = ROOT / "comparison.json"
ATOMS = ("H", "C", "O", "O", "H")
MASSES = np.array((1.00782503223, 12.0, 15.99491461957,
                   15.99491461957, 1.00782503223))
ROUTE = "#p B3LYP/6-31+G(d) Freq=NoRaman Int=UltraFine output=pickett"
N = 9


def align_eckart(xyz: np.ndarray, reference: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    target = reference - np.average(reference, axis=0, weights=MASSES)
    u, _, vt = np.linalg.svd((centered * MASSES[:, None]).T @ target)
    return centered @ u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip(unit(a) @ unit(b), -1.0, 1.0)))


def chart(reference_bohr: np.ndarray):
    reference = align_eckart(reference_bohr, reference_bohr)

    def primitive(xyz: np.ndarray) -> np.ndarray:
        hc, c, oc, oh, hh = xyz
        vc, vh, vch, voh = oc - c, oh - c, hc - c, hh - oh
        ex = unit(vc)
        ey = unit(vh - (vh @ ex) * ex)
        ez = np.cross(ex, ey)
        uch = unit(vch)
        phi_ch = np.arctan2(uch @ ez, uch @ ey)
        u = unit(c - oh)
        v0 = oc - oh
        v = unit(v0 - (v0 @ u) * u)
        w = np.cross(u, v)
        uoh = unit(voh)
        phi_oh = np.arctan2(uoh @ w, uoh @ v)
        return np.array((np.linalg.norm(vc), np.linalg.norm(vh),
                         np.linalg.norm(vch), np.linalg.norm(voh),
                         angle(vc, vh), angle(vc, vch), angle(c - oh, voh),
                         phi_ch, phi_oh))

    equilibrium = primitive(reference)
    ex = unit(reference[2] - reference[1])
    vh = reference[3] - reference[1]
    ey = unit(vh - (vh @ ex) * ex)
    ez = np.cross(ex, ey)

    def geometry(s: np.ndarray) -> np.ndarray:
        q = equilibrium + np.asarray(s, dtype=float)
        c = np.zeros(3)
        oc = q[0] * ex
        oh = q[1] * (np.cos(q[4]) * ex + np.sin(q[4]) * ey)
        hc = q[2] * (np.cos(q[5]) * ex + np.sin(q[5]) *
                      (np.cos(q[7]) * ey + np.sin(q[7]) * ez))
        u = unit(c - oh)
        v0 = oc - oh
        v = unit(v0 - (v0 @ u) * u)
        w = np.cross(u, v)
        hh = oh + q[3] * (np.cos(q[6]) * u + np.sin(q[6]) *
                           (np.cos(q[8]) * v + np.sin(q[8]) * w))
        return align_eckart(np.array((hc, c, oc, oh, hh)), reference)

    def coordinates(xyz: np.ndarray) -> np.ndarray:
        delta = primitive(xyz) - equilibrium
        delta[7:] = np.arctan2(np.sin(delta[7:]), np.cos(delta[7:]))
        return delta

    b = np.empty((N, 15))
    for k in range(15):
        delta = np.zeros((5, 3))
        delta.flat[k] = 1e-5
        b[:, k] = (coordinates(reference + delta)
                   - coordinates(reference - delta)) / 2e-5
    return geometry, b, equilibrium


class GDV:
    def __init__(self, reference_bohr: np.ndarray) -> None:
        self.reference_xyz = reference_bohr * BOHR_TO_ANGSTROM
        self.reference_gradient: np.ndarray | None = None
        self.cache_dir = ROOT / "point_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.memory: dict[str, dict] = {}
        self.new_points = 0
        self.cached_points = 0

    def point(self, xyz_angstrom: np.ndarray) -> dict:
        xyz = np.asarray(xyz_angstrom, dtype=float).reshape(5, 3)
        if np.max(abs(xyz - self.reference_xyz)) < 1e-10:
            xyz = self.reference_xyz
        key = hashlib.sha256(ROUTE.encode() + np.ascontiguousarray(xyz).tobytes()).hexdigest()
        if key in self.memory:
            return self.memory[key]
        path = self.cache_dir / f"{key}.npz"
        if path.exists():
            with np.load(path) as saved:
                if np.max(abs(saved["xyz"] - xyz)) > 1e-12:
                    raise ValueError("HCOOH point-cache geometry collision")
                record = {name: saved[name] for name in
                          ("energy", "gradient", "hessian", "dipole_jacobian")}
            record["energy"] = float(record["energy"])
            self.cached_points += 1
        else:
            record = self._run_point(xyz, key)
            with (self.cache_dir / f"{key}.tmp").open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, **record)
            (self.cache_dir / f"{key}.tmp").replace(path)
            self.new_points += 1
            print(f"HCOOH GDV point {self.new_points} saved", flush=True)
        self.memory[key] = record
        return record

    def _run_point(self, xyz: np.ndarray, key: str) -> dict:
        workdir = ROOT / "work" / key
        workdir.mkdir(parents=True, exist_ok=True)
        lines = ["%chk=point.chk", "%nprocshared=2", "%mem=2GB", ROUTE,
                 "", "trans-HCOOH ESALC point", "", "0 1"]
        lines.extend(f"{atom} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}"
                     for atom, r in zip(ATOMS, xyz, strict=True))
        (workdir / "point.gjf").write_text("\n".join(lines) + "\n\n")
        gdv, formchk = shutil.which("gdv"), shutil.which("formchk")
        if not gdv or not formchk:
            raise RuntimeError("GDV and formchk are required")
        subprocess.run((gdv, "point.gjf"), cwd=workdir, check=True, timeout=300,
                       stdout=subprocess.DEVNULL)
        log = (workdir / "point.log").read_text(errors="replace")
        if "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"GDV failed: {workdir / 'point.log'}")
        subprocess.run((formchk, "point.chk", "point.fchk"), cwd=workdir,
                       check=True, timeout=30, stdout=subprocess.DEVNULL)
        data = read_gaussian_fchk(workdir / "point.fchk")
        if tuple(data.atomic_numbers) != (1, 6, 8, 8, 1):
            raise ValueError("GDV reordered HCOOH atoms")
        observed = np.asarray(data.cartesian_coordinates_bohr).reshape(5, 3) * BOHR_TO_ANGSTROM
        source, target = xyz - xyz.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - target)) > 2e-7:
            raise ValueError("GDV orientation could not be mapped")
        transform = np.kron(np.eye(5), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        dipole = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(15, 3).T
        return {
            "energy": float(data.total_energy_hartree),
            "gradient": gradient,
            "hessian": 0.5 * (hessian + hessian.T),
            "dipole_jacobian": rotation @ dipole @ transform,
        }

    def evaluate(self, xyz_angstrom: np.ndarray) -> SimpleNamespace:
        point = self.point(xyz_angstrom)
        if self.reference_gradient is None:
            raise RuntimeError("reference gradient not frozen")
        return SimpleNamespace(
            gradient_hartree_per_bohr=point["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=point["hessian"],
            dipole_derivatives_au_per_bohr=point["dipole_jacobian"],
        )


def compact(result, spectrum, dipole) -> dict:
    harmonic_ir = 0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm) * (
        np.sum(np.asarray(dipole.first) ** 2, axis=0))
    return {
        "harmonic_cm": np.asarray(result.frequencies_cm).tolist(),
        "harmonic_ir_km_mol": harmonic_ir.tolist(),
        "fundamentals_cm": np.asarray(result.fundamentals_cm).tolist(),
        "fundamental_ir_km_mol": np.asarray(spectrum.ir_intensities_km_mol[1:N+1]).tolist(),
        "zero_point_cm": float(result.zero_point_cm),
        "resonances": result.resonances,
    }


def run() -> dict:
    data = read_gaussian_fchk(SOURCE)
    reference = align_eckart(np.asarray(data.cartesian_coordinates_bohr).reshape(5, 3),
                             np.asarray(data.cartesian_coordinates_bohr).reshape(5, 3))
    geometry, b, internals = chart(reference)
    closure = float(np.max(abs(geometry(np.zeros(N)) - reference)))
    if closure > 1e-7:
        raise ValueError(f"HCOOH chart closure failure: {closure}")
    backend = GDV(reference)
    reference_point = backend.point(backend.reference_xyz)
    backend.reference_gradient = np.asarray(reference_point["gradient"]).copy()
    hessian0 = np.asarray(reference_point["hessian"])
    step = 0.16
    esalci = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=np.array((1, 6, 8, 8, 1)), masses_amu=MASSES,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=backend.evaluate,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        max_quanta=3, max_states=300, resonance_policy="fermi_auto",
    )
    mass = np.repeat(MASSES, 3)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian0 / np.sqrt(np.outer(mass, mass)))
    if np.any(eigenvalues[-N:] <= 0):
        raise ValueError("HCOOH reference has a nonpositive vibrational mode")
    modes = eigenvectors[:, -N:] / np.sqrt(mass[:, None])

    def cart_geometry(s):
        return align_eckart(reference + (modes @ s).reshape(5, 3), reference)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=MASSES,
        evaluator=backend.evaluate, coordinate_count=N,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    gvpt2_c = solve_sonic_gvpt2(
        acquired_c.field, max_quanta=3, max_states=300, resonance_policy="fermi_auto",
    )
    harmonic_difference = float(np.max(abs(
        np.sort(esalci.gvpt2.frequencies_cm) - np.sort(gvpt2_c.frequencies_cm))))
    if harmonic_difference > 0.01:
        raise ValueError(f"HCOOH harmonic identity failed: {harmonic_difference:.6f} cm-1")

    def cart_dipole_jacobian(s):
        point = backend.point(cart_geometry(s) * BOHR_TO_ANGSTROM)
        tangent = np.column_stack([
            ((cart_geometry(s + 1e-4 * np.eye(N)[j])
              - cart_geometry(s - 1e-4 * np.eye(N)[j])) / 2e-4).reshape(-1)
            for j in range(N)
        ])
        return np.asarray(point["dipole_jacobian"]) @ tangent

    transform = np.asarray(acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])
    dipole_c = acquire_modal_property_derivatives_from_gradients(
        cart_dipole_jacobian, transform, component_count=3,
        step_dimensionless=step, single_mode_only=True,
    )
    spectrum_c = sonic_gvpt2_spectrum(
        gvpt2_c, dipole=dipole_c, field=acquired_c.field,
        transition_order="second",
    )
    native_polyad = next(block for block in esalci.gvpt2.blocks if 5 in block["indices"])
    members = set(native_polyad["indices"])
    accepted_pairs = tuple(
        (int(item["i"]), int(item["j"]))
        for item in esalci.gvpt2.resonances
        if item["decision"] == "accepted"
        and item["i"] in members and item["j"] in members
    )
    connection = quadratic_chart_connection(
        native_geometry_at_s=geometry, reference_geometry_at_s=cart_geometry,
        native_displacement_per_q=np.asarray(
            esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]),
        reference_displacement_per_q=transform, masses_amu=MASSES,
    )
    transported = transport_fermi_polyad(
        esalci.acquired.field, connection, pairs=accepted_pairs,
        max_quanta=3, max_states=300,
    )
    reference_polyad = next(block for block in gvpt2_c.blocks if 5 in block["indices"])
    transported_residual = float(np.max(abs(
        transported.eigenvalues_cm - np.asarray(reference_polyad["eigenvalues_cm"]))))
    payload = {
        "schema": "matrix.trinity.hcooh_esalc_i_c_comparison.v1",
        "method": "B3LYP/6-31+G(d)",
        "backend": "GDV (G16.C02-compatible output)",
        "source_geometry": str(SOURCE),
        "reference_energy_hartree": float(reference_point["energy"]),
        "reference_gradient_max_hartree_per_bohr": float(np.max(abs(backend.reference_gradient))),
        "reference_gradient_policy": "subtract frozen reference gradient from displaced gradients",
        "reference_internals_bohr_rad": internals.tolist(),
        "stencil_step_dimensionless": step,
        "stencil_policy": "one-mode plus/minus Hessians and analytic dipole Jacobians",
        "esalci": compact(esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives),
        "esalcc": compact(gvpt2_c, spectrum_c, dipole_c),
        "harmonic_identity_residual_cm": harmonic_difference,
        "maximum_fundamental_difference_cm": float(np.max(abs(
            esalci.gvpt2.fundamentals_cm - gvpt2_c.fundamentals_cm))),
        "mode_5_fermi_polyad": {
            "native_indices": list(native_polyad["indices"]),
            "cartesian_indices": list(reference_polyad["indices"]),
            "accepted_pairs": accepted_pairs,
            "native_eigenvalues_cm": np.asarray(native_polyad["eigenvalues_cm"]).tolist(),
            "cartesian_eigenvalues_cm": np.asarray(reference_polyad["eigenvalues_cm"]).tolist(),
            "transported_eigenvalues_cm": transported.eigenvalues_cm.tolist(),
            "transported_vs_cartesian_max_residual_cm": transported_residual,
            "coupling_transport_cm": transported.pair_couplings_cm,
        },
        "new_gdv_points": backend.new_points,
        "reused_gdv_points": backend.cached_points,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "harmonic_identity_residual_cm": result["harmonic_identity_residual_cm"],
        "maximum_fundamental_difference_cm": result["maximum_fundamental_difference_cm"],
        "fermi_polyad_transport_residual_cm": result["mode_5_fermi_polyad"]["transported_vs_cartesian_max_residual_cm"],
        "new_gdv_points": result["new_gdv_points"],
        "reused_gdv_points": result["reused_gdv_points"],
    }, indent=2))
