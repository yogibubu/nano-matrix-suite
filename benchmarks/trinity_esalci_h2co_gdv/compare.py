"""Matched GDV B3LYP H2CO GVPT2/IR comparison with persistent QM points."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.coordinate_gauge import (
    quadratic_chart_connection, transport_fermi_polyad,
    transport_sonic_field_second_order, transport_sonic_property_second_order,
)
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.keymaker_esalci_gvpt2 import run_esalci_gvpt2_single_mode_protocol
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, acquire_modal_property_derivatives_from_gradients,
)


ATOMS = ("O", "C", "H", "H")
MASSES = np.array((15.99491461957, 12.0, 1.00782503223, 1.00782503223))
ROUTE = "#p B3LYP/6-31G(d) Freq=NoRaman Int=UltraFine output=pickett"
ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get(
    "MATRIX_H2CO_REFERENCE_FCHK",
    Path.home() / "Documents/git/software/centrifuga/gaussian/h2co.fchk",
))
OUT = ROOT / "comparison.json"
FIELD_OUT = ROOT / "field_diagnostic.npz"


def _json_default(value: object) -> object:
    if isinstance(value, complex):
        if abs(value.imag) < 1e-10:
            return float(value.real)
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def align_eckart(xyz: np.ndarray, reference: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    target = reference - np.average(reference, axis=0, weights=MASSES)
    u, _, vt = np.linalg.svd((centered * MASSES[:, None]).T @ target)
    return centered @ u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt


class GDVH2CO:
    def __init__(self, reference_xyz_bohr: np.ndarray) -> None:
        self.reference_xyz = np.asarray(reference_xyz_bohr) * BOHR_TO_ANGSTROM
        self.reference_gradient: np.ndarray | None = None
        self.cache_dir = ROOT / "point_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.memory: dict[str, dict[str, np.ndarray | float]] = {}
        self.new_points = 0
        self.cached_points = 0

    def point(self, xyz_angstrom: np.ndarray) -> dict[str, np.ndarray | float]:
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
                    raise ValueError("GDV point-cache geometry collision")
                record = {name: saved[name] for name in ("energy", "gradient", "hessian", "dipole_jacobian")}
            record["energy"] = float(record["energy"])
            self.cached_points += 1
        else:
            record = self._run_point(xyz, key)
            temporary = self.cache_dir / f"{key}.tmp"
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, **record)
            temporary.replace(path)
            self.new_points += 1
            if self.new_points % 20 == 0:
                print(f"GDV H2CO: {self.new_points} new points saved", flush=True)
        self.memory[key] = record
        return record

    def _run_point(self, xyz: np.ndarray, key: str) -> dict[str, np.ndarray | float]:
        if os.environ.get("MATRIX_H2CO_CACHE_ONLY") == "1":
            raise RuntimeError(f"H2CO point {key} is absent from the saved cache")
        workdir = Path(os.environ.get("MATRIX_H2CO_GDV_WORKDIR", "/tmp/matrix-h2co-gdv-points")) / key
        workdir.mkdir(parents=True, exist_ok=True)
        gjf = workdir / "point.gjf"
        lines = ["%chk=point.chk", "%nprocshared=2", "%mem=2GB", ROUTE, "",
                 "H2CO matched ESALC point", "", "0 1"]
        lines.extend(
            f"{atom} {position[0]:.12f} {position[1]:.12f} {position[2]:.12f}"
            for atom, position in zip(ATOMS, xyz, strict=True)
        )
        gjf.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
        gdv = shutil.which("gdv")
        formchk = shutil.which("formchk")
        if not gdv or not formchk:
            raise RuntimeError("GDV and formchk must be available for this benchmark")
        subprocess.run((gdv, "point.gjf"), cwd=workdir, check=True, timeout=300,
                       stdout=subprocess.DEVNULL)
        log = (workdir / "point.log").read_text(encoding="utf-8", errors="replace")
        if "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"GDV H2CO point failed: {workdir / 'point.log'}")
        subprocess.run((formchk, "point.chk", "point.fchk"), cwd=workdir,
                       check=True, timeout=30, stdout=subprocess.DEVNULL)
        data = read_gaussian_fchk(workdir / "point.fchk")
        if tuple(data.atomic_numbers) != (8, 6, 1, 1):
            raise ValueError("GDV reordered H2CO atoms")
        observed = np.asarray(data.cartesian_coordinates_bohr) * BOHR_TO_ANGSTROM
        source = xyz - xyz.mean(axis=0)
        target = observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - target)) > 2e-7:
            raise ValueError("GDV standard orientation could not be mapped to input geometry")
        transform = np.kron(np.eye(4), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        dipole = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(12, 3).T
        dipole_jacobian = rotation @ dipole @ transform
        return {
            "energy": float(data.total_energy_hartree),
            "gradient": gradient,
            "hessian": 0.5 * (hessian + hessian.T),
            "dipole_jacobian": dipole_jacobian,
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


def h2co_chart(reference_bohr: np.ndarray):
    reference = align_eckart(reference_bohr, reference_bohr)

    def primitive(xyz: np.ndarray) -> np.ndarray:
        oc = xyz[1] - xyz[0]
        roo = np.linalg.norm(oc)
        ex = oc / roo
        ch1, ch2 = xyz[2] - xyz[1], xyz[3] - xyz[1]
        r1, r2 = np.linalg.norm(ch1), np.linalg.norm(ch2)
        t1 = np.arccos(np.clip(ch1 @ ex / r1, -1, 1))
        t2 = np.arccos(np.clip(ch2 @ ex / r2, -1, 1))
        ey = ch1 - (ch1 @ ex) * ex
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        transverse = ch2 - (ch2 @ ex) * ex
        phi = np.arctan2(transverse @ ez, transverse @ ey)
        return np.array((roo, r1, r2, t1, t2, phi))

    equilibrium = primitive(reference)
    ex = (reference[1] - reference[0]) / equilibrium[0]
    ey = reference[2] - reference[1]
    ey -= (ey @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)

    def geometry(s: np.ndarray) -> np.ndarray:
        q = np.asarray(s, dtype=float)
        roc = equilibrium[0] + q[0]
        r1 = equilibrium[1] + (q[1] + q[2]) / np.sqrt(2)
        r2 = equilibrium[2] + (q[1] - q[2]) / np.sqrt(2)
        t1 = equilibrium[3] + (q[3] + q[4]) / np.sqrt(2)
        t2 = equilibrium[4] + (q[3] - q[4]) / np.sqrt(2)
        phi = equilibrium[5] + q[5]
        oxygen, carbon = -0.5 * roc * ex, 0.5 * roc * ex
        h1 = carbon + r1 * (np.cos(t1) * ex + np.sin(t1) * ey)
        h2 = carbon + r2 * (np.cos(t2) * ex
                            + np.sin(t2) * (np.cos(phi) * ey + np.sin(phi) * ez))
        return align_eckart(np.array((oxygen, carbon, h1, h2)), reference)

    def coordinates(xyz: np.ndarray) -> np.ndarray:
        delta = primitive(xyz) - equilibrium
        delta[5] = np.arctan2(np.sin(delta[5]), np.cos(delta[5]))
        return np.array((delta[0], (delta[1] + delta[2]) / np.sqrt(2),
                         (delta[1] - delta[2]) / np.sqrt(2),
                         (delta[3] + delta[4]) / np.sqrt(2),
                         (delta[3] - delta[4]) / np.sqrt(2), delta[5]))

    b = np.empty((6, 12))
    for k in range(12):
        delta = np.zeros((4, 3))
        delta.flat[k] = 1e-5
        b[:, k] = (coordinates(reference + delta) - coordinates(reference - delta)) / 2e-5
    return geometry, b


def compact(result, spectrum, dipole):
    harmonic_ir = 0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm) * (
        np.sum(np.asarray(dipole.first) ** 2, axis=0)
    )
    return {
        "harmonic_cm": np.asarray(result.frequencies_cm).tolist(),
        "harmonic_ir_km_mol": harmonic_ir.tolist(),
        "fundamentals_cm": np.asarray(result.fundamentals_cm).tolist(),
        "state_index_1_to_6_transition_cm": np.asarray(spectrum.transition_energies_cm[1:7]).tolist(),
        "fundamental_ir_km_mol": np.asarray(spectrum.ir_intensities_km_mol[1:7]).tolist(),
        "fundamental_moment_orders_au": np.asarray(spectrum.dipole_moment_orders_au[:, 1:7]).tolist(),
        "zero_point_cm": float(result.zero_point_cm),
        "resonances": result.resonances,
        "sixth_mode_deperturbed_cm": float(result.deperturbed_cm[6]),
        "sixth_mode_polyad": [
            {
                "indices": list(block["indices"]),
                "eigenvalues_cm": np.asarray(block["eigenvalues_cm"]).tolist(),
                "sixth_mode_weights": (
                    np.asarray(block["eigenvectors"])[list(block["indices"]).index(6)] ** 2
                ).tolist(),
                "root_ir_km_mol": np.asarray(spectrum.ir_intensities_km_mol)[
                    list(block["indices"])
                ].tolist(),
            }
            for block in result.blocks if 6 in block["indices"]
        ],
    }


def run() -> dict:
    data = read_gaussian_fchk(SOURCE)
    reference = align_eckart(data.cartesian_coordinates_bohr, data.cartesian_coordinates_bohr)
    backend = GDVH2CO(reference)
    reference_point = backend.point(backend.reference_xyz)
    backend.reference_gradient = np.asarray(reference_point["gradient"]).copy()
    hessian0 = np.asarray(reference_point["hessian"])
    geometry, b = h2co_chart(reference)
    if np.max(abs(geometry(np.zeros(6)) - reference)) > 1e-7:
        raise ValueError("H2CO ESALC-I chart does not close at the reference")
    step = float(os.environ.get("MATRIX_H2CO_STEP", "0.16"))
    esalci = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=np.array((8, 6, 1, 1)), masses_amu=MASSES,
        frozen_esalci_b=b, geometry_at_s=geometry, evaluator=backend.evaluate,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        max_quanta=4, max_states=300, resonance_policy="fermi_auto",
    )
    mass = np.repeat(MASSES, 3)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian0 / np.sqrt(np.outer(mass, mass)))
    if np.any(eigenvalues[-6:] <= 0):
        raise ValueError("H2CO reference is not a minimum")
    modes = eigenvectors[:, -6:] / np.sqrt(mass[:, None])

    def cart_geometry(s):
        return align_eckart(reference + (modes @ s).reshape(4, 3), reference)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=MASSES,
        evaluator=backend.evaluate, coordinate_count=6,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    gvpt2_c = solve_sonic_gvpt2(
        acquired_c.field, max_quanta=4, max_states=300, resonance_policy="fermi_auto",
    )
    harmonic_difference = float(np.max(abs(
        np.sort(esalci.gvpt2.frequencies_cm) - np.sort(gvpt2_c.frequencies_cm)
    )))
    if harmonic_difference > 0.01:
        raise ValueError(f"H2CO harmonic identity failed by {harmonic_difference:.6f} cm-1")

    def cart_dipole_jacobian(s):
        xyz = cart_geometry(s)
        point = backend.point(xyz * BOHR_TO_ANGSTROM)
        tangent = np.empty((12, 6))
        for j in range(6):
            delta = np.zeros(6)
            delta[j] = 1e-4
            tangent[:, j] = ((cart_geometry(s + delta) - cart_geometry(s - delta))
                             / 2e-4).reshape(-1)
        return np.asarray(point["dipole_jacobian"]) @ tangent

    transform = np.asarray(acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])
    dipole_c = acquire_modal_property_derivatives_from_gradients(
        cart_dipole_jacobian, transform, component_count=3,
        step_dimensionless=step,
        single_mode_only=True,
    )
    spectrum_c = sonic_gvpt2_spectrum(
        gvpt2_c, dipole=dipole_c, field=acquired_c.field,
        transition_order="second",
    )
    native_polyad = next(block for block in esalci.gvpt2.blocks if 6 in block["indices"])
    members = set(native_polyad["indices"])
    accepted = [
        item for item in esalci.gvpt2.resonances
        if item["decision"] == "accepted"
        and item["i"] in members and item["j"] in members
    ]
    if any(item["kind"] != "1-2" for item in accepted):
        raise ValueError("H2CO mode-6 polyad includes non-Fermi interactions")
    connection = quadratic_chart_connection(
        native_geometry_at_s=geometry, reference_geometry_at_s=cart_geometry,
        native_displacement_per_q=np.asarray(
            esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]
        ),
        reference_displacement_per_q=transform,
        masses_amu=MASSES,
        include_cubic=True,
    )
    transported = transport_fermi_polyad(
        esalci.acquired.field, connection,
        pairs=tuple((int(item["i"]), int(item["j"])) for item in accepted),
        max_quanta=4, max_states=300,
    )
    reference_polyad = next(block for block in gvpt2_c.blocks if 6 in block["indices"])
    if tuple(reference_polyad["indices"]) != transported.indices:
        raise ValueError("H2CO Fermi polyad membership differs between charts")
    transported_residual = float(np.max(abs(
        transported.eigenvalues_cm - np.asarray(reference_polyad["eigenvalues_cm"])
    )))
    native_transform = np.asarray(
        esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]
    )

    def native_dipole_jacobian(s):
        xyz = geometry(s)
        point = backend.point(xyz * BOHR_TO_ANGSTROM)
        tangent = np.column_stack([
            ((geometry(s + 1e-4 * np.eye(6)[j])
              - geometry(s - 1e-4 * np.eye(6)[j])) / 2e-4).reshape(-1)
            for j in range(6)
        ])
        return np.asarray(point["dipole_jacobian"]) @ tangent

    native_full_dipole = acquire_modal_property_derivatives_from_gradients(
        native_dipole_jacobian, native_transform, component_count=3,
        step_dimensionless=step, single_mode_only=False,
    )
    reference_full_dipole = acquire_modal_property_derivatives_from_gradients(
        cart_dipole_jacobian, transform, component_count=3,
        step_dimensionless=step, single_mode_only=False,
    )
    transported_full_dipole = transport_sonic_property_second_order(
        native_full_dipole, connection,
    )
    transported_field = transport_sonic_field_second_order(
        esalci.acquired.field, connection,
    )
    transported_result = solve_sonic_gvpt2(
        transported_field, max_quanta=4, max_states=300,
        resonance_policy="fermi_auto",
    )
    property_residuals = {
        name: float(np.max(abs(getattr(transported_full_dipole, name)
                               - getattr(reference_full_dipole, name))))
        for name in ("first", "second", "third")
    }
    full_native_spectrum = sonic_gvpt2_spectrum(
        esalci.gvpt2, dipole=native_full_dipole, field=esalci.acquired.field,
        transition_order="second",
    )
    full_reference_spectrum = sonic_gvpt2_spectrum(
        gvpt2_c, dipole=reference_full_dipole, field=acquired_c.field,
        transition_order="second",
    )
    transported_property_spectrum = sonic_gvpt2_spectrum(
        gvpt2_c, dipole=transported_full_dipole, field=acquired_c.field,
        transition_order="second",
    )
    full_transport_spectrum = sonic_gvpt2_spectrum(
        transported_result, dipole=transported_full_dipole,
        field=transported_field, transition_order="second",
    )
    native_ir = np.asarray(esalci.spectrum.ir_intensities_km_mol)[
        list(transported.indices)
    ]
    reference_ir = np.asarray(spectrum_c.ir_intensities_km_mol)[
        list(reference_polyad["indices"])
    ]
    native_root_moments = np.asarray(esalci.spectrum.dipole_moments_au)[
        list(transported.indices)
    ]
    native_basis_moments = np.asarray(native_polyad["eigenvectors"]) @ native_root_moments
    generator = np.zeros((len(transported.indices),) * 2)
    for left, right, _native, _canonical, amplitude in transported.pair_couplings_cm:
        row = transported.indices.index(int(left))
        column = transported.indices.index(int(right))
        generator[row, column] = amplitude
        generator[column, row] = -amplitude
    gauge_basis_moments = expm(generator) @ native_basis_moments
    gauge_root_moments = transported.eigenvectors.T @ gauge_basis_moments
    gauge_ir = (
        IR_TRANSITION_FACTOR * transported.eigenvalues_cm
        * np.sum(np.abs(gauge_root_moments) ** 2, axis=1)
    )
    field_names = (
        "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
        "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
    )
    np.savez_compressed(
        FIELD_OUT,
        **{
            f"{chart}_{name}": np.asarray(getattr(field, name))
            for chart, field in (("esalci", esalci.acquired.field),
                                 ("esalcc", acquired_c.field))
            for name in field_names
        },
        **{
            f"esalci_dipole_{name}": np.asarray(getattr(esalci.dipole_derivatives, name))
            for name in ("first", "second", "third")
        },
        esalci_modal_cartesian=np.column_stack([
            ((geometry(1e-4 * np.eye(6)[j]) - geometry(-1e-4 * np.eye(6)[j]))
             / 2e-4).reshape(-1)
            for j in range(6)
        ]) @ np.asarray(esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]),
        esalcc_modal_cartesian=np.column_stack([
            ((cart_geometry(1e-4 * np.eye(6)[j]) - cart_geometry(-1e-4 * np.eye(6)[j]))
             / 2e-4).reshape(-1)
            for j in range(6)
        ]) @ transform,
    )
    def maximum_cartesian_shift_angstrom(chart, modal_transform):
        return [
            float(max(
                np.max(abs(chart(step * modal_transform[:, mode]) - reference)),
                np.max(abs(chart(-step * modal_transform[:, mode]) - reference)),
            ) * BOHR_TO_ANGSTROM)
            for mode in range(6)
        ]

    payload = {
        "schema": "matrix.trinity.h2co_gdv_esalc_i_c_comparison.v1",
        "keymaker_protocol_id": "trinity-esalci-gvpt2-ir-single-mode.v2",
        "method": "GDV B3LYP/6-31G(d)",
        "route": ROUTE,
        "source_geometry_fchk": str(SOURCE),
        "reference_geometry_angstrom": backend.reference_xyz.tolist(),
        "reference_gradient_max_hartree_per_bohr": float(np.max(abs(backend.reference_gradient))),
        "reference_gradient_policy": "subtract one frozen Cartesian reference gradient at all displaced points",
        "dipole_derivative_source": "GDV analytic Cartesian dipole Jacobian at each point",
        "derivative_stencil_policy": "single normal mode only for Hessian, metric and dipole Jacobian differences",
        "stencil_step_dimensionless": step,
        "quartic_hessian_stencil": (
            f"reference and plus/minus {step:g} along each single dimensionless normal mode; "
            "no pair-mode Hessian differences"
        ),
        "single_mode_max_cartesian_shift_angstrom": {
            "esalci": maximum_cartesian_shift_angstrom(
                geometry, np.asarray(esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"])
            ),
            "esalcc": maximum_cartesian_shift_angstrom(cart_geometry, transform),
        },
        "esalci": compact(esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives),
        "esalcc": compact(gvpt2_c, spectrum_c, dipole_c),
        "esalci_acquisition": esalci.acquired.acquisition,
        "esalcc_acquisition": acquired_c.acquisition,
        "fermi_gauge_connection": connection.second.tolist(),
        "fermi_gauge_mode_signs": connection.reference_mode_signs.tolist(),
        "full_transition_operator_diagnostic": {
            "derivative_max_abs_residual_au": property_residuals,
            "native_full_dipole_ir_km_mol": np.asarray(
                full_native_spectrum.ir_intensities_km_mol
            )[list(transported.indices)].tolist(),
            "reference_full_dipole_ir_km_mol": np.asarray(
                full_reference_spectrum.ir_intensities_km_mol
            )[list(transported.indices)].tolist(),
            "transported_full_dipole_on_reference_field_ir_km_mol": np.asarray(
                transported_property_spectrum.ir_intensities_km_mol
            )[list(transported.indices)].tolist(),
            "fully_transported_ir_km_mol": np.asarray(
                full_transport_spectrum.ir_intensities_km_mol
            )[list(transported.indices)].tolist(),
            "fully_transported_roots_cm": np.asarray(
                full_transport_spectrum.transition_energies_cm
            )[list(transported.indices)].tolist(),
            "fully_transported_max_abs_ir_residual_km_mol": float(np.max(abs(
                full_transport_spectrum.ir_intensities_km_mol
                - full_reference_spectrum.ir_intensities_km_mol
            ))),
            "fully_transported_fermi_max_abs_ir_residual_km_mol": float(np.max(abs(
                full_transport_spectrum.ir_intensities_km_mol[
                    list(transported.indices)]
                - full_reference_spectrum.ir_intensities_km_mol[
                    list(transported.indices)]
            ))),
            "field_max_abs_residual": {
                name: float(np.max(abs(getattr(transported_field, name)
                                       - getattr(acquired_c.field, name))))
                for name in ("cubic_sonic", "quartic_sonic",
                             "metric_first_sonic", "metric_second_sonic")
            },
            "max_abs_ir_residual_km_mol": float(np.max(abs(
                transported_property_spectrum.ir_intensities_km_mol
                - full_reference_spectrum.ir_intensities_km_mol
            ))),
        },
        "fermi_gauge_polyad": {
            "indices": transported.indices,
            "native_coupling_to_canonical_coupling_cm": transported.pair_couplings_cm,
            "canonical_esalci_eigenvalues_cm": transported.eigenvalues_cm.tolist(),
            "esalcc_eigenvalues_cm": np.asarray(reference_polyad["eigenvalues_cm"]).tolist(),
            "maximum_residual_cm": transported_residual,
            "native_esalci_ir_km_mol": native_ir.tolist(),
            "within_polyad_gauge_ir_km_mol": gauge_ir.tolist(),
            "esalcc_ir_km_mol": reference_ir.tolist(),
            "maximum_native_ir_difference_km_mol": float(np.max(np.abs(
                native_ir - reference_ir
            ))),
            "maximum_within_polyad_gauge_ir_difference_km_mol": float(
                np.max(np.abs(gauge_ir - reference_ir))
            ),
        },
        "harmonic_identity_residual_cm": harmonic_difference,
        "new_gdv_points": backend.new_points,
        "reused_gdv_points": backend.cached_points,
        "cached_gdv_points_total": len(backend.memory),
    }
    payload["absolute_fundamental_difference_cm"] = np.abs(
        esalci.gvpt2.fundamentals_cm - gvpt2_c.fundamentals_cm
    ).tolist()
    resonant_modes = {index for index in native_polyad["indices"] if 1 <= index <= 6}
    payload["nonresonant_max_abs_fundamental_difference_cm"] = max(
        payload["absolute_fundamental_difference_cm"][index - 1]
        for index in range(1, 7) if index not in resonant_modes
    )
    payload["fermi_polyad_max_abs_root_difference_after_gauge_transport_cm"] = (
        transported_residual
    )
    payload["absolute_ir_difference_km_mol"] = np.abs(
        esalci.spectrum.ir_intensities_km_mol[1:7]
        - spectrum_c.ir_intensities_km_mol[1:7]
    ).tolist()
    OUT.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=_json_default))
