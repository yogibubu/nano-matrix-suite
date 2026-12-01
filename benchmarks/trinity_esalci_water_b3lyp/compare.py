"""B3LYP/6-31G* H2O: Eckart Cartesian and ESALC-I GVPT2/IR comparison."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib
from scipy.optimize import minimize

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_core import load_keymaker_protocol_library
from matrix_trinity import run_esalci_gvpt2_protocol, solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import (
    acquire_sonic_vpt2_from_cartesian_evaluator,
    acquire_sonic_vpt2_from_hessians,
)
from matrix_trinity.keymaker_esalci_gvpt2 import dipole_derivatives_from_values
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


ATOMS = ("O", "H", "H")
MASSES = np.array((15.99491461957, 1.00782503223, 1.00782503223))
SOURCE = Path(__file__).resolve().parents[2] / "validation/references/h2o.xyz"
OUT = Path(__file__).with_name("comparison.json")


def _read_water() -> np.ndarray:
    return np.array([[float(x) for x in line.split()[1:4]]
                     for line in SOURCE.read_text().splitlines()[2:5]])


class B3LYPWater:
    def __init__(self) -> None:
        lib.num_threads(1)
        self.records: dict[bytes, dict[str, np.ndarray | float]] = {}
        self.hessian_count = 0
        self.scf_count = 0
        self.guess = None
        self.reference_xyz: np.ndarray | None = None
        self.reference_gradient: np.ndarray | None = None

    def point(self, xyz_angstrom: np.ndarray, *, hessian: bool = False) -> dict:
        xyz = np.asarray(xyz_angstrom, dtype=float)
        if (self.reference_xyz is not None
                and np.max(abs(xyz - self.reference_xyz)) < 1e-10):
            xyz = self.reference_xyz
        key = np.ascontiguousarray(xyz).tobytes()
        record = self.records.get(key)
        if record is not None and (not hessian or "hessian" in record):
            return record
        mol = gto.M(atom=list(zip(ATOMS, xyz, strict=True)), basis="6-31g*",
                    unit="Angstrom", verbose=0)
        mf = dft.RKS(mol)
        mf.xc = "B3LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-10
        mf.max_cycle = 100
        energy = mf.kernel(dm0=self.guess)
        if not mf.converged:
            raise RuntimeError("water B3LYP SCF did not converge")
        self.guess = mf.make_rdm1()
        self.scf_count += 1
        record = {
            "energy": float(energy),
            "gradient": np.asarray(mf.nuc_grad_method().kernel()).reshape(-1),
            "dipole": np.asarray(mf.dip_moment(unit="AU", verbose=0)),
        }
        if hessian:
            raw = np.asarray(mf.Hessian().kernel(), dtype=float)
            matrix = raw.transpose(0, 2, 1, 3).reshape(9, 9)
            record["hessian"] = 0.5 * (matrix + matrix.T)
            self.hessian_count += 1
        self.records[key] = record
        return record

    def evaluate(self, xyz_angstrom: np.ndarray):
        from types import SimpleNamespace

        item = self.point(xyz_angstrom, hessian=True)
        if self.reference_gradient is None:
            raise RuntimeError("stationary-reference gradient has not been frozen")
        return SimpleNamespace(
            gradient_hartree_per_bohr=item["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=item["hessian"],
        )

    def dipole(self, xyz_bohr: np.ndarray) -> np.ndarray:
        return self.point(xyz_bohr * BOHR_TO_ANGSTROM)["dipole"]


def _align_eckart(xyz: np.ndarray, reference: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    target = reference - np.average(reference, axis=0, weights=MASSES)
    u, _, vt = np.linalg.svd((centered * MASSES[:, None]).T @ target)
    diagonal = np.diag((1.0, 1.0, np.linalg.det(u @ vt)))
    return centered @ u @ diagonal @ vt


def _water_chart(reference_angstrom: np.ndarray):
    reference = reference_angstrom / BOHR_TO_ANGSTROM
    reference = _align_eckart(reference, reference)
    bonds = reference[1:] - reference[0]
    lengths = np.linalg.norm(bonds, axis=1)
    theta = float(np.arccos(np.clip(bonds[0] @ bonds[1] / np.prod(lengths), -1, 1)))

    def geometry(s: np.ndarray) -> np.ndarray:
        q = np.asarray(s, dtype=float)
        r1 = lengths[0] + (q[0] + q[1]) / np.sqrt(2)
        r2 = lengths[1] + (q[0] - q[1]) / np.sqrt(2)
        angle = theta + q[2]
        xyz = np.array(((0.0, 0.0, 0.0),
                        (r1 * np.sin(angle / 2), 0.0, r1 * np.cos(angle / 2)),
                        (-r2 * np.sin(angle / 2), 0.0, r2 * np.cos(angle / 2))))
        return _align_eckart(xyz, reference)

    def values(xyz: np.ndarray) -> np.ndarray:
        bonds_at = xyz[1:] - xyz[0]
        lengths_at = np.linalg.norm(bonds_at, axis=1)
        angle = np.arccos(np.clip(bonds_at[0] @ bonds_at[1]
                                  / np.prod(lengths_at), -1, 1))
        return np.array(((lengths_at[0] + lengths_at[1]) / np.sqrt(2),
                         (lengths_at[0] - lengths_at[1]) / np.sqrt(2), angle))

    h = 1e-5
    b = np.empty((3, 9))
    for k in range(9):
        delta = np.zeros((3, 3))
        delta.flat[k] = h
        b[:, k] = (values(reference + delta) - values(reference - delta)) / (2 * h)
    return geometry, b


def _cartesian_modes(hessian: np.ndarray) -> np.ndarray:
    mass = np.repeat(MASSES, 3)
    weighted = hessian / np.sqrt(np.outer(mass, mass))
    eigenvalues, eigenvectors = np.linalg.eigh(weighted)
    if np.any(eigenvalues[-3:] <= 0):
        raise ValueError("optimized water has a nonpositive Cartesian vibrational mode")
    return eigenvectors[:, -3:] / np.sqrt(mass[:, None])


def run() -> dict:
    step = float(os.environ.get("MATRIX_WATER_STEP", "0.04"))
    protocol = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir",
    )
    backend = B3LYPWater()
    start = _read_water()

    def objective(flat):
        point = backend.point(flat.reshape(3, 3))
        return point["energy"], point["gradient"] / BOHR_TO_ANGSTROM

    optimization = minimize(objective, start.reshape(-1), method="BFGS", jac=True,
                            options={"gtol": 2e-5, "maxiter": 40})
    if not optimization.success and np.max(abs(optimization.jac)) > 3e-5:
        raise RuntimeError("B3LYP water optimization failed")
    xyz0_angstrom = optimization.x.reshape(3, 3)
    xyz0_bohr = xyz0_angstrom / BOHR_TO_ANGSTROM
    esalci_geometry, frozen_b = _water_chart(xyz0_angstrom)
    reference = _align_eckart(xyz0_bohr, xyz0_bohr)
    if np.max(abs(esalci_geometry(np.zeros(3)) - reference)) > 1e-7:
        raise ValueError("ESALC-I water chart does not reproduce the optimized geometry")
    backend.reference_xyz = reference * BOHR_TO_ANGSTROM
    reference_point = backend.point(backend.reference_xyz, hessian=True)
    backend.reference_gradient = reference_point["gradient"].copy()
    reference_hessian = reference_point["hessian"]

    esalci = run_esalci_gvpt2_protocol(
        atomic_numbers=np.array((8, 1, 1)), masses_amu=MASSES,
        frozen_esalci_b=frozen_b, geometry_at_s=esalci_geometry,
        evaluator=backend.evaluate,
        dipole_at_s=lambda s: backend.dipole(esalci_geometry(s)),
        step_dimensionless=step, dipole_step_dimensionless=step,
        geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
    )
    modes_cart = _cartesian_modes(reference_hessian)

    def cart_geometry(s):
        return xyz0_bohr + (modes_cart @ s).reshape(3, 3)

    def cart_hessian(s):
        point = backend.point(cart_geometry(s) * BOHR_TO_ANGSTROM, hessian=True)
        return modes_cart.T @ point["hessian"] @ modes_cart

    acquired_cart = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=cart_hessian, metric_at_s=lambda _: np.eye(6),
        coordinate_count=3, step_dimensionless=step,
        complete_quartic=True, return_field=True,
    )
    cart_gvpt2 = solve_sonic_gvpt2(
        acquired_cart.field, max_quanta=2, max_states=30, resonance_policy="none",
    )
    cart_dipole = dipole_derivatives_from_values(
        lambda s: backend.dipole(cart_geometry(s)),
        np.asarray(acquired_cart.acquisition["sonic_displacements_per_dimensionless_mode"]),
        step_dimensionless=step,
    )
    cart_spectrum = sonic_gvpt2_spectrum(
        cart_gvpt2, dipole=cart_dipole, field=acquired_cart.field,
        transition_order="second",
    )
    def cart_eckart_geometry(s):
        return _align_eckart(cart_geometry(s), xyz0_bohr)

    acquired_cart_eckart = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_eckart_geometry, masses_amu=MASSES,
        evaluator=backend.evaluate, coordinate_count=3,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        complete_quartic=True, return_field=True,
    )
    cart_eckart_gvpt2 = solve_sonic_gvpt2(
        acquired_cart_eckart.field, max_quanta=2, max_states=30,
        resonance_policy="none",
    )
    cart_eckart_dipole = dipole_derivatives_from_values(
        lambda s: backend.dipole(cart_eckart_geometry(s)),
        np.asarray(acquired_cart_eckart.acquisition["sonic_displacements_per_dimensionless_mode"]),
        step_dimensionless=step,
    )
    cart_eckart_spectrum = sonic_gvpt2_spectrum(
        cart_eckart_gvpt2, dipole=cart_eckart_dipole,
        field=acquired_cart_eckart.field, transition_order="second",
    )
    potential_only_field = replace(
        esalci.acquired.field,
        metric_first_sonic=np.zeros_like(esalci.acquired.field.metric_first_sonic),
        metric_second_sonic=np.zeros_like(esalci.acquired.field.metric_second_sonic),
        pseudopotential_cm=0.0,
    )
    esalci_potential_only = solve_sonic_gvpt2(
        potential_only_field, max_quanta=2, max_states=30, resonance_policy="none",
    )

    def compact(result, spectrum, dipole):
        harmonic_ir = (
            0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm)
            * np.sum(np.asarray(dipole.first) ** 2, axis=0)
        )
        return {
            "harmonic_cm": np.asarray(result.frequencies_cm).tolist(),
            "harmonic_ir_km_mol": harmonic_ir.tolist(),
            "fundamentals_cm": np.asarray(result.fundamentals_cm).tolist(),
            "fundamental_ir_km_mol": np.asarray(spectrum.ir_intensities_km_mol[1:4]).tolist(),
            "fundamental_moment_orders_au": np.asarray(
                spectrum.dipole_moment_orders_au[:, 1:4]
            ).tolist(),
            "zero_point_cm": float(result.zero_point_cm),
        }

    payload = {
        "schema": "matrix.trinity.water_esalci_cartesian_comparison.v1",
        "method": "B3LYP/6-31G*",
        "backend": "PySCF RKS; grid level 3; SCF tolerance 1e-10; analytic Hessian",
        "keymaker_protocol_id": protocol.protocol_id,
        "keymaker_protocol_sha256": protocol.sha256,
        "source_geometry": str(SOURCE),
        "optimized_geometry_angstrom": xyz0_angstrom.tolist(),
        "optimized_energy_hartree": float(reference_point["energy"]),
        "gradient_max_hartree_per_bohr": float(np.max(abs(backend.reference_gradient))),
        "reference_gradient_policy": "subtract one frozen Cartesian reference gradient at all displaced points",
        "stencil_step_dimensionless": step,
        "esalci": compact(esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives),
        "esalci_potential_only_fundamentals_cm": esalci_potential_only.fundamentals_cm.tolist(),
        "cartesian": compact(cart_gvpt2, cart_spectrum, cart_dipole),
        "cartesian_eckart_diagnostic": compact(
            cart_eckart_gvpt2, cart_eckart_spectrum, cart_eckart_dipole,
        ),
        "esalci_gf_frequency_residual_cm": esalci.gf_frequency_residual_cm,
        "esalci_acquisition": esalci.acquired.acquisition,
        "cartesian_acquisition": acquired_cart.acquisition,
        "scf_points": backend.scf_count,
        "hessian_points": backend.hessian_count,
    }
    payload["absolute_fundamental_difference_cm"] = np.abs(
        esalci.gvpt2.fundamentals_cm - cart_gvpt2.fundamentals_cm
    ).tolist()
    payload["absolute_fundamental_difference_eckart_cm"] = np.abs(
        esalci.gvpt2.fundamentals_cm - cart_eckart_gvpt2.fundamentals_cm
    ).tolist()
    payload["harmonic_identity_residual_cm"] = float(np.max(abs(
        np.sort(esalci.gvpt2.frequencies_cm)
        - np.sort(cart_eckart_gvpt2.frequencies_cm)
    )))
    if payload["harmonic_identity_residual_cm"] > 0.01:
        raise ValueError("ESALC-I/Cartesian Eckart harmonic identity failed")
    payload["absolute_ir_difference_eckart_km_mol"] = np.abs(
        esalci.spectrum.ir_intensities_km_mol[1:4]
        - cart_eckart_spectrum.ir_intensities_km_mol[1:4]
    ).tolist()
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
