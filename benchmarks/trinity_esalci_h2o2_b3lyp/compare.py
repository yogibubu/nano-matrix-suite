"""Matched-surface H2O2 ESALC-I/ESALC-C GVPT2 and IR benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
from matrix_trinity.keymaker_esalci_gvpt2 import (
    dipole_derivatives_from_values, run_esalci_gvpt2_single_mode_protocol,
)
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator


ATOMS = ("O", "O", "H", "H")
Z = np.array((8, 8, 1, 1))
MASSES = np.array((15.99491461957, 15.99491461957, 1.00782503223, 1.00782503223))
SOURCE = Path(__file__).resolve().parents[2] / "data/lcb26/geometries/PCS2/hydrogen_peroxide.xyz"
OUT = Path(__file__).with_name("comparison_single_mode.json")
COMPONENT_ACTION = np.diag((-1.0, -1.0, 1.0))
CHART_ACTION = np.diag((1.0, -1.0, 1.0, 1.0, -1.0, 1.0))
ATOM_EXCHANGE = (1, 0, 3, 2)


def read_geometry() -> np.ndarray:
    return np.array([[float(x) for x in line.split()[1:4]]
                     for line in SOURCE.read_text().splitlines()[2:6]])


def align_eckart(xyz: np.ndarray, reference: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    target = reference - np.average(reference, axis=0, weights=MASSES)
    u, _, vt = np.linalg.svd((centered * MASSES[:, None]).T @ target)
    diagonal = np.diag((1.0, 1.0, np.linalg.det(u @ vt)))
    return centered @ u @ diagonal @ vt


class B3LYPH2O2:
    def __init__(self) -> None:
        from pyscf import dft, gto, lib

        lib.num_threads(1)
        self._dft = dft
        self._gto = gto
        self.records: dict[bytes, dict] = {}
        self.guess = None
        self.scf_count = 0
        self.hessian_count = 0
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
        mol = self._gto.M(
            atom=list(zip(ATOMS, xyz, strict=True)),
            basis="6-31g*",
            unit="Angstrom",
            verbose=0,
        )
        mf = self._dft.RKS(mol)
        mf.xc = "B3LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-10
        mf.max_cycle = 100
        energy = mf.kernel(dm0=self.guess)
        if not mf.converged:
            raise RuntimeError("H2O2 B3LYP SCF did not converge")
        self.guess = mf.make_rdm1()
        self.scf_count += 1
        record = {
            "energy": float(energy),
            "gradient": np.asarray(mf.nuc_grad_method().kernel()).reshape(-1),
            "dipole": np.asarray(mf.dip_moment(unit="AU", verbose=0)),
        }
        if hessian:
            raw = np.asarray(mf.Hessian().kernel(), dtype=float)
            matrix = raw.transpose(0, 2, 1, 3).reshape(12, 12)
            record["hessian"] = 0.5 * (matrix + matrix.T)
            self.hessian_count += 1
        self.records[key] = record
        return record

    def evaluate(self, xyz_angstrom: np.ndarray) -> SimpleNamespace:
        point = self.point(xyz_angstrom, hessian=True)
        if self.reference_gradient is None:
            raise RuntimeError("stationary-reference gradient has not been frozen")
        return SimpleNamespace(
            gradient_hartree_per_bohr=point["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=point["hessian"],
        )

    def dipole(self, xyz_bohr: np.ndarray) -> np.ndarray:
        return self.point(xyz_bohr * BOHR_TO_ANGSTROM)["dipole"]


def h2o2_chart(reference_angstrom: np.ndarray):
    reference = reference_angstrom / BOHR_TO_ANGSTROM
    reference = align_eckart(reference, reference)

    def primitive(xyz: np.ndarray) -> np.ndarray:
        oo = xyz[1] - xyz[0]
        length_oo = np.linalg.norm(oo)
        ex = oo / length_oo
        oh1, oh2 = xyz[2] - xyz[0], xyz[3] - xyz[1]
        r1, r2 = np.linalg.norm(oh1), np.linalg.norm(oh2)
        theta1 = np.arccos(np.clip(oh1 @ ex / r1, -1.0, 1.0))
        theta2 = np.arccos(np.clip(-oh2 @ ex / r2, -1.0, 1.0))
        ey = oh1 - (oh1 @ ex) * ex
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        transverse2 = oh2 - (oh2 @ ex) * ex
        phi = np.arctan2(transverse2 @ ez, transverse2 @ ey)
        return np.array((r1, r2, length_oo, theta1, theta2, phi))

    equilibrium = primitive(reference)
    ex = (reference[1] - reference[0]) / equilibrium[2]
    ey = reference[2] - reference[0]
    ey -= (ey @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)

    def geometry(s: np.ndarray) -> np.ndarray:
        q = np.asarray(s, dtype=float)
        r1 = equilibrium[0] + (q[0] + q[1]) / np.sqrt(2)
        r2 = equilibrium[1] + (q[0] - q[1]) / np.sqrt(2)
        roo = equilibrium[2] + q[2]
        theta1 = equilibrium[3] + (q[3] + q[4]) / np.sqrt(2)
        theta2 = equilibrium[4] + (q[3] - q[4]) / np.sqrt(2)
        phi = equilibrium[5] + q[5]
        o1, o2 = -0.5 * roo * ex, 0.5 * roo * ex
        h1 = o1 + r1 * (np.cos(theta1) * ex + np.sin(theta1) * ey)
        h2 = o2 + r2 * (-np.cos(theta2) * ex
                         + np.sin(theta2) * (np.cos(phi) * ey + np.sin(phi) * ez))
        return align_eckart(np.array((o1, o2, h1, h2)), reference)

    def coordinates(xyz: np.ndarray) -> np.ndarray:
        value = primitive(xyz) - equilibrium
        value[5] = np.arctan2(np.sin(value[5]), np.cos(value[5]))
        return np.array(((value[0] + value[1]) / np.sqrt(2),
                         (value[0] - value[1]) / np.sqrt(2), value[2],
                         (value[3] + value[4]) / np.sqrt(2),
                         (value[3] - value[4]) / np.sqrt(2), value[5]))

    b = np.empty((6, 12))
    h = 1e-5
    for k in range(12):
        delta = np.zeros((4, 3))
        delta.flat[k] = h
        b[:, k] = (coordinates(reference + delta) - coordinates(reference - delta)) / (2 * h)
    return geometry, b, equilibrium


def cartesian_modes(hessian: np.ndarray) -> np.ndarray:
    mass = np.repeat(MASSES, 3)
    weighted = hessian / np.sqrt(np.outer(mass, mass))
    eigenvalues, eigenvectors = np.linalg.eigh(weighted)
    if np.any(eigenvalues[-6:] <= 0):
        raise ValueError("optimized H2O2 has a nonpositive vibrational mode")
    return eigenvectors[:, -6:] / np.sqrt(mass[:, None])


def compact(result, spectrum, dipole) -> dict:
    def real_values(values: np.ndarray) -> list:
        array = np.asarray(values)
        if np.max(np.abs(np.imag(array))) > 1e-8:
            raise ValueError("H2O2 transition observable has a nonzero imaginary part")
        return np.asarray(np.real(array), dtype=float).tolist()

    harmonic_ir = (0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm)
                   * np.sum(np.asarray(dipole.first)**2, axis=0))
    return {
        "harmonic_cm": np.asarray(result.frequencies_cm).tolist(),
        "harmonic_ir_km_mol": harmonic_ir.tolist(),
        "fundamentals_cm": np.asarray(result.fundamentals_cm).tolist(),
        "fundamental_ir_km_mol": real_values(spectrum.ir_intensities_km_mol[1:7]),
        "fundamental_moment_orders_au": real_values(
            spectrum.dipole_moment_orders_au[:, 1:7]
        ),
        "fundamental_ir_orders_km_mol": real_values(
            spectrum.ir_intensity_orders_km_mol[:, 1:7]
        ),
        "zero_point_cm": float(result.zero_point_cm),
        "resonances": result.resonances,
    }


def run() -> dict:
    step = float(os.environ.get("MATRIX_H2O2_STEP", "0.16"))
    backend = B3LYPH2O2()
    reference_record = Path(__file__).with_name("comparison.json")
    if reference_record.exists():
        xyz0_angstrom = np.asarray(
            json.loads(reference_record.read_text())["optimized_geometry_angstrom"], dtype=float,
        )
    else:
        start = read_geometry()

        def objective(flat):
            point = backend.point(flat.reshape(4, 3))
            return point["energy"], point["gradient"] / BOHR_TO_ANGSTROM

        optimization = minimize(objective, start.reshape(-1), method="BFGS", jac=True,
                                options={"gtol": 2e-5, "maxiter": 50})
        if not optimization.success and np.max(abs(optimization.jac)) > 3e-5:
            raise RuntimeError("H2O2 B3LYP optimization failed")
        xyz0_angstrom = optimization.x.reshape(4, 3)
    xyz0_bohr = xyz0_angstrom / BOHR_TO_ANGSTROM
    reference = align_eckart(xyz0_bohr, xyz0_bohr)
    cartesian_action = np.zeros((12, 12))
    for atom, partner in enumerate(ATOM_EXCHANGE):
        cartesian_action[3*atom:3*atom+3, 3*partner:3*partner+3] = COMPONENT_ACTION
    # The electronic stencil must start at an exactly C2-symmetric point.
    # An optimized geometry may differ by a few microangstrom and would make
    # the symmetry cache silently discard the operation at every point.
    reference = 0.5 * (
        reference + (cartesian_action @ reference.ravel()).reshape(4, 3)
    )
    if np.max(abs(cartesian_action @ reference.ravel() - reference.ravel())) > 1e-12:
        raise ValueError("H2O2 C2 reference projection failed")
    xyz0_bohr = reference
    xyz0_angstrom = reference * BOHR_TO_ANGSTROM
    geometry, b, internals = h2o2_chart(xyz0_angstrom)
    if np.max(abs(geometry(np.zeros(6)) - reference)) > 1e-7:
        raise ValueError("H2O2 ESALC-I chart does not reproduce the reference geometry")
    backend.reference_xyz = reference * BOHR_TO_ANGSTROM
    reference_point = backend.point(backend.reference_xyz, hessian=True)
    backend.reference_gradient = reference_point["gradient"].copy()
    if np.max(abs(cartesian_action @ reference.reshape(-1) - reference.reshape(-1))) > 2e-5:
        raise ValueError("H2O2 reference geometry does not preserve the C2 action")
    raw_hessian = np.asarray(reference_point["hessian"], dtype=float)
    hessian0 = 0.5 * (raw_hessian + cartesian_action.T @ raw_hessian @ cartesian_action)
    hessian0 = 0.5 * (hessian0 + hessian0.T)
    reference_point["hessian"] = hessian0
    symmetric_evaluator = SymmetryStencilEvaluator(
        backend.evaluate, backend.reference_xyz, MASSES,
        (SimpleNamespace(rotation=COMPONENT_ACTION.T,
                         permutation=tuple(index + 1 for index in ATOM_EXCHANGE)),),
        gradient_offset=backend.reference_gradient,
    )

    esalci = run_esalci_gvpt2_single_mode_protocol(
        atomic_numbers=Z, masses_amu=MASSES, frozen_esalci_b=b,
        geometry_at_s=geometry, evaluator=symmetric_evaluator,
        dipole_at_s=lambda s: backend.dipole(geometry(s)),
        dipole_symmetry_operations=((CHART_ACTION, COMPONENT_ACTION),),
        reference_symmetry_operations=((cartesian_action, COMPONENT_ACTION),),
        step_dimensionless=step, dipole_step_dimensionless=step,
        geometry_derivative_step_s=1e-4,
        max_quanta=2, max_states=30, resonance_policy="none",
    )
    modes = cartesian_modes(hessian0)
    raw_mode_action = np.linalg.pinv(modes) @ cartesian_action @ modes
    if np.max(abs(raw_mode_action - np.diag(np.diag(raw_mode_action)))) > 1e-4:
        raise ValueError("Cartesian modes do not resolve the H2O2 C2 operation")
    mode_action = np.diag(np.sign(np.diag(raw_mode_action)))

    def cart_geometry(s):
        return align_eckart(xyz0_bohr + (modes @ s).reshape(4, 3), xyz0_bohr)

    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=MASSES,
        evaluator=symmetric_evaluator, coordinate_count=6,
        step_dimensionless=step, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    gvpt2_c = solve_sonic_gvpt2(
        acquired_c.field, max_quanta=2, max_states=30, resonance_policy="none",
    )
    harmonic_difference = float(np.max(abs(
        np.sort(esalci.gvpt2.frequencies_cm) - np.sort(gvpt2_c.frequencies_cm)
    )))
    if harmonic_difference > 0.01:
        raise ValueError(f"ESALC-I/ESALC-C harmonic identity failed: {harmonic_difference:.6f} cm-1")
    dipole_c = dipole_derivatives_from_values(
        lambda s: backend.dipole(cart_geometry(s)),
        np.asarray(acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"]),
        step_dimensionless=step,
        single_mode_only=True,
        symmetry_operations=((mode_action, COMPONENT_ACTION),),
    )
    spectrum_c = sonic_gvpt2_spectrum(
        gvpt2_c, dipole=dipole_c, field=acquired_c.field,
        transition_order="second",
    )
    transform_i = np.asarray(
        esalci.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]
    )
    maximum_shift_i = [
        float(max(
            np.max(abs(geometry(step * transform_i[:, mode]) - reference)),
            np.max(abs(geometry(-step * transform_i[:, mode]) - reference)),
        ) * BOHR_TO_ANGSTROM)
        for mode in range(6)
    ]
    payload = {
        "schema": "matrix.trinity.h2o2_esalc_i_c_comparison.v1",
        "keymaker_protocol_id": "trinity-esalci-gvpt2-ir-single-mode.v2",
        "method": "B3LYP/6-31G*",
        "backend": "PySCF RKS; grid level 3; SCF tolerance 1e-10; analytic Hessian",
        "source_geometry": str(SOURCE),
        "optimized_geometry_angstrom": xyz0_angstrom.tolist(),
        "optimized_energy_hartree": float(reference_point["energy"]),
        "gradient_max_hartree_per_bohr": float(
            np.max(abs(backend.reference_gradient))),
        "reference_gradient_policy": "subtract one frozen Cartesian reference gradient at all displaced points",
        "reference_internals_bohr_rad": internals.tolist(),
        "stencil_step_dimensionless": step,
        "derivative_stencil_policy": "single-mode plus/minus for Hessian, metric and dipole values; dipole values additionally at plus/minus twice the step",
        "single_mode_max_cartesian_shift_angstrom": maximum_shift_i,
        "esalci": compact(esalci.gvpt2, esalci.spectrum, esalci.dipole_derivatives),
        "esalcc": compact(gvpt2_c, spectrum_c, dipole_c),
        "esalci_gf_frequency_residual_cm": esalci.gf_frequency_residual_cm,
        "harmonic_identity_residual_cm": harmonic_difference,
        "esalci_acquisition": esalci.acquired.acquisition,
        "esalcc_acquisition": acquired_c.acquisition,
        "scf_points": backend.scf_count,
        "hessian_points": backend.hessian_count,
    }
    payload["absolute_fundamental_difference_cm"] = np.abs(
        esalci.gvpt2.fundamentals_cm - gvpt2_c.fundamentals_cm
    ).tolist()
    payload["absolute_ir_difference_km_mol"] = np.abs(
        esalci.spectrum.ir_intensities_km_mol[1:7]
        - spectrum_c.ir_intensities_km_mol[1:7]
    ).real.tolist()
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
