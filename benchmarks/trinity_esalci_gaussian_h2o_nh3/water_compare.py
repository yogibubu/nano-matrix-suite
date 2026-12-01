"""Matched Gaussian H2O ESALC-I/C, with all electronic points on Oracle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR,
    acquire_modal_property_derivatives_from_gradients,
)

from benchmarks.trinity_esalci_water_b3lyp.compare import (
    MASSES, _align_eckart, _water_chart,
)


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "h2o/reference"
POINTS = ROOT / "h2o/point_cache"
REMOTE = "trinity-gaussian-h2o-nh3-20261011"
ROUTE = "#p B3LYP/6-31G(d) Freq=NoRaman Int=SuperFineGrid output=pickett"
STEP = 0.16


def _remote_call(command: list[str]) -> None:
    options = ["-o", "ControlMaster=auto", "-o", "ControlPersist=300",
               "-o", "ControlPath=/tmp/trinity-oracle-h2o.sock"]
    command = [command[0], *options, *command[1:]]
    for attempt in range(5):
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode == 0:
            return
        if completed.returncode != 255 or attempt == 4:
            raise RuntimeError(f"Remote Gaussian command failed: {completed.stderr.strip()}")
        time.sleep(2 * (attempt + 1))


def gaussian_fundamentals() -> list[dict]:
    source = (REFERENCE / "h2o_anharm.log").read_text(errors="replace")
    if "Normal termination of Gaussian" not in source:
        raise ValueError("Gaussian H2O reference did not terminate normally")
    section = source.split("Anharmonic Infrared Spectroscopy", 1)[1]
    section = section.split("Fundamental Bands", 1)[1].split("Overtones", 1)[0]
    matches = re.findall(
        r"^\s*(\d+)\(1\)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
        section, re.M,
    )
    if len(matches) != 3:
        raise ValueError("Expected three Gaussian water fundamentals")
    return sorted((dict(mode=int(m), harmonic_cm=float(h), fundamental_cm=float(f),
                        harmonic_ir_km_mol=float(hi), ir_km_mol=float(fi))
                   for m, h, f, hi, fi in matches), key=lambda row: row["harmonic_cm"])


class OracleGaussianPoints:
    def __init__(self, reference_bohr: np.ndarray):
        self.reference = _align_eckart(reference_bohr, reference_bohr) * BOHR_TO_ANGSTROM
        self.reference_data = read_gaussian_fchk(REFERENCE / "h2o_anharm.fchk")
        self.reference_gradient: np.ndarray | None = None
        self.new = 0
        POINTS.mkdir(parents=True, exist_ok=True)

    def point(self, xyz_bohr: np.ndarray) -> dict:
        xyz = np.asarray(xyz_bohr, dtype=float).reshape(3, 3) * BOHR_TO_ANGSTROM
        key = hashlib.sha256(ROUTE.encode() + np.ascontiguousarray(xyz).tobytes()).hexdigest()
        cached = POINTS / f"{key}.npz"
        if cached.exists():
            with np.load(cached) as data:
                return {k: data[k] for k in ("energy", "gradient", "hessian", "dipole_jacobian")}
        if np.max(abs(xyz - self.reference)) < 1e-9:
            data = self.reference_data
        else:
            work = POINTS / key
            work.mkdir(exist_ok=True)
            lines = [f"%chk={key}.chk", "%nprocshared=4", "%mem=4GB", ROUTE,
                     "", "H2O ESALC matched Gaussian point", "", "0 1"]
            lines += [f"{atom} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}"
                      for atom, p in zip(("O", "H", "H"), xyz, strict=True)]
            (work / "point.gjf").write_text("\n".join(lines) + "\n\n")
            _remote_call(["scp", "-q", str(work / "point.gjf"),
                          f"oracle:{REMOTE}/{key}.gjf"])
            command = (
                f'cd "$HOME/{REMOTE}" && '
                'export GAUSS_SCRDIR="$PWD/scratch" && '
                'export GAUSS_EXEDIR="$HOME/gaussian_versions/gdv.j32/gdv" && '
                f'if ! test -s {key}.fchk; then '
                f'"$GAUSS_EXEDIR/gdv" {key}.gjf {key}.log > {key}.stdout 2>&1 && '
                f'"$GAUSS_EXEDIR/formchk" {key}.chk {key}.fchk > /dev/null; fi'
            )
            _remote_call(["ssh", "-o", "BatchMode=yes", "oracle", command])
            _remote_call(["scp", "-q", f"oracle:{REMOTE}/{key}.fchk",
                          str(work / "point.fchk")])
            data = read_gaussian_fchk(work / "point.fchk")
            self.new += 1
            print(f"H2O Gaussian point {self.new}", flush=True)
        if tuple(data.atomic_numbers) != (8, 1, 1):
            raise ValueError("Gaussian reordered H2O atoms")
        observed = np.asarray(data.cartesian_coordinates_bohr).reshape(3, 3) * BOHR_TO_ANGSTROM
        source, target = xyz - xyz.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1., 1., np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - target)) > 2e-7:
            raise ValueError("Gaussian H2O point cannot be mapped to input frame")
        transform = np.kron(np.eye(3), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        jacobian = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(9, 3).T
        record = dict(energy=float(data.total_energy_hartree), gradient=gradient,
                      hessian=0.5 * (hessian + hessian.T),
                      dipole_jacobian=rotation @ jacobian @ transform)
        np.savez_compressed(cached, **record)
        return record

    def evaluate(self, xyz_angstrom: np.ndarray) -> SimpleNamespace:
        point = self.point(np.asarray(xyz_angstrom) / BOHR_TO_ANGSTROM)
        return SimpleNamespace(
            gradient_hartree_per_bohr=point["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=point["hessian"],
            dipole_derivatives_au_per_bohr=point["dipole_jacobian"],
        )


def run() -> dict:
    data = read_gaussian_fchk(REFERENCE / "h2o_anharm.fchk")
    xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(3, 3)
    xyz = _align_eckart(xyz, xyz)
    backend = OracleGaussianPoints(xyz)
    origin = backend.point(xyz)
    backend.reference_gradient = np.asarray(origin["gradient"]).copy()
    internal, _ = _water_chart(xyz * BOHR_TO_ANGSTROM)
    mass = np.repeat(MASSES, 3)
    weighted = origin["hessian"] / np.sqrt(np.outer(mass, mass))
    eigval, eigvec = np.linalg.eigh(weighted)
    if np.min(eigval[-3:]) <= 0:
        raise ValueError("Gaussian H2O has a nonpositive vibrational mode")
    modes = eigvec[:, -3:] / np.sqrt(mass[:, None])

    def cartesian(s: np.ndarray) -> np.ndarray:
        return _align_eckart(xyz + (modes @ s).reshape(3, 3), xyz)

    reports = {}
    for name, geometry in (("esalci", internal), ("esalcc", cartesian)):
        acquired = acquire_sonic_vpt2_from_cartesian_evaluator(
            geometry_at_s=geometry, masses_amu=MASSES, evaluator=backend.evaluate,
            coordinate_count=3, step_dimensionless=STEP,
            geometry_derivative_step_s=1e-4, complete_quartic=False,
            fermi_only=True,
            single_mode_only=True, return_field=True,
        )
        result = solve_sonic_gvpt2(
            acquired.field, max_quanta=2, max_states=30, resonance_policy="none",
        )

        def derivatives(s: np.ndarray) -> np.ndarray:
            h = 1e-4
            basis = np.eye(3)
            tangent = np.column_stack([
                ((geometry(s + h * basis[j]) - geometry(s - h * basis[j]))
                 / (2 * h)).reshape(-1) for j in range(3)
            ])
            return backend.point(geometry(s))["dipole_jacobian"] @ tangent

        dipole = acquire_modal_property_derivatives_from_gradients(
            derivatives,
            np.asarray(acquired.acquisition["sonic_displacements_per_dimensionless_mode"]),
            component_count=3, step_dimensionless=STEP, single_mode_only=True,
        )
        spectrum = sonic_gvpt2_spectrum(
            result, dipole=dipole, field=acquired.field, transition_order="second",
        )
        intensities = np.asarray(spectrum.ir_intensities_km_mol[1:4])
        if np.max(np.abs(intensities.imag)) > 1e-8:
            raise ValueError("Gaussian H2O spectrum has complex IR intensities")
        harmonic_ir = (0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm)
                       * np.sum(np.asarray(dipole.first)**2, axis=0))
        reports[name] = dict(
            harmonic_cm=np.asarray(result.frequencies_cm).tolist(),
            fundamental_cm=np.asarray(result.fundamentals_cm).tolist(),
            harmonic_ir_km_mol=harmonic_ir.tolist(),
            ir_km_mol=intensities.real.tolist(),
        )
    gaussian = gaussian_fundamentals()
    for name in reports:
        for key in ("harmonic_cm", "fundamental_cm", "harmonic_ir_km_mol", "ir_km_mol"):
            if len(reports[name][key]) != len(gaussian):
                raise ValueError("Gaussian and ESALC H2O mode counts differ")
    report = dict(
        schema="matrix.trinity.gaussian_water_esalc_comparison.v1",
        method="B3LYP/6-31G(d)", backend="Gaussian", grid="SuperFineGrid",
        step_dimensionless=STEP,
        reference_gradient_max_au=float(np.max(abs(backend.reference_gradient))),
        gaussian=gaussian, **reports,
        cached_gaussian_points=len(tuple(POINTS.glob("*.npz"))),
        new_gaussian_points_this_run=backend.new,
    )
    (ROOT / "h2o/comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
