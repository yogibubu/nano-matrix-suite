"""Relax all real TS normal modes at fixed imaginary-mode displacement.

Run on Oracle. Each electronic call is a B3LYP-D3BJ/6-31+G* analytic Force
calculation; the Cartesian derivatives are read from the formatted checkpoint.
The 20-mode relaxation uses the exact mass-weighted TS normal-mode basis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from matrix_gaussian.fchk import read_gaussian_fchk, read_gaussian_fchk_point_result

from ts_normal_modes import ANGSTROM_PER_BOHR, TSNormalModes
from analyze_symmetric_internal_modes import symmetry_partner


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
GDV = "/example/compute-workspace/matrix/bin/gdv32run"
FORMCHK = "/example/compute-workspace/gaussian_versions/gdv.j32/gdv/formchk"
ATOMS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")
ROUTE = "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Force Int=UltraFine SCF=XQC Output=Pickett"


def _rotation_to_input(returned_angstrom: np.ndarray, input_angstrom: np.ndarray,
                       weights: np.ndarray) -> tuple[np.ndarray, float]:
    x = returned_angstrom - np.average(returned_angstrom, axis=0, weights=weights)
    target = input_angstrom - np.average(input_angstrom, axis=0, weights=weights)
    left, _, right = np.linalg.svd((x * weights[:, None]).T @ target)
    rotation = left @ np.diag((1., 1., np.linalg.det(left @ right))) @ right
    error = float(np.sqrt(np.average(np.sum((x @ rotation - target)**2, axis=1), weights=weights)))
    return rotation, error


class GaussianForces:
    def __init__(self, workdir: Path, basis: TSNormalModes) -> None:
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.basis = basis
        self.calls = 0

    def evaluate(self, q: float, bath: np.ndarray) -> tuple[float, np.ndarray]:
        coordinates = np.r_[q, bath]
        xyz = self.basis.cartesian(coordinates)
        digest = hashlib.sha256(np.round(xyz, 10).tobytes()).hexdigest()[:16]
        stem = f"point_{digest}"
        input_path = self.workdir / f"{stem}.gjf"
        fchk = self.workdir / f"{stem}.fchk"
        if not fchk.exists():
            checkpoint = self.workdir / "wavefunction.chk"
            route = ROUTE + (" Guess=Read" if checkpoint.exists() else "")
            lines = ["%chk=wavefunction.chk", "%nprocshared=4", "%mem=8GB", route,
                     "", f"TS normal-mode Qim={q:.12f}", "", "0 1"]
            lines.extend(f"{atom} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}"
                         for atom, r in zip(ATOMS, xyz, strict=True))
            input_path.write_text("\n".join((*lines, "", "")))
            with (self.workdir / f"{stem}.stdout").open("w") as output:
                subprocess.run((GDV, input_path.name), cwd=self.workdir, stdout=output,
                               stderr=subprocess.STDOUT, timeout=1800, check=True)
            log = self.workdir / f"{stem}.log"
            if not log.exists() or "Normal termination of Gaussian" not in log.read_text(errors="replace"):
                raise RuntimeError(f"Gaussian Force job failed at Qim={q}: {stem}")
            subprocess.run((FORMCHK, checkpoint.name, fchk.name), cwd=self.workdir,
                           stdout=subprocess.DEVNULL, timeout=120, check=True)
        data = read_gaussian_fchk_point_result(fchk)
        if data.total_energy_hartree is None:
            raise ValueError(f"no full-precision energy in {fchk}")
        returned = data.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR
        rotation, rmsd = _rotation_to_input(returned, xyz, self.basis.masses_amu)
        if rmsd > 2e-5:
            raise ValueError(f"Gaussian changed the requested geometry: RMSD={rmsd:.3g} Å")
        self.calls += 1
        gradient = self.basis.mode_gradient(data.cartesian_gradient_hartree_per_bohr, rotation)
        return float(data.total_energy_hartree), gradient


def initial_bath(basis: TSNormalModes, target_q: float) -> np.ndarray:
    records = []
    for name in ("surface.json", "path_refinement_surface.json",
                 "transverse_refinement_surface.json", "surface_bounds.json",
                 "surface_interior.json", "surface_well.json"):
        records.extend(json.loads((RESULTS / name).read_text())["records"])
    candidates = []
    for record in records:
        modes = basis.project(np.asarray(record["xyz_angstrom"]))
        candidates.append((abs(modes[0] - target_q), record["energy_hartree"], modes))
    for path in HERE.glob("Q*/optimized.json"):
        record = json.loads(path.read_text())
        modes = np.r_[record["q_im_sqrt_amu_angstrom"], record["bath_coordinates"]]
        candidates.append((abs(modes[0] - target_q), record["energy_hartree"], modes))
    _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
    return best[1:].copy()


def run_point(target_q: float) -> dict:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("TS-normal-mode electronic calculations must run on Oracle")
    if target_q < 0.0:
        raise ValueError("negative Qim points are obtained by exact TS symmetry, not recalculated")
    basis = TSNormalModes.from_fchk(RESULTS / "transfer_ts.fchk")
    symmetry, _permutation, operation = symmetry_partner(basis)
    point_dir = HERE / f"Q{target_q:.5f}"
    point_dir.mkdir(exist_ok=True)
    result_path = point_dir / "optimized.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if target_q == 0.0:
        ts = read_gaussian_fchk(RESULTS / "transfer_ts.fchk")
        result = {"q_im_sqrt_amu_angstrom": 0.0, "bath_coordinates": [0.0] * 20,
                  "energy_hartree": ts.total_energy_hartree,
                  "bath_gradient_norm_hartree_per_sqrt_amu_angstrom": 0.0,
                  "electronic_calls": 0, "optimizer_iterations": 0,
                  "xyz_angstrom": basis.reference_angstrom.tolist()}
    else:
        evaluator = GaussianForces(point_dir, basis)
        scales = np.clip(.05 / np.sqrt(basis.force_eigenvalues[1:]), .05, .5)
        seed = initial_bath(basis, target_q) / scales

        def objective(scaled: np.ndarray) -> tuple[float, np.ndarray]:
            energy, gradient = evaluator.evaluate(target_q, scaled * scales)
            return energy, gradient[1:] * scales

        optimization = minimize(objective, seed, jac=True, method="L-BFGS-B",
                                options={"maxiter": 80, "maxls": 20, "gtol": 2e-6,
                                         "ftol": 1e-12})
        if not optimization.success and np.linalg.norm(optimization.jac) > 5e-6:
            raise RuntimeError(f"TS-bath relaxation failed at Qim={target_q}: {optimization.message}")
        bath = optimization.x * scales
        energy, gradient = evaluator.evaluate(target_q, bath)
        result = {"q_im_sqrt_amu_angstrom": target_q,
                  "bath_coordinates": bath.tolist(), "energy_hartree": energy,
                  "bath_gradient_norm_hartree_per_sqrt_amu_angstrom": float(np.linalg.norm(gradient[1:])),
                  "electronic_calls": evaluator.calls,
                  "optimizer_iterations": int(optimization.nit),
                  "xyz_angstrom": basis.cartesian(np.r_[target_q, bath]).tolist()}
    partner_xyz = (symmetry @ np.asarray(result["xyz_angstrom"]).reshape(-1)).reshape(9, 3)
    partner_coordinates = basis.project(partner_xyz)
    if abs(partner_coordinates[0] + target_q) > 2e-6:
        raise ValueError("optimized point has no symmetry-equivalent negative-Qim partner")
    result["partner_symmetry_operation"] = operation
    result["partner_q_im_sqrt_amu_angstrom"] = float(partner_coordinates[0])
    result["partner_bath_coordinates"] = partner_coordinates[1:].tolist()
    result["partner_xyz_angstrom"] = partner_xyz.tolist()
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("q", type=float, help="fixed saddle imaginary-mode coordinate in sqrt(amu) angstrom")
    args = parser.parse_args()
    result = run_point(args.q)
    print(json.dumps({key: value for key, value in result.items() if key != "xyz_angstrom"}, indent=2))


if __name__ == "__main__":
    main()
