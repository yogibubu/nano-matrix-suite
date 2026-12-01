"""Diagnostic tunneling coordinate from the saddle's imaginary normal mode.

This projects the already acquired relaxed two-distance surface onto Q_im and
does not replace a new constrained-Q_im electronic scan. It separates the
effect of the reaction coordinate from the choice of electronic data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk

from dvr_2d import RESULTS, bath_zpe, calibration, KINETIC_CM_ANGSTROM2_AMU, KJ_MOL_TO_CM, HARTREE_TO_CM


HERE = Path(__file__).resolve().parent
ANGSTROM_PER_BOHR = 0.529177210903


def projected_records() -> list[dict]:
    ts = read_gaussian_fchk(RESULTS / "transfer_ts.fchk")
    atom_masses = ts.masses_amu
    mass = np.repeat(atom_masses, 3)
    hessian = lower_to_symmetric(ts.cartesian_hessian_lower) / np.sqrt(mass[:, None] * mass[None, :])
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    if eigenvalues[0] >= 0 or eigenvalues[1] < -1e-4:
        raise ValueError("transition-state imaginary mode was not isolated")
    mode = eigenvectors[:, 0]
    reference = ts.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR
    reference -= np.average(reference, axis=0, weights=atom_masses)
    unique = {}
    for name in ("surface.json", "path_refinement_surface.json",
                 "transverse_refinement_surface.json", "surface_bounds.json",
                 "surface_interior.json", "surface_well.json"):
        for record in json.loads((RESULTS / name).read_text())["records"]:
            key = (round(record["q_angstrom"], 8), round(record["s_angstrom"], 8))
            if key not in unique or record["energy_hartree"] < unique[key]["energy_hartree"]:
                unique[key] = record
    projected = []
    for record in unique.values():
        xyz = np.asarray(record["xyz_angstrom"])
        xyz -= np.average(xyz, axis=0, weights=atom_masses)
        left, _, right = np.linalg.svd((xyz * atom_masses[:, None]).T @ reference)
        proper = np.diag((1., 1., np.linalg.det(left @ right)))
        aligned = xyz @ left @ proper @ right
        qim = abs(np.dot((aligned - reference).reshape(-1) * np.sqrt(mass), mode))
        projected.append({**record, "q_im_sqrt_amu_angstrom": float(qim)})
    return projected


def reduced_path(records: list[dict], bath_model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    minimum = read_gaussian_fchk(RESULTS / "minimum.fchk")
    correction = json.loads((RESULTS / "barrier_calibration.json").read_text())
    q_min = correction["minimum_q_abs_angstrom"]
    height = correction["saddle_correction_kj_mol"]
    points = []
    for q in sorted({round(record["q_angstrom"], 2) for record in records}):
        row = sorted((record for record in records if abs(record["q_angstrom"] - q) < 1e-6),
                     key=lambda record: record["s_angstrom"])
        s = np.asarray([record["s_angstrom"] for record in row])
        qim = np.asarray([record["q_im_sqrt_amu_angstrom"] for record in row])
        energy = np.asarray([(record["energy_hartree"] - minimum.total_energy_hartree) * HARTREE_TO_CM
                             + calibration(q, True, q_min, height) * KJ_MOL_TO_CM for record in row])
        if bath_model != "none":
            energy += bath_zpe(np.full_like(s, q), s, bath_model)
        best = int(np.argmin(energy))
        neighbors = np.argsort(abs(s - s[best]))[:3]
        if len(neighbors) < 3:
            continue
        fit = np.polyfit(s[neighbors], energy[neighbors], 2)
        s_opt = np.clip(-fit[1] / (2 * fit[0]), s[neighbors].min(), s[neighbors].max()) if fit[0] > 0 else s[best]
        e_opt = min(float(np.polyval(fit, s_opt)), float(energy[best]))
        qim_opt = float(PchipInterpolator(s, qim)(s_opt))
        points.append((q, qim_opt, e_opt))
    path = np.asarray(points)
    if not np.all(np.diff(path[:, 1]) > 0):
        raise ValueError("Q_im is not monotonic along the projected path")
    return path[:, 0], path[:, 1], path[:, 2]


def solve_1d(qim: np.ndarray, potential: np.ndarray, intervals: int) -> dict:
    grid = np.linspace(0.0, qim[-1], intervals + 1)
    values = PchipInterpolator(qim, potential)(grid)
    step = grid[1] - grid[0]
    kinetic_diag = np.full(intervals + 1, 2 * KINETIC_CM_ANGSTROM2_AMU / step)
    kinetic_diag[[0, -1]] *= .5
    kinetic_off = np.full(intervals, -KINETIC_CM_ANGSTROM2_AMU / step)
    mass_diag = np.full(intervals + 1, 2 * step / 3)
    mass_diag[[0, -1]] *= .5
    mass_off = np.full(intervals, step / 6)
    potential_diag = np.zeros(intervals + 1)
    potential_diag[:-1] += step * (3 * values[:-1] + values[1:]) / 12
    potential_diag[1:] += step * (values[:-1] + 3 * values[1:]) / 12
    potential_off = step * (values[:-1] + values[1:]) / 12
    h = diags((kinetic_off + potential_off, kinetic_diag + potential_diag,
               kinetic_off + potential_off), (-1, 0, 1), format="csr")
    m = diags((mass_off, mass_diag, mass_off), (-1, 0, 1), format="csr")
    even = float(eigsh(h[:-1, :-1], M=m[:-1, :-1], k=1,
                       sigma=0, which="LM", return_eigenvectors=False)[0])
    odd = float(eigsh(h[1:-1, 1:-1], M=m[1:-1, 1:-1], k=1,
                      sigma=0, which="LM", return_eigenvectors=False)[0])
    return {"grid_intervals": intervals, "even_cm": even, "odd_cm": odd,
            "splitting_cm": odd - even}


def main() -> None:
    records = projected_records()
    out = {"description": "Q_im projection of existing two-distance QM surface; diagnostic, not a constrained-Q_im scan",
           "outer_boundary": "not converged; extending the coordinate interval changes the splitting appreciably",
           "methods": {}}
    for model in ("none", "q", "qs"):
        q, qim, potential = reduced_path(records, model)
        values = [solve_1d(qim, potential, intervals) for intervals in (400, 800, 1600)]
        out["methods"][model] = {"path_q_angstrom": q.tolist(),
                                 "path_qim_sqrt_amu_angstrom": qim.tolist(),
                                 "path_potential_cm": potential.tolist(),
                                 "solutions": values}
        print(model, values[-1]["splitting_cm"])
    (RESULTS / "diagnostic_qim.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
