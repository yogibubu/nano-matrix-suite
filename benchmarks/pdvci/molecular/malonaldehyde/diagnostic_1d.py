"""Reproducible one-coordinate tunneling diagnostic, not the final 2D model.

It uses a relaxed electronic valley, the projected 19-mode bath ZPE and the
Wilson inverse mass for q=(r(H,O9)-r(H,O8))/2.  The reaction-surface kinetic
coupling to the second coordinate is omitted and must be restored for the
multidimensional benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from matrix_gaussian.fchk import BOHR_TO_ANGSTROM, read_gaussian_fchk
from matrix_smith.models import GICPrimitive
from matrix_smith.numerics import _analytic_b_row


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ATOMIC_MASS_UNIT_ANGSTROM2_TO_WAVENUMBER = 16.857629206
KJ_MOL_TO_WAVENUMBER = 83.593472251
VALLEY = ((0.00, 1.22), (.06, 1.22), (.12, 1.24), (.18, 1.25),
          (.24, 1.28), (.30, 1.31), (.36, 1.36), (.42, 1.40),
          (.48, 1.46), (.54, 1.52), (.60, 1.56), (.66, 1.62))
PRIMITIVES = (
    GICPrimitive("HO8", "HO8", "BOND", "R", (7, 8)),
    GICPrimitive("HO9", "HO9", "BOND", "R", (7, 9)),
)


def mass_inverse_q(xyz: np.ndarray, masses: np.ndarray) -> float:
    b = [_analytic_b_row(p, xyz) for p in PRIMITIVES]
    bq = (b[1] - b[0]) / 2
    return float(np.sum(bq * bq / np.repeat(masses, 3)))


def valley_points() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = []
    for name in ("surface.json", "path_refinement_surface.json"):
        raw.extend(json.loads((RESULTS / name).read_text())["records"])
    point_map = {(x["q_angstrom"], x["s_angstrom"]): x for x in raw}
    bath = json.loads((RESULTS / "projected_bath.json").read_text())["points"]
    min_fchk = read_gaussian_fchk(RESULTS / "minimum.fchk")
    ts_fchk = read_gaussian_fchk(RESULTS / "transfer_ts.fchk")
    masses = min_fchk.masses_amu
    q_min = abs((np.linalg.norm(min_fchk.cartesian_coordinates_bohr[6] - min_fchk.cartesian_coordinates_bohr[8])
                 - np.linalg.norm(min_fchk.cartesian_coordinates_bohr[6] - min_fchk.cartesian_coordinates_bohr[7]))
                * BOHR_TO_ANGSTROM / 2)
    q = [0.0]
    energy = [ts_fchk.total_energy_hartree]
    metric = [mass_inverse_q(ts_fchk.cartesian_coordinates_bohr * BOHR_TO_ANGSTROM, masses)]
    for qi, si in VALLEY[1:]:
        point = point_map[(qi, si)]
        q.append(qi)
        energy.append(point["energy_hartree"])
        metric.append(mass_inverse_q(np.array(point["xyz_angstrom"]), masses))
    # The optimized minimum has negative signed q, while the constrained
    # points above have positive q. Its energy is a valid symmetry partner,
    # but its labelled Cartesian geometry cannot enter the positive-q path.
    order = np.argsort(q)
    q = np.array(q)[order]
    energy = np.array(energy)[order]
    metric = np.array(metric)[order]
    bath_q, bath_zpe = [], []
    for name, datum in bath.items():
        if name == "minimum":
            bath_q.append(q_min)
        elif name == "transfer_ts":
            bath_q.append(0.)
        elif name.startswith("s"):
            bath_q.append(float(name.split("_q")[1]))
        else:
            continue
        bath_zpe.append(datum["bath_zpe_cm"])
    # Two Hessians at the same q but different s give a local estimate of the
    # transverse ZPE; average only after grouping them by q.
    grouped = {}
    for qi, zpe in zip(bath_q, bath_zpe):
        grouped.setdefault(qi, []).append(zpe)
    q_bath = np.array(sorted(grouped))
    zpe_bath = np.array([np.mean(grouped[qi]) for qi in q_bath])
    relative_energy_cm = (energy - min_fchk.total_energy_hartree) * 219474.6313705
    reference = ts_fchk.cartesian_coordinates_bohr * BOHR_TO_ANGSTROM
    reference_centered = reference - np.average(reference, axis=0, weights=masses)
    geometries = [reference]
    geometries.extend(np.array(point_map[(qi, si)]["xyz_angstrom"]) for qi, si in VALLEY[1:])
    aligned = []
    for geometry in geometries:
        centered = geometry - np.average(geometry, axis=0, weights=masses)
        left, _, right = np.linalg.svd((centered * masses[:, None]).T @ reference_centered)
        proper = np.diag([1., 1., np.linalg.det(left @ right)])
        aligned.append(centered @ left @ proper @ right)
    path = np.array(aligned)[order]
    return q, relative_energy_cm, metric, (q_bath, zpe_bath), path


def levels(grid_size: int, calibrated: bool, include_bath: bool,
           kinetic_kind: str) -> np.ndarray:
    q_data, energy_data, metric_data, bath_data, path = valley_points()
    q_max = .66
    grid = np.linspace(-q_max, q_max, grid_size + 2)[1:-1]
    spacing = float(grid[1] - grid[0])
    abs_grid = abs(grid)
    potential = PchipInterpolator(q_data, energy_data)(abs_grid)
    if calibrated:
        calibration = json.loads((RESULTS / "barrier_calibration.json").read_text())
        q_min = calibration["minimum_q_abs_angstrom"]
        height = calibration["saddle_correction_kj_mol"]
        shape = np.where(abs_grid < q_min, np.cos(np.pi * abs_grid / (2*q_min))**4, 0.)
        potential += height * KJ_MOL_TO_WAVENUMBER * shape
    if include_bath:
        q_bath, zpe_bath = bath_data
        potential += PchipInterpolator(q_bath, zpe_bath)(abs_grid) - float(
            PchipInterpolator(q_bath, zpe_bath)(q_data[np.argmin(energy_data)]))
    if kinetic_kind == "wilson":
        inverse_mass = PchipInterpolator(q_data, metric_data)(abs_grid)
        metric = 1 / inverse_mass
    elif kinetic_kind == "relaxed_path":
        derivative = CubicSpline(q_data, path, axis=0)(abs_grid, 1)
        masses = read_gaussian_fchk(RESULTS / "minimum.fchk").masses_amu
        metric = np.sum(masses[None, :, None] * derivative**2, axis=(1, 2))
    else:
        raise ValueError(f"unknown kinetic kind: {kinetic_kind}")
    weight = np.sqrt(metric)
    edge_weight = (weight[1:] + weight[:-1]) / 2
    prefactor = ATOMIC_MASS_UNIT_ANGSTROM2_TO_WAVENUMBER / spacing**2
    offdiagonal = -prefactor / edge_weight
    diagonal = np.zeros(grid_size)
    diagonal[:-1] += prefactor / edge_weight
    diagonal[1:] += prefactor / edge_weight
    diagonal[0] += prefactor / weight[0]
    diagonal[-1] += prefactor / weight[-1]
    hamiltonian = diags((offdiagonal, diagonal + potential * weight, offdiagonal), (-1, 0, 1), format="csr")
    overlap = diags(weight, format="csr")
    return np.sort(eigsh(hamiltonian, M=overlap, k=4, which="SA", tol=1e-10)[0])


def main() -> None:
    cases = {}
    for kinetic in ("wilson", "relaxed_path"):
        for calibrated in (False, True):
            for bath in (False, True):
                name = f'{kinetic}_{"calibrated" if calibrated else "raw"}_{"bath" if bath else "electronic"}'
                values = levels(1200, calibrated, bath, kinetic)
                coarser = levels(600, calibrated, bath, kinetic)
                cases[name] = {
                    "levels_cm": values.tolist(),
                    "splitting_cm": float(values[1]-values[0]),
                    "grid_change_cm": float(abs((values[1]-values[0])-(coarser[1]-coarser[0]))),
                }
    output = {
        "status": "one-coordinate diagnostic; not a multidimensional tunneling result",
        "coordinate": "q=(r(H,O9)-r(H,O8))/2, relaxed electronic valley",
        "kinetic": "Wilson G_qq or relaxed-path induced mass; second-coordinate and bath kinetic couplings omitted",
        "cases": cases,
    }
    (RESULTS / "diagnostic_1d.json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
