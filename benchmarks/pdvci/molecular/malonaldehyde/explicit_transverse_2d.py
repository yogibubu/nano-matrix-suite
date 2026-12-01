"""Two-coordinate tunneling with the leading even transverse TS mode.

The Qim and Q5 kinetic energy is represented with a symmetric finite-element
metric. The other 19 TS modes are harmonically eliminated at every acquired
Qim point. Their local zero-point energy enters once, while Q5 is quantized
explicitly. This is a quadratic transverse model, not the full 21D PES.
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

from symmetric_qim_dvr import HERE, RESULTS, acquired_points


KINETIC_CM = 16.857629206
HARTREE_TO_CM = 219474.6313705
ANGSTROM_PER_BOHR = .529177210903


def path_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q, electronic = acquired_points()
    records = []
    for value in q:
        point = HERE / f"Q{value:.5f}"
        records.append((json.loads((point / "optimized.json").read_text()),
                        json.loads((point / "transverse_projected.json").read_text())))
    center = np.asarray([row[0]["bath_coordinates"][3] for row in records])
    stiffness = np.asarray([row[1]["one_explicit_transverse"]
                            ["active_relaxed_hessian_hartree_per_bohr2_amu"][0][0]
                            for row in records])
    inactive_zpe = np.asarray([row[1]["one_explicit_transverse"]
                               ["inactive_harmonic_zpe_cm"] for row in records])
    if np.any(stiffness <= 0):
        raise ValueError("active transverse mode is unstable along the path")
    return q, electronic, center, stiffness, inactive_zpe


def _spline(q: np.ndarray, values: np.ndarray) -> CubicSpline:
    return CubicSpline(q, values, bc_type=((1, 0.0), "natural"))


def solve_2d(q: np.ndarray, electronic: np.ndarray, center: np.ndarray,
             stiffness: np.ndarray, inactive_zpe: np.ndarray, *,
             qmax: float, transverse_halfwidth: float,
             nq: int, nt: int, include_path_metric: bool = True,
             electronic_surface: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
             metric_surface: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
             bath_zpe_surface: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
             diagnostic_region: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> dict:
    if qmax > q[-1] + 1e-9 or nq < 10 or nt < 10:
        raise ValueError("invalid two-dimensional grid")
    q_grid = np.linspace(-qmax, qmax, nq + 1)
    t_grid = np.linspace(-transverse_halfwidth, transverse_halfwidth, nt + 1)
    hq, ht = float(q_grid[1] - q_grid[0]), float(t_grid[1] - t_grid[0])
    cell_mass = hq * ht
    n_i, n_j = nq - 1, nt - 1
    count = n_i * n_j
    eq = _spline(q, electronic)
    sq = _spline(q, center)
    kq = _spline(q, stiffness)
    zq = _spline(q, inactive_zpe)

    def identifier(i: int, j: int) -> int | None:
        if i <= 0 or i >= nq or j <= 0 or j >= nt:
            return None
        return (i - 1) * n_j + (j - 1)

    # Linear triangular finite elements; the metric follows from
    # s = s0(q) + t. The Jacobian is exactly one and A is positive definite.
    gradients = (
        np.array([[-1 / hq, 0], [1 / hq, -1 / ht], [0, 1 / ht]]),
        np.array([[0, -1 / ht], [1 / hq, 0], [-1 / hq, 1 / ht]]),
    )
    rows, columns, values = [], [], []
    mass_weights = np.zeros(count)
    if metric_surface is not None:
        cell_metrics = metric_surface(
            (q_grid[:-1] + q_grid[1:]) / 2,
            (t_grid[:-1] + t_grid[1:]) / 2,
        )
        if cell_metrics.shape != (nq, nt, 2, 2):
            raise ValueError("embedded metric has wrong shape")
    for i in range(nq):
        midpoint = (q_grid[i] + q_grid[i + 1]) / 2
        slope = float(sq(abs(midpoint), 1)) * (1 if midpoint >= 0 else -1)
        if not include_path_metric:
            slope = 0.0
        metric = np.array([[1., -slope], [-slope, 1. + slope * slope]])
        for j in range(nt):
            if metric_surface is not None:
                covariant = cell_metrics[i, j]
                determinant = float(np.linalg.det(covariant))
                if determinant <= 0:
                    raise ValueError("embedded metric is not positive definite")
                area_factor = np.sqrt(determinant)
                metric = np.linalg.inv(covariant)
            else:
                area_factor = 1.
            element_matrices = tuple(
                KINETIC_CM * cell_mass * area_factor / 2
                * (grad @ metric @ grad.T) for grad in gradients
            )
            triangles = (
                ((i, j), (i + 1, j), (i + 1, j + 1)),
                ((i, j), (i + 1, j + 1), (i, j + 1)),
            )
            for nodes, element in zip(triangles, element_matrices, strict=True):
                mapped = tuple(identifier(*node) for node in nodes)
                for a, source in enumerate(mapped):
                    if source is None:
                        continue
                    mass_weights[source] += cell_mass * area_factor / 6
                    for b, target in enumerate(mapped):
                        if target is None:
                            continue
                        rows.append(source)
                        columns.append(target)
                        values.append(float(element[a, b]))
    kinetic = coo_matrix((values, (rows, columns)), shape=(count, count)).tocsr()
    kinetic = .5 * (kinetic + kinetic.T)
    # The diagonal used to triangulate each rectangle has no physical meaning.
    # Average it with its reflected counterpart to preserve the exact C2
    # symmetry of the two wells at every finite grid spacing.
    reflected = np.arange(count).reshape(n_i, n_j)[::-1, :].reshape(-1)
    kinetic = .5 * (kinetic + kinetic[reflected, :][:, reflected])
    mass_weights = .5 * (mass_weights + mass_weights[reflected])

    interior_q = q_grid[1:-1]
    interior_t = t_grid[1:-1]
    abs_q = abs(interior_q)
    if electronic_surface is None:
        transverse = .5 * (kq(abs_q)[:, None] / ANGSTROM_PER_BOHR**2) * interior_t[None, :]**2
        potential = eq(abs_q)[:, None] + HARTREE_TO_CM * transverse
    else:
        potential = electronic_surface(abs_q, interior_t)
        if potential.shape != (len(abs_q), len(interior_t)):
            raise ValueError("electronic transverse surface has wrong shape")
    if bath_zpe_surface is None:
        potential += zq(abs_q)[:, None]
    else:
        correction = bath_zpe_surface(abs_q, interior_t)
        if correction.shape != potential.shape or not np.all(np.isfinite(correction)):
            raise ValueError("bath ZPE surface has invalid shape or values")
        potential += correction
    # The actual valley minimum can lie between acquired grid points. Remove
    # a uniform offset; only level differences matter.
    potential -= float(np.min(potential))
    if np.min(potential) < -1e-5:
        raise ValueError("interpolated potential has an unphysical negative dip")
    hamiltonian = kinetic + diags(mass_weights * potential.reshape(-1), format="csr")
    overlap = diags(mass_weights, format="csr")
    energies, vectors = eigsh(hamiltonian, M=overlap, k=4,
                              sigma=0, which="LM", tol=2e-9)
    order = np.argsort(energies)
    energies, vectors = energies[order], vectors[:, order]
    parity = []
    for index in range(4):
        wavefunction = vectors[:, index].reshape(n_i, n_j)
        parity.append(float(np.sum(mass_weights.reshape(n_i, n_j)
                                   * wavefunction * wavefunction[::-1, :])))
    if parity[0] < .99 or parity[1] > -.99:
        raise ValueError(f"ground tunneling doublet lacks even/odd parity: {parity[:2]}")
    ground_probability = (mass_weights.reshape(n_i, n_j)
                          * vectors[:, 0].reshape(n_i, n_j)**2)
    probability_diagnostics = {
        "transverse_abs_gt_0p4": float(ground_probability[:, abs(interior_t) > .4].sum()),
        "transverse_abs_gt_1p2": float(ground_probability[:, abs(interior_t) > 1.2].sum()),
        "q_abs_gt_0p6_and_transverse_gt_0p4": float(
            ground_probability[np.ix_(abs(interior_q) > .6,
                                      interior_t > .4)].sum()),
        "q_abs_gt_0p6": float(ground_probability[abs(interior_q) > .6].sum()),
    }
    if diagnostic_region is not None:
        region = diagnostic_region(abs_q, interior_t)
        if region.shape != ground_probability.shape:
            raise ValueError("diagnostic region has invalid shape")
        probability_diagnostics["excluded_bath_region"] = float(
            ground_probability[region].sum())
    return {
        "qmax": qmax, "transverse_halfwidth": transverse_halfwidth,
        "q_intervals": nq, "transverse_intervals": nt,
        "include_path_metric": include_path_metric,
        "embedded_relaxed_bath_metric": metric_surface is not None,
        "levels_cm": energies.tolist(),
        "parity_expectations": parity,
        "splitting_cm": float(energies[1] - energies[0]),
        "path_slope_max": float(np.max(abs(sq(abs_q, 1)))),
        "ground_probability_diagnostics": probability_diagnostics,
    }


def main() -> None:
    q, electronic, center, stiffness, inactive_zpe = path_data()
    calculations = []
    for nq, nt in ((180, 32), (240, 40)):
        result = solve_2d(q, electronic, center, stiffness, inactive_zpe,
                          qmax=1.2, transverse_halfwidth=.85, nq=nq, nt=nt)
        calculations.append(result)
        print(nq, nt, result["splitting_cm"], result["parity_expectations"][:2],
              flush=True)
    output = {
        "status": "explicit 2D Qim+596 cm-1 transverse harmonic model; 19-mode adiabatic ZPE",
        "method": "symmetric linear triangular finite elements in path-centered transverse coordinate with full induced metric",
        "q_im_sqrt_amu_angstrom": q.tolist(),
        "minimum_pair_even_transverse_coordinate": center.tolist(),
        "relaxed_transverse_curvature_hartree_per_bohr2_amu": stiffness.tolist(),
        "inactive_19_mode_zpe_cm": inactive_zpe.tolist(),
        "calculations": calculations,
    }
    (RESULTS / "explicit_transverse_2d.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
