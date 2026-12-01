"""Adiabatic 1D splitting with the complete fourteen-mode harmonic SAM bath.

The connected PES is the symmetry-paired primitive-LAM/local-SAM fit. This
calculation retains all SAM in transverse minimization, the local ZPE, and
the constrained kinetic metric. It does not include nonadiabatic SAM channels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from decompose_high_level_bath_zpe import MASSES
from fit_minimum_path_field import DEFINITION, internal_jet
from hybrid_lam_sam import SymmetryPairedHybridChart
from minimum_quartic_dvr import PublishedPES
from paired_hybrid_field import joined_field
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import evaluate_gic_values
from symmetric_qim_dvr import KINETIC_CM


SYMBOLS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")


def variable_metric_dvr(q, potential, metric, *, outer, points):
    """Dirichlet DVR for -d/dq[K(q)d/dq]+V(q), with K=16.8576 G_eff."""
    grid = np.linspace(-outer, outer, points + 2)[1:-1]
    h = grid[1] - grid[0]
    v = PchipInterpolator(q, potential)(abs(grid))
    g = PchipInterpolator(q, metric)(abs(grid))
    if np.min(g) <= 0:
        raise ValueError("nonpositive effective transfer metric")
    midpoint = np.linspace(-outer + h / 2, outer - h / 2, points + 1)
    k_half = KINETIC_CM * PchipInterpolator(q, metric)(abs(midpoint))
    diagonal = (k_half[:-1] + k_half[1:]) / h**2 + v
    off = -k_half[1:-1] / h**2
    hamiltonian = diags((off, diagonal, off), (-1, 0, 1), format="csr")
    levels, vectors = eigsh(hamiltonian, k=4, which="SA", tol=1e-10)
    order = np.argsort(levels)
    levels, vectors = levels[order], vectors[:, order]
    parity = np.asarray([vectors[:, i] @ vectors[::-1, i] for i in range(4)])
    if parity[0] < 0.999 or parity[1] > -0.999:
        raise ValueError("lowest doublet does not have even/odd parity")
    return {"outer_angstrom": outer, "grid_points": points,
            "levels_cm": levels.tolist(),
            "splitting_cm": float(levels[1] - levels[0]),
            "parity_expectations": parity.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--field", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pes = PublishedPES(args.library)
    saved = np.load(args.field)
    saddle = saved["saddle_geometry_angstrom"]
    definition = read_gic_definition_from_xyzin(DEFINITION)
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    mode_map = saved["mode_map"]
    reference = evaluate_gic_values(
        definition, coordinates_angstrom=saddle)[selected]
    saddle_energy = pes.evaluate(saddle)
    f2_normal = internal_jet(
        pes, definition, selected, saddle, mode_map, np.eye(15),
        reference, saddle_energy)[3]
    chart = SymmetryPairedHybridChart(
        definition, selected, saddle, mode_map, f2_normal, SYMBOLS)
    if not np.allclose(chart.bath, saved["bath"], atol=1e-8):
        raise ValueError("saved and reconstructed SAM coordinates disagree")
    local = saved["f2"], saved["f3"], saved["f4"]
    origin = saved["minimum_hybrid_coordinates"]
    parity = saved["parity"]
    seam_width = float(saved["seam_width_angstrom"])

    def field(y):
        return joined_field(y, origin, parity, local, saved["gradient0"],
                            saved["powers"], saved["coefficients_cm"],
                            saved["scales"], seam_width)

    positive_q = np.linspace(0, 1.65, 67)
    potential, metric, bath_zpe, relaxed_sam = [], [], [], []
    previous_z = np.zeros(14)
    previous_xyz = saddle
    start = 0
    if args.output.exists():
        earlier = json.loads(args.output.read_text())
        old_q = np.asarray(earlier["q_angstrom"])
        if (earlier.get("schema") == "matrix.pdvci.malonaldehyde.hybrid_lam_sam_adiabatic.v1"
                and len(old_q) <= len(positive_q)
                and np.allclose(old_q, positive_q[:len(old_q)], atol=1e-12)):
            start = len(old_q)
            potential = earlier["electronic_potential_cm"]
            metric = earlier["effective_metric_inverse_amu"]
            bath_zpe = earlier["bath_zpe_cm"]
            relaxed_sam = earlier["relaxed_sam_coordinates"]
            if start:
                previous_z = np.asarray(relaxed_sam[-1])
                previous_xyz = chart.realize(
                    np.r_[positive_q[start-1], previous_z],
                    start_geometry=saddle)
    inverse_mass = 1 / np.repeat(MASSES, 3)
    for q in positive_q[start:]:
        def objective(z):
            y = np.r_[q, z]
            energy, gradient, _ = field(y)
            return energy, gradient[1:]
        optimum = minimize(objective, previous_z, jac=True,
                           method="BFGS", options={"gtol": 1e-7, "maxiter": 100})
        if np.linalg.norm(objective(optimum.x)[1]) > 1e-2:
            raise RuntimeError(
                f"SAM relaxation did not converge at q={q:.4f}: "
                f"{optimum.message}; gradient={np.linalg.norm(objective(optimum.x)[1]):.4g}; "
                f"|z|={np.linalg.norm(optimum.x):.4g}")
        y = np.r_[q, optimum.x]
        energy, _, hessian = field(y)
        xyz = chart.realize(y, start_geometry=previous_xyz)
        b = chart.b(xyz)
        g = (b * inverse_mass) @ b.T
        g_bath = g[1:, 1:]
        g_effective = g[0, 0] - g[0, 1:] @ np.linalg.solve(g_bath, g[1:, 0])
        if g_effective <= 0:
            raise ValueError(f"effective transfer metric is not positive at q={q:.4f}")
        eigenvalues = np.linalg.eigvalsh(
            np.linalg.cholesky(g_bath).T @ hessian[1:, 1:]
            @ np.linalg.cholesky(g_bath))
        if np.min(eigenvalues) <= 0:
            raise ValueError(f"unstable transverse mode at q={q:.4f}")
        zpe = float(np.sum(np.sqrt(2 * KINETIC_CM * eigenvalues)) / 2)
        potential.append(float(energy))
        metric.append(float(g_effective))
        bath_zpe.append(zpe)
        relaxed_sam.append(optimum.x.tolist())
        previous_z, previous_xyz = optimum.x, xyz
    potential = np.asarray(potential)
    metric = np.asarray(metric)
    bath_zpe = np.asarray(bath_zpe)
    effective = potential + bath_zpe
    effective -= effective.min()
    calculations = [variable_metric_dvr(positive_q, effective, metric,
                    outer=outer, points=points)
                    for outer in (1.45, 1.55, 1.65)
                    for points in (500, 1000)]
    result = {
        "schema": "matrix.pdvci.malonaldehyde.hybrid_lam_sam_adiabatic.v1",
        "model": "one primitive SALC-I LAM and all fourteen harmonic SAM",
        "sam_included": 14,
        "sam_treatment": "adiabatic relaxation plus complete transverse harmonic ZPE",
        "kinetic": "coordinate-dependent Schur complement of the full 15x15 G matrix",
        "nonadiabatic_sam_channels_included": False,
        "q_angstrom": positive_q.tolist(),
        "electronic_potential_cm": potential.tolist(),
        "bath_zpe_cm": bath_zpe.tolist(),
        "effective_metric_inverse_amu": metric.tolist(),
        "relaxed_sam_coordinates": relaxed_sam,
        "calculations": calculations,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"sam_included": 14,
                      "electronic_barrier_cm": float(potential[0]-potential.min()),
                      "bath_zpe_change_at_ts_cm": float(bath_zpe[0]-bath_zpe[np.argmin(potential)]),
                      "calculations": calculations}, indent=2))


if __name__ == "__main__":
    main()
