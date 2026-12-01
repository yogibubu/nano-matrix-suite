"""Diagnostic ground and single-quantum SAM channels for the hybrid field.

Adjacent local harmonic functions are connected by their analytic Gaussian
overlap. The resulting finite-difference kinetic blocks therefore contain
nonadiabatic derivative couplings without numerically differentiating modes.
This incomplete channel space omits two-quantum states and G_qz operators;
its eigenvalue gaps must not be used as final tunneling predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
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


def harmonic_functions(center, metric, force):
    """Return 14D ground Gaussian and its 14 normalized one-quantum factors."""
    cholesky = np.linalg.cholesky(metric)
    curvature, rotation = eigh(cholesky.T @ force @ cholesky)
    if curvature[0] <= 0:
        raise ValueError("unstable transverse harmonic channel")
    inverse = np.linalg.inv(cholesky)
    alpha = np.sqrt(curvature / (2 * KINETIC_CM))
    rows = np.sqrt(2 * alpha)[:, None] * (rotation.T @ inverse)
    precision = inverse.T @ ((rotation * alpha) @ rotation.T) @ inverse
    frequencies = np.sqrt(2 * KINETIC_CM * curvature)
    return np.asarray(center), precision, rows, frequencies


def adjacent_overlap(left, right):
    """Exact overlaps of Gaussian ground/single-excitation functions."""
    a, precision_a, rows_a, _ = left
    b, precision_b, rows_b, _ = right
    total = precision_a + precision_b
    rhs = precision_a @ a + precision_b @ b
    center = np.linalg.solve(total, rhs)
    covariance = np.linalg.inv(total)
    logdet_a = np.linalg.slogdet(precision_a)[1]
    logdet_b = np.linalg.slogdet(precision_b)[1]
    logdet_total = np.linalg.slogdet(total)[1]
    exponent = -.5 * (a @ precision_a @ a + b @ precision_b @ b
                      - rhs @ center)
    ground = np.exp((logdet_a + logdet_b) / 4
                    + len(a) * np.log(2) / 2 - logdet_total / 2 + exponent)
    mean_a = rows_a @ (center - a)
    mean_b = rows_b @ (center - b)
    result = np.empty((15, 15))
    result[0, 0] = ground
    result[1:, 0] = ground * mean_a
    result[0, 1:] = ground * mean_b
    result[1:, 1:] = ground * (rows_a @ covariance @ rows_b.T
                              + np.outer(mean_a, mean_b))
    return result


def solve_channels(q, electronic, metric, bath, parities, *,
                   channel_count, outer, step):
    """Sparse coupled-channel DVR with symmetry-related well functions."""
    grid = np.arange(-outer + step, outer - step / 2, step)
    if not np.allclose(grid, -grid[::-1], atol=1e-12):
        raise ValueError("DVR grid must have exact inversion parity")
    scalar = PchipInterpolator(q, electronic)
    mass = PchipInterpolator(q, metric)
    last_q = q[-1]
    edge_slope = float(scalar.derivative()(last_q))
    if edge_slope <= 0:
        raise ValueError("outer wall does not rise")
    local = []
    for coordinate in grid:
        radius = abs(coordinate)
        if radius <= last_q:
            base = float(scalar(radius))
            g = float(mass(radius))
            index = min(int(round(radius / (q[1] - q[0]))), len(q) - 1)
            mode = bath[index]
        else:
            base = float(electronic[-1] + edge_slope * (radius - last_q))
            g = float(metric[-1])
            mode = bath[-1]
        if coordinate < 0:
            center, precision, rows, frequencies = mode
            mode = (parities * center,
                    parities[:, None] * precision * parities[None, :],
                    rows * parities[None, :], frequencies)
        local.append((base, g, mode))
    n = len(grid)
    kinetic = np.empty(n + 1)
    for i in range(n + 1):
        midpoint = abs(-outer + (i + .5) * step)
        kinetic[i] = KINETIC_CM * float(mass(min(midpoint, last_q))) / step**2
    rows, columns, values = [], [], []
    for site, (base, _, mode) in enumerate(local):
        frequencies = mode[3]
        levels = np.r_[0, frequencies[:channel_count-1]]
        diagonal = base + frequencies.sum() / 2 + kinetic[site] + kinetic[site+1]
        for state in range(channel_count):
            index = site * channel_count + state
            rows.append(index); columns.append(index)
            values.append(diagonal + levels[state])
        if site + 1 == n:
            continue
        overlap = adjacent_overlap(mode, local[site+1][2])[:channel_count,
                                                              :channel_count]
        if np.linalg.norm(overlap @ overlap.T - np.eye(channel_count), ord=2) > .2:
            raise ValueError(f"adjacent transverse functions change too rapidly at {site}")
        block = -kinetic[site+1] * overlap
        for left_state in range(channel_count):
            for right_state in range(channel_count):
                row = site * channel_count + left_state
                column = (site+1) * channel_count + right_state
                value = float(block[left_state, right_state])
                rows.extend((row, column)); columns.extend((column, row))
                values.extend((value, value))
    matrix = coo_matrix((values, (rows, columns)),
                        shape=(n * channel_count,) * 2).tocsr()
    levels, vectors = eigsh(matrix, k=2, which="SA", tol=1e-9)
    order = np.argsort(levels)
    levels, vectors = levels[order], vectors[:, order]
    # The eigenvalue gap is gauge invariant; well-exchange parity is certified
    # independently by the exactly mirrored local basis and potential.
    return {"channel_count": channel_count, "outer_angstrom": outer,
            "grid_step_angstrom": step, "levels_cm": levels.tolist(),
            "splitting_cm": float(levels[1]-levels[0]),
            "matrix_dimension": n * channel_count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--adiabatic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.adiabatic.read_text())
    saved = np.load(args.field)
    pes = PublishedPES(args.library)
    saddle = saved["saddle_geometry_angstrom"]
    definition = read_gic_definition_from_xyzin(DEFINITION)
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    mode_map = saved["mode_map"]
    reference = evaluate_gic_values(definition, coordinates_angstrom=saddle)[selected]
    f2_normal = internal_jet(
        pes, definition, selected, saddle, mode_map, np.eye(15),
        reference, pes.evaluate(saddle))[3]
    chart = SymmetryPairedHybridChart(
        definition, selected, saddle, mode_map, f2_normal, SYMBOLS)
    if not np.allclose(chart.bath, saved["bath"], atol=1e-8):
        raise ValueError("hybrid chart differs from saved fit")
    q = np.asarray(raw["q_angstrom"])
    keep = q <= 1.60000001
    q = q[keep]
    electronic = np.asarray(raw["electronic_potential_cm"])[keep]
    metric = np.asarray(raw["effective_metric_inverse_amu"])[keep]
    relaxed = np.asarray(raw["relaxed_sam_coordinates"])[keep]
    local_field = saved["f2"], saved["f3"], saved["f4"]
    bath = []
    prior = saddle
    inverse_mass = 1 / np.repeat(MASSES, 3)
    for coordinate, center in zip(q, relaxed, strict=True):
        y = np.r_[coordinate, center]
        xyz = chart.realize(y, start_geometry=prior)
        force = joined_field(y, saved["minimum_hybrid_coordinates"],
                             saved["parity"], local_field, saved["gradient0"],
                             saved["powers"], saved["coefficients_cm"],
                             saved["scales"],
                             float(saved["seam_width_angstrom"]))[2][1:, 1:]
        b = chart.b(xyz)[1:]
        g = (b * inverse_mass) @ b.T
        bath.append(harmonic_functions(center, g, force))
        prior = xyz
    parities = saved["parity"][1:]
    adjacent_ground = [adjacent_overlap(a, b)[0, 0]
                       for a, b in zip(bath[:-1], bath[1:])]
    print("neighbor ground overlap range", min(adjacent_ground),
          max(adjacent_ground), flush=True)
    calculations = [solve_channels(q, electronic, metric, bath, parities,
                                   channel_count=count, outer=outer, step=.025)
                    for count in (1, 5, 15)
                    for outer in (1.8, 2.0)]
    result = {
        "schema": "matrix.pdvci.malonaldehyde.hybrid_nonadiabatic_channels.v1",
        "prediction_valid": False,
        "model": "primitive LAM with all 14 in-plane harmonic SAM",
        "channels": "ground and first one-quantum excitation of each SAM",
        "kinetic_coupling": "analytic overlap of neighboring 14D Gaussian transverse states",
        "omissions": "two-quantum SAM channels, nonadiabatic out-of-plane modes, and explicit G_qz derivative operators",
        "adjacent_ground_overlap_range": [min(adjacent_ground), max(adjacent_ground)],
        "channel_convergence_failure_cm": abs(calculations[-1]["splitting_cm"]
                                             - calculations[-3]["splitting_cm"]),
        "calculations": calculations,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(calculations, indent=2))


if __name__ == "__main__":
    main()
