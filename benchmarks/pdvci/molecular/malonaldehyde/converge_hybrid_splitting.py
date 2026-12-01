"""Converge the adiabatic splitting without extrapolating the fitted PES."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from hybrid_lam_sam_splitting import variable_metric_dvr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    q = np.asarray(raw["q_angstrom"])
    keep = q <= 1.60000001
    q = q[keep]
    energy = np.asarray(raw["electronic_potential_cm"])[keep]
    zpe = np.asarray(raw["bath_zpe_cm"])[keep]
    metric = np.asarray(raw["effective_metric_inverse_amu"])[keep]
    effective = energy + zpe
    effective -= effective.min()
    slope = float(PchipInterpolator(q, effective).derivative()(q[-1]))
    if slope <= 0 or effective[-1] <= effective.min():
        raise ValueError("no rising outer wall to continue")
    calculations = []
    for outer in (1.7, 1.8, 1.9, 2.0):
        extended_q = np.r_[q, np.arange(q[-1] + 0.025, outer + 1e-8, 0.025)]
        tail = extended_q[len(q):] - q[-1]
        extended_potential = np.r_[effective, effective[-1] + slope * tail]
        extended_metric = np.r_[metric, np.full(len(tail), metric[-1])]
        for points in (500, 1000):
            calculations.append(variable_metric_dvr(
                extended_q, extended_potential, extended_metric,
                outer=outer, points=points))
    tail_sensitivity = {}
    for factor in (0.5, 1.0, 2.0):
        outer = 2.0
        extended_q = np.r_[q, np.arange(q[-1] + 0.025, outer + 1e-8, 0.025)]
        tail = extended_q[len(q):] - q[-1]
        extended_potential = np.r_[effective, effective[-1] + factor * slope * tail]
        extended_metric = np.r_[metric, np.full(len(tail), metric[-1])]
        tail_sensitivity[str(factor)] = variable_metric_dvr(
            extended_q, extended_potential, extended_metric,
            outer=outer, points=1000)["splitting_cm"]
    result = {
        "schema": "matrix.pdvci.malonaldehyde.hybrid_lam_sam_adiabatic_convergence.v1",
        "sam_included": 14,
        "sam_treatment": "adiabatic relaxation and all transverse harmonic ZPE",
        "nonadiabatic_sam_channels_included": False,
        "fitted_surface_last_q_angstrom": float(q[-1]),
        "outer_continuation": "linear rising wall matched to the fitted effective potential and its derivative at 1.6 angstrom; constant endpoint kinetic metric",
        "edge_effective_potential_cm": float(effective[-1]),
        "edge_slope_cm_per_angstrom": slope,
        "calculations": calculations,
        "outer_wall_slope_sensitivity_cm": tail_sensitivity,
        "converged_adiabatic_splitting_cm": calculations[-1]["splitting_cm"],
        "last_outer_change_cm": (calculations[-1]["splitting_cm"]
                                 - calculations[-3]["splitting_cm"]),
        "last_grid_change_cm": (calculations[-1]["splitting_cm"]
                                - calculations[-2]["splitting_cm"]),
        "interpretation": "An adiabatic all-SAM diagnostic, not the full 15-mode PDVCI tunneling splitting.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "converged_adiabatic_splitting_cm", "last_outer_change_cm",
        "last_grid_change_cm", "interpretation")}, indent=2))


if __name__ == "__main__":
    main()
