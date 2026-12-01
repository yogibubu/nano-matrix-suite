#!/usr/bin/env python3
"""Prepare 4-pyrone diagonal energy inputs for the general SATI WL FGR API."""
from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path[:0] = [str(path) for path in (ROOT / "packages").glob("*/src")]

from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.vibronic_wang_landau import diagonal_anharmonicity_from_assigned_levels

RESULTS = BASE / "results"
S0_DIR = RESULTS / "20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2"
T1_DIR = RESULTS / "20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2"


def field_for_modes(qff, source_modes):
    frequencies = np.asarray(qff.harmonic_frequencies_cm, float)[source_modes]
    n = len(frequencies)
    modal_index = {int(source): target for target, source in enumerate(source_modes)}
    cubic = np.zeros((n,) * 3)
    quartic = np.zeros((n,) * 4)
    for key, value in qff.cubic_cm.items():
        if all(index in modal_index for index in key):
            for row in set(permutations(tuple(modal_index[index] for index in key))):
                cubic[row] = value
    for key, value in qff.quartic_cm.items():
        if all(index in modal_index for index in key):
            for row in set(permutations(tuple(modal_index[index] for index in key))):
                quartic[row] = value
    scale = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    f2 = np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM) ** 2)
    f3 = cubic / CM_PER_HARTREE * scale[:, None, None] * scale[None, :, None] * scale[None, None, :]
    f4 = (quartic / CM_PER_HARTREE * scale[:, None, None, None] * scale[None, :, None, None]
          * scale[None, None, :, None] * scale[None, None, None, :])
    field = SonicVPT2Input(f2, f3, f4, np.eye(n), np.zeros_like(f3), np.zeros_like(f4), 0.0,
                           quartic_coverage="semidiagonal")
    return frequencies, field


def solve_two_quantum_model(qff, source_modes):
    _, field = field_for_modes(qff, source_modes)
    result = solve_sonic_gvpt2(field, max_quanta=2, max_states=500,
                               resonance_policy="gdv", max_mode_quanta=2)
    x = diagonal_anharmonicity_from_assigned_levels(
        result.states, result.energies_cm, result.fundamentals_cm,
    )
    return x, result.diagnostics


def main():
    s0_qff = read_gaussian_reduced_normal_qff(S0_DIR / "4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log")
    t1_qff = read_gaussian_reduced_normal_qff(T1_DIR / "4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log")
    s0_report = json.loads((RESULTS / "s0_variational_composite_frequencies.json").read_text())
    t1_report = json.loads((RESULTS / "t1_composite_frequencies.json").read_text())
    s0_fundamentals = np.asarray(s0_report["summary"]["composite_frequencies_cm"], float)
    t1_fundamentals = np.asarray(t1_report["composite_frequencies_cm"], float)

    s0_x_b3, s0_solver = solve_two_quantum_model(s0_qff, np.arange(27))
    s0_mapping = {int(key): int(value) for key, value in
                  s0_report["summary"]["mode_mapping_b3lyp0_to_revdsd0"].items()}
    s0_x = np.zeros((27, 27))
    for i in range(27):
        for j in range(27):
            s0_x[s0_mapping[i], s0_mapping[j]] = s0_x_b3[i, j]
    s0_x = np.diag(np.diag(s0_x))

    t1_modes = np.asarray([3, 4, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26])
    t1_x_local, t1_solver = solve_two_quantum_model(t1_qff, t1_modes)
    b3_to_rev = {int(row["b3lyp_mode"]) - 1: int(row["revdsd_mode"]) - 1
                 for row in t1_report["mode_records"]}
    t1_x = np.zeros((27, 27))
    for i, b3_i in enumerate(t1_modes):
        for j, b3_j in enumerate(t1_modes):
            t1_x[b3_to_rev[int(b3_i)], b3_to_rev[int(b3_j)]] = t1_x_local[i, j]
    t1_x = np.diag(np.diag(t1_x))

    s0_rev = read_gaussian_fchk(RESULTS / "20261022-061632-gdv32-4pyrone_S0_rDSD_D3_def2TZVP_opt_freq/4pyrone_S0_rDSD_D3_def2TZVP.fchk")
    s0_b3_zpe = float(s0_report["results"]["targeted4_500"]["zero_point_cm"])
    s0_b3_harmonic_zpe = 0.5 * float(np.sum(s0_qff.harmonic_frequencies_cm))
    s0_zpe = 0.5 * float(np.sum(s0_rev.harmonic_frequencies_cm)) + s0_b3_zpe - s0_b3_harmonic_zpe
    t1_rev = read_gaussian_fchk(RESULTS / "20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq/4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq.fchk")
    t1_zpe = (0.5 * float(np.sum(t1_rev.harmonic_frequencies_cm))
              + float(t1_report["zero_point_corrections_cm"]["total"]))

    report = {
        "schema": "matrix.sati.4pyrone_wang_landau_inputs.v1",
        "model": "composite fundamentals with diagonal overtone anharmonicities fitted from assigned two-quantum GVPT2 levels",
        "limitations": [
            "cross-mode X terms are omitted; polyad eigenvectors are not propagated above two quanta",
            "the QFF is semidiagonal and omitted coefficients are zero",
            "T1 out-of-plane anharmonic coefficients are zero",
            "the production transition strengths must be explicitly identified as harmonic or callback-derived",
        ],
        "s0": {"fundamentals_cm": s0_fundamentals.tolist(), "x_matrix_cm": s0_x.tolist(),
               "zero_point_cm": s0_zpe, "two_quantum_solver": s0_solver},
        "t1": {"fundamentals_cm": t1_fundamentals.tolist(), "x_matrix_cm": t1_x.tolist(),
               "zero_point_cm": t1_zpe, "two_quantum_solver": t1_solver},
    }
    output = RESULTS / "wang_landau_energy_models.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"saved {output}")
    print(f"composite ZPE gap T1-S0: {t1_zpe - s0_zpe:.4f} cm-1")


if __name__ == "__main__":
    main()
