#!/usr/bin/env python3
"""FGR sensitivity audit with composite fundamentals and harmonic FC shapes.

This is a frequency-corrected harmonic proxy. It retains the revDSD Cartesian
Duschinsky map and displacement, but does not use anharmonic vibrational
wavefunctions. It is therefore not the final anharmonic Golden Rule rate.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
sys.path[:0] = [str(path) for path in (REPO / "packages").glob("*/src")]

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.vibronic_rates import harmonic_nonradiative_rate
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel

RESULTS = BASE / "results"
S0_FCHK = RESULTS / "20261022-061632-gdv32-4pyrone_S0_rDSD_D3_def2TZVP_opt_freq/4pyrone_S0_rDSD_D3_def2TZVP.fchk"
T1_FCHK = RESULTS / "20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq/4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq.fchk"
B3_S0_FCHK = RESULTS / "20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2/4pyrone_S0_B3LYP_631plusGd.fchk"
B3_T1_FCHK = RESULTS / "20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2/4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.fchk"


def aligned_model_inputs(s0, t1):
    if not np.array_equal(s0.masses_amu, t1.masses_amu):
        raise ValueError("isotopic masses differ between states")
    masses = s0.masses_amu
    xi = s0.cartesian_coordinates_bohr.copy()
    xf = t1.cartesian_coordinates_bohr.copy()
    xi -= np.average(xi, axis=0, weights=masses)
    xf -= np.average(xf, axis=0, weights=masses)
    left, _, right = np.linalg.svd((xf * masses[:, None]).T @ xi)
    rotation = left @ np.diag([1.0, 1.0, np.linalg.det(left @ right)]) @ right
    xf = xf @ rotation
    ui = gaussian_cartesian_modes_to_mass_weighted(s0.normal_modes, masses)
    uf = gaussian_cartesian_modes_to_mass_weighted(t1.normal_modes, masses)
    uf = np.einsum("tac,cd->tad", uf.reshape(-1, len(masses), 3), rotation).reshape(27, -1)
    j = uf @ ui.T
    k = np.sqrt(CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM * (uf @ (np.sqrt(masses)[:, None] * (xi - xf)).ravel())
    return j, k, xi, xf, ui, uf


def make_model(s0, t1, frequencies_s0, frequencies_t1, gap_cm, geometry):
    j, k, xi, xf, ui, uf = geometry
    displacement = np.sqrt(frequencies_t1) * k
    return HarmonicVibronicModel(
        np.asarray(frequencies_s0), np.asarray(frequencies_t1), j, displacement,
        float(gap_cm), np.zeros(3), np.zeros((3, 27)),
        provenance={
            "coordinate_model": "revDSD Cartesian mass-weighted modes with Eckart alignment",
            "frequency_model": "revDSD harmonic" if np.array_equal(frequencies_s0, s0.harmonic_frequencies_cm)
                else "revDSD harmonic + B3LYP variational fundamental shifts",
            "anharmonic_wavefunctions": False,
            "rate_status": "frequency-corrected harmonic proxy; not a full anharmonic FGR result",
        },
    )


def main():
    s0 = read_gaussian_fchk(S0_FCHK)
    t1 = read_gaussian_fchk(T1_FCHK)
    b3s0 = read_gaussian_fchk(B3_S0_FCHK)
    b3t1 = read_gaussian_fchk(B3_T1_FCHK)
    composite_s0 = np.asarray(json.loads((RESULTS / "s0_variational_composite_frequencies.json").read_text())["summary"]["composite_frequencies_cm"])
    composite_t1 = np.asarray(json.loads((RESULTS / "t1_composite_frequencies.json").read_text())["composite_frequencies_cm"])
    harmonic_audit = json.loads((RESULTS / "b3lyp_harmonic_fgr_audit.json").read_text())
    geometry = aligned_model_inputs(s0, t1)
    j, k, *_ = geometry
    orthogonality_error = float(np.max(np.abs(j @ j.T - np.eye(27))))
    if orthogonality_error > 2e-3:
        raise ValueError(f"revDSD Cartesian mode map is insufficiently orthogonal: {orthogonality_error}")

    gaps = {
        "paper_b3lyp_reference": float(harmonic_audit["model_inputs"]["electronic_gap_cm"]),
        "b3lyp_minimum_energy_difference": float((b3t1.total_energy_hartree - b3s0.total_energy_hartree) * CM_PER_HARTREE),
        "revdSD_minimum_energy_difference": float((t1.total_energy_hartree - s0.total_energy_hartree) * CM_PER_HARTREE),
    }
    soc_cm = 46.6
    soc_hartree = soc_cm / CM_PER_HARTREE
    sigma_cm = 50.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    frequency_sets = {
        "revdSD_harmonic": (s0.harmonic_frequencies_cm, t1.harmonic_frequencies_cm),
        "revdSD_B3LYP_variational_fundamentals": (composite_s0, composite_t1),
    }
    grids = {
        "dt_0p125_fs": (0.125, 16385),
        "dt_0p0625_fs": (0.0625, 32769),
    }
    results = {}
    for frequency_name, (wi, wf) in frequency_sets.items():
        for gap_name, gap in gaps.items():
            model = make_model(s0, t1, wi, wf, gap, geometry)
            for grid_name, (dt, points) in grids.items():
                result = harmonic_nonradiative_rate(
                    model, [soc_hartree, 0.0, 0.0], channel_weights=[1.0, 0.0, 0.0],
                    kind="emission", method="TD", gaussian_sigma_cm=sigma_cm,
                    time_step_fs=dt, time_points=points, tail_tolerance=1e-5,
                )
                results[f"{frequency_name}__{gap_name}__{grid_name}"] = {
                    "rate_s-1": result["rate_s_1"],
                    "mismatch_density_au2_cm": result["coupling_density_hartree2_per_cm"],
                    "rate_diagnostics": result["diagnostics"],
                }
                print(f"{frequency_name} | {gap_name} | {grid_name}: {result['rate_s_1']:.9e} s-1", flush=True)

    report = {
        "schema": "matrix.sati.4pyrone_composite_frequency_fgr_proxy.v1",
        "status": "frequency-corrected harmonic proxy; not full anharmonic FGR",
        "direction": "T1 -> S0, T=0 K",
        "SOC_assumption_cm-1": soc_cm,
        "gaussian_FWHM_cm-1": 50.0,
        "gaussian_sigma_cm-1": sigma_cm,
        "Duschinsky_cartesian_orthogonality_error": orthogonality_error,
        "dimensionless_displacement_norm": float(np.linalg.norm(np.sqrt(composite_t1) * k)),
        "gap_definitions_cm-1": gaps,
        "frequency_sets": list(frequency_sets),
        "time_grids": {name: {"time_step_fs": dt, "time_points": points, "window_fs": dt * (points - 1)}
            for name, (dt, points) in grids.items()},
        "calculations": results,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK)
        },
        "limitations": [
            "all vibrational wavefunctions are harmonic; only frequencies are replaced by composite fundamentals",
            "literature constant SOC is used; no geometry-dependent SOC or derivatives",
            "this proxy does not represent polyad mixing or multimode anharmonic transitions",
            "the reported gap choices are sensitivity cases, not an adjudication of the physical gap",
        ],
    }
    (RESULTS / "composite_frequency_fgr_proxy.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Duschinsky orthogonality error: {orthogonality_error:.3e}")
    print("Saved results/composite_frequency_fgr_proxy.json")


if __name__ == "__main__":
    main()
