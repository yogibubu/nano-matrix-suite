#!/usr/bin/env python3
"""Audit genuine anharmonic active-block overlaps with full revDSD Duschinsky."""
from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(path) for path in (ROOT / "packages").glob("*/src")]

from composite_frequency_fgr_proxy import (
    B3_S0_FCHK, B3_T1_FCHK, S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs,
)
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity import SAMVPT2Field
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import (
    embed_variational_states, harmonic_overlap_matrix,
    project_anharmonic_potential, solve_quartic_variational, variational_vibronic_transitions,
)


def projected_field(b3, rev, logpath, active):
    """Acquire an in-plane source model and project its complete declared polynomial."""
    qff = read_gaussian_reduced_normal_qff(logpath)
    masses = b3.masses_amu
    if not np.array_equal(masses, rev.masses_amu):
        raise ValueError("source and target isotope/atom order differs")
    bx = b3.cartesian_coordinates_bohr - np.average(b3.cartesian_coordinates_bohr, axis=0, weights=masses)
    rx = rev.cartesian_coordinates_bohr - np.average(rev.cartesian_coordinates_bohr, axis=0, weights=masses)
    u, _, vt = np.linalg.svd((rx*masses[:, None]).T @ bx)
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u@vt)]) @ vt
    source_modes = gaussian_cartesian_modes_to_mass_weighted(b3.normal_modes, masses).reshape(27, -1, 3)
    target_modes = gaussian_cartesian_modes_to_mass_weighted(rev.normal_modes, masses).reshape(27, -1, 3)
    target_modes = np.einsum("mac,cd->mad", target_modes, rotation)
    _, _, axes = np.linalg.svd(bx*np.sqrt(masses[:, None]))
    normal = axes[-1]
    source_leak = np.sum((source_modes @ normal)**2, axis=1)
    target_leak = np.sum((target_modes @ normal)**2, axis=1)
    if np.any(target_leak[active] > 1e-5):
        raise ValueError("selected target modes leave the molecular plane")
    source = np.flatnonzero((source_leak < 1e-5) & (np.asarray(qff.harmonic_frequencies_cm) > 0))
    position = {int(mode): local for local, mode in enumerate(source)}
    cubic = np.zeros((len(source),)*3)
    quartic = np.zeros((len(source),)*4)
    for entries, tensor in ((qff.cubic_cm, cubic), (qff.quartic_cm, quartic)):
        for key, value in entries.items():
            if all(mode in position for mode in key):
                for row in set(permutations(tuple(position[mode] for mode in key))):
                    tensor[row] = value
    frequencies = np.asarray(qff.harmonic_frequencies_cm)[source]
    field = SAMVPT2Field(frequencies, cubic, quartic, quartic_coverage="semidiagonal_model")
    overlap = source_modes[source].reshape(len(source), -1) @ target_modes[active].reshape(len(active), -1).T
    transform = np.sqrt(frequencies)[:, None] * overlap / np.sqrt(rev.harmonic_frequencies_cm[active])[None, :]
    projected = project_anharmonic_potential(field, rev.harmonic_frequencies_cm[active], transform)
    return projected, dict(source_inplane_modes_1based=(source+1).tolist(),
                           target_active_modes_1based=(np.array(active)+1).tolist(),
                           source_from_target_dimensionless=transform,
                           mode_subspace_singular_values=np.linalg.svd(overlap, compute_uv=False),
                           source_quartic_coverage="printed semidiagonal polynomial, unprinted source terms zero",
                           coordinate_transport="mass-weighted Eckart alignment and dimensionless tangent projection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-s0", type=int, nargs="+", default=[23])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--initial-cutoff", type=int, default=24)
    parser.add_argument("--levels", type=int, default=19)
    parser.add_argument("--output", type=Path, default=RESULTS / "variational_overlap_mode23.json")
    args = parser.parse_args()
    s0 = read_gaussian_fchk(S0_FCHK)
    t1 = read_gaussian_fchk(T1_FCHK)
    b0 = read_gaussian_fchk(B3_S0_FCHK)
    b1 = read_gaussian_fchk(B3_T1_FCHK)
    active0 = np.array(args.active_s0, int)-1
    if np.any(active0 < 0) or np.any(active0 >= 27) or len(np.unique(active0)) != len(active0):
        parser.error("unique S0 mode indices from 1 to 27 required")
    j, k, *_ = aligned_model_inputs(s0, t1)
    rows, columns = linear_sum_assignment(-abs(j[:, active0]))
    active1 = rows[np.argsort(columns)]
    gap = json.loads((RESULTS/'b3lyp_harmonic_fgr_audit.json').read_text())["model_inputs"]["electronic_gap_cm"]
    model = HarmonicVibronicModel(
        s0.harmonic_frequencies_cm, t1.harmonic_frequencies_cm, j,
        np.sqrt(t1.harmonic_frequencies_cm)*k, gap, np.zeros(3), np.zeros((3, 27)),
    )
    f0, transport0 = projected_field(b0, s0, B3_S0_FCHK.parent/'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log', active0)
    f1, transport1 = projected_field(b1, t1, B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log', active1)
    initial = solve_quartic_variational(f1, maximum_total_quanta=args.initial_cutoff, level_count=1)
    initial_larger = solve_quartic_variational(f1, maximum_total_quanta=args.initial_cutoff+8, level_count=1)
    initial = embed_variational_states(initial, t1.harmonic_frequencies_cm, active1)
    reports = []
    for cutoff in args.cutoffs:
        final = solve_quartic_variational(f0, maximum_total_quanta=cutoff, level_count=args.levels)
        final = embed_variational_states(final, s0.harmonic_frequencies_cm, active0)
        transition = variational_vibronic_transitions(
            model, final, initial, [46.6/CM_PER_HARTREE, 0, 0],
            gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),
            maximum_harmonic_pairs=2_000_000, maximum_grid_entries=8_000_000,
        )
        report = dict(cutoff=cutoff, transitions=transition)
        if len(active0) == 1:
            # In a confining one-dimensional potential, node order supplies the
            # unambiguous harmonic/anharmonic level correspondence.
            ground = np.zeros((1, 27), int)
            levels = np.zeros((args.levels, 27), int)
            levels[:, active0[0]] = np.arange(args.levels)
            harmonic, _ = harmonic_overlap_matrix(model.emission_model(), ground, levels)
            report["harmonic_overlap_strengths"] = abs(harmonic[:, 0])**2
            report["variational_overlap_strengths"] = abs(transition["amplitudes"][0])**2
            report["anharmonic_to_harmonic_strength_ratio"] = np.divide(
                report["variational_overlap_strengths"], report["harmonic_overlap_strengths"],
                out=np.full(args.levels, np.nan), where=report["harmonic_overlap_strengths"] > 0,
            )
        reports.append(report)
        print(f"cutoff {cutoff}: selected partial rate {transition['selected_rate_s_1'][0]:.8e} s-1", flush=True)
    comparisons = []
    for previous, current in zip(reports[:-1], reports[1:]):
        before, after = previous["transitions"], current["transitions"]
        strength_scale = float(np.max(after["strengths_hartree2"]))
        comparisons.append(dict(
            lower_cutoff=previous["cutoff"], upper_cutoff=current["cutoff"],
            maximum_energy_change_cm=float(np.max(abs(np.asarray(after["final_energies_cm"])
                                                       - np.asarray(before["final_energies_cm"])))),
            maximum_strength_change_relative_to_peak=float(np.max(abs(after["strengths_hartree2"]
                                                                       - before["strengths_hartree2"]))/strength_scale)
                if strength_scale > 0 else None,
            selected_partial_rate_relative_change=float(after["selected_rate_s_1"][0]/before["selected_rate_s_1"][0]-1)
                if before["selected_rate_s_1"][0] > 0 else None,
        ))
    output = dict(
        schema="matrix.sati.4pyrone_variational_overlap_audit.v1",
        status="finite active-block overlap audit; no total anharmonic rate claimed",
        active_s0_modes_1based=(active0+1).tolist(), active_t1_modes_1based=(active1+1).tolist(),
        t1_partner_overlap_weights=abs(j[np.ix_(active1, active0)])**2,
        harmonic_model="unmodified revDSD harmonics; composite fundamentals are not reused as H0",
        transport_s0=transport0, transport_t1=transport1,
        initial_ground_energy_change_cm=float(initial_larger.energies_cm[0]
                                             - (initial.energies_cm[0]-0.5*(t1.harmonic_frequencies_cm.sum()-f1.frequencies_cm.sum()))),
        initial_ground_wavefunction_overlap_abs=float(abs(np.vdot(initial_larger.eigenvectors[:len(initial.basis), 0],
                                                                  initial.eigenvectors[:, 0]))),
        runs=reports, cutoff_comparisons=comparisons,
        limitations=["harmonic spectator vacuum only; relaxation through other spectator excitations is not included",
                     "initial active partners selected by maximum modal overlap; full Duschinsky mixing remains in every integral",
                     "only the printed semidiagonal B3LYP potential is available; omitted source terms are zero",
                     "active/spectator anharmonic couplings and larger active spaces require separate convergence",
                     "high-quanta eigenstates and overlap convergence require the reported basis-cutoff comparison"],
        source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK)},
    )
    args.output.write_text(json.dumps(json_safe(output), indent=2, allow_nan=False)+'\n')
    print(f"saved {args.output}")


if __name__ == '__main__':
    main()
