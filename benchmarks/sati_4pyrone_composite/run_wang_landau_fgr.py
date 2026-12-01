#!/usr/bin/env python3
"""Run the general Wang--Landau SATI estimator on the 4-pyrone hybrid model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(path) for path in (ROOT / "packages").glob("*/src")]

from build_wang_landau_inputs import RESULTS
from composite_frequency_fgr_proxy import (
    B3_S0_FCHK, B3_T1_FCHK, S0_FCHK, T1_FCHK, aligned_model_inputs,
)
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sentinel.quantum_rewl_checkpoint import (
    load_quantum_rewl_checkpoint,
    save_quantum_rewl_checkpoint,
)
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_wang_landau import wang_landau_nonradiative_rate


def json_safe(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, complex):
        if abs(value.imag) <= 1e-12 * max(1.0, abs(value.real)):
            return float(value.real)
        return {"real": float(value.real), "imag": float(value.imag)}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptation-steps", type=int, default=2_000_000)
    parser.add_argument("--measurement-steps", type=int, default=1_000_000)
    parser.add_argument("--energy-bins", type=int, default=4096)
    parser.add_argument("--observable-stride", type=int, default=128)
    parser.add_argument("--sampling-profile-floor", type=float, default=1e-3)
    parser.add_argument("--profile-tail-relative-tolerance", type=float, default=0.0)
    parser.add_argument("--multi-quantum-move-probability", type=float, default=0.0)
    parser.add_argument("--estimator", choices=("wang_landau", "occupation_importance"), default="wang_landau")
    parser.add_argument("--importance-samples", type=int, default=10000)
    parser.add_argument("--importance-replicas", type=int, default=8)
    parser.add_argument("--proposal-scale", type=float, default=None)
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--ladders", type=int, default=4)
    parser.add_argument("--seed", type=int, default=61453)
    parser.add_argument("--target-log-factor", type=float, default=0.01)
    parser.add_argument("--harmonic-block-tolerance", type=float, default=1e-6)
    parser.add_argument("--output", type=Path, default=RESULTS / "wang_landau_fgr_hybrid.json")
    args = parser.parse_args()
    if args.estimator == "occupation_importance" and (args.checkpoint_file or args.resume_checkpoint):
        parser.error("Wang--Landau checkpoints cannot be used for the independent importance estimator")

    energy = json.loads((RESULTS / "wang_landau_energy_models.json").read_text())
    s0 = read_gaussian_fchk(S0_FCHK)
    t1 = read_gaussian_fchk(T1_FCHK)
    read_gaussian_fchk(B3_S0_FCHK)
    read_gaussian_fchk(B3_T1_FCHK)
    geometry = aligned_model_inputs(s0, t1)
    j, k, *_ = geometry
    fundamentals_s0 = np.asarray(energy["s0"]["fundamentals_cm"], float)
    fundamentals_t1 = np.asarray(energy["t1"]["fundamentals_cm"], float)
    x_s0 = np.asarray(energy["s0"]["x_matrix_cm"], float)
    gap = float(json.loads((RESULTS / "b3lyp_harmonic_fgr_audit.json").read_text())
                ["model_inputs"]["electronic_gap_cm"])
    model = HarmonicVibronicModel(
        fundamentals_s0,
        fundamentals_t1,
        j,
        np.sqrt(fundamentals_t1) * k,
        gap,
        np.zeros(3),
        np.zeros((3, 27)),
        provenance={
            "molecule": "4-pyrone, C2v 3-A2 T1 to S0",
            "Duschinsky": "revDSD Cartesian normal modes",
            "vibrational_frequencies": "revDSD harmonics with B3LYP variational composite fundamental corrections",
            "energy_model": "diagonal X fitted to assigned two-quantum GVPT2 levels",
        },
    )
    vibronic_origin = gap + float(energy["t1"]["zero_point_cm"]) - float(energy["s0"]["zero_point_cm"])
    sigma = 50.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    controls = {
        "energy_bins": args.energy_bins,
        "ladders": args.ladders,
        "adaptation_steps": args.adaptation_steps,
        "measurement_steps": args.measurement_steps,
        "burn_in_steps": 50_000,
        "block_steps": 4096,
        "observable_stride": args.observable_stride,
        "multi_quantum_move_probability": args.multi_quantum_move_probability,
        "minimum_visits_per_bin": 10,
        "flatness_fraction": 0.7,
        "target_log_modification_factor": args.target_log_factor,
        "partition_relative_standard_error": 0.05,
        "energy_tail_tolerance": 1e-5,
        "seed": args.seed,
    }
    if args.resume_checkpoint is not None:
        controls["resume"] = load_quantum_rewl_checkpoint(args.resume_checkpoint)
    report_controls = {key: value for key, value in controls.items() if key != "resume"}
    if args.resume_checkpoint is not None:
        report_controls["resume_checkpoint"] = str(args.resume_checkpoint)
    try:
        result = wang_landau_nonradiative_rate(
            model,
            fundamentals_s0,
            x_s0,
            [46.6 / CM_PER_HARTREE, 0.0, 0.0],
            channel_weights=[1.0, 0.0, 0.0],
            harmonic_block_tolerance=args.harmonic_block_tolerance,
            sampling_profile_floor=args.sampling_profile_floor,
            profile_tail_relative_tolerance=args.profile_tail_relative_tolerance,
            gaussian_sigma_cm=sigma,
            vibronic_origin_cm=vibronic_origin,
            inverse_temperatures=(0.05, 0.1),
            sampler_controls=controls,
            sampling_method=args.estimator,
            importance_controls={"samples_per_replica": args.importance_samples,
                                 "replicas": args.importance_replicas,
                                 "proposal_scale": args.proposal_scale},
        )
    except (MemoryError, ValueError, RuntimeError, FloatingPointError) as exc:
        report = {
            "schema": "matrix.sati.4pyrone_wang_landau_fgr_hybrid.v1",
            "status": "incomplete; no Golden Rule rate reported",
            "failure": f"{type(exc).__name__}: {exc}",
            "electronic_gap_cm-1": gap,
            "initial_minus_final_vibrational_zpe_cm-1": float(energy["t1"]["zero_point_cm"] - energy["s0"]["zero_point_cm"]),
            "vibronic_origin_cm-1": vibronic_origin,
            "soc_cm-1": 46.6,
            "gaussian_fwhm_cm-1": 50.0,
            "sampling_controls": report_controls,
            "harmonic_block_tolerance": args.harmonic_block_tolerance,
            "sampling_profile_floor": args.sampling_profile_floor,
            "profile_tail_relative_tolerance": args.profile_tail_relative_tolerance,
            "sampling_error_diagnostics_unavailable": True,
            "scope": "no rate may be inferred because the frozen state-resolved strength measurement failed",
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(report["failure"])
        print(f"saved failure audit {args.output}")
        return
    if args.estimator == "occupation_importance":
        report = {
            **result,
            "status": "finite-domain importance estimate; full rate remains unqualified",
            "electronic_gap_cm-1": gap, "vibronic_origin_cm-1": vibronic_origin,
            "soc_cm-1": 46.6, "gaussian_fwhm_cm-1": 50.0,
            "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK)},
        }
        args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
        print(f"finite-domain importance rate = {result['rate_s_1']:.8e} s-1")
        print(f"relative error = {result['diagnostics']['coupling_density_relative_standard_error']:.3g}; "
              f"precision passed = {result['diagnostics']['finite_domain_precision_passed']}")
        print(f"saved {args.output}")
        return
    wl = result.pop("wang_landau")
    checkpoint_path = args.checkpoint_file or args.resume_checkpoint
    if checkpoint_path is not None:
        save_quantum_rewl_checkpoint(checkpoint_path, wl.checkpoint)
    if result["rate_s_1"] is None:
        report = {
            "schema": "matrix.sati.4pyrone_wang_landau_fgr_hybrid.v1",
            "status": "incomplete; no Golden Rule rate reported",
            "failure": result["scope"],
            "electronic_gap_cm-1": gap,
            "initial_minus_final_vibrational_zpe_cm-1": float(energy["t1"]["zero_point_cm"] - energy["s0"]["zero_point_cm"]),
            "vibronic_origin_cm-1": vibronic_origin,
            "soc_cm-1": 46.6,
            "gaussian_fwhm_cm-1": 50.0,
            "sampling_controls": report_controls,
            "harmonic_block_tolerance": args.harmonic_block_tolerance,
            "harmonic_recurrence_blocks": result["diagnostics"].get("harmonic_recurrence_blocks"),
            "diagnostics": json_safe(result["diagnostics"]),
            "scope": result["scope"],
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("rate unavailable: frozen Wang--Landau measurement did not complete")
        print(f"saved {args.output}")
        return
    report = {
        "schema": "matrix.sati.4pyrone_wang_landau_fgr_hybrid.v1",
        "status": ("qualified sampled hybrid FGR estimate; not variational anharmonic"
                   if result["diagnostics"].get("transition_rate_converged")
                   else "unqualified exploratory hybrid FGR estimate; not variational anharmonic"),
        "rate_s-1": result["rate_s_1"],
        "rate_standard_error_s-1": result["rate_standard_error_s_1"],
        "rate_ladder_t_interval_95_s-1": result["rate_ladder_t_interval_95_s_1"],
        "coupling_density_hartree2_cm-1": result["coupling_density_hartree2_per_cm"],
        "electronic_gap_cm-1": gap,
        "initial_minus_final_vibrational_zpe_cm-1": float(energy["t1"]["zero_point_cm"] - energy["s0"]["zero_point_cm"]),
        "vibronic_origin_cm-1": vibronic_origin,
        "soc_cm-1": 46.6,
        "gaussian_fwhm_cm-1": 50.0,
        "sampling_controls": report_controls,
        "harmonic_block_tolerance": args.harmonic_block_tolerance,
        "sampling_profile_floor": args.sampling_profile_floor,
        "profile_tail_relative_tolerance": args.profile_tail_relative_tolerance,
        "diagnostics": result["diagnostics"],
        "scope": result["scope"],
        "provenance": result["provenance"],
        "wang_landau": {
            "diagnostics": wl.diagnostics,
            "energy_bin_edges_cm": wl.energy_bin_edges_cm.tolist(),
            "density_of_states": np.nan_to_num(wl.density_of_states, nan=0.0).tolist(),
            "microcanonical_mean_profile_weighted_strength_au2_per_cm": np.nan_to_num(
                wl.microcanonical_properties["profile_weighted_strength_au2_per_cm"]["mean"], nan=0.0,
            ).tolist(),
            "strength_sample_count": wl.microcanonical_properties["profile_weighted_strength_au2_per_cm"]["sample_count"].tolist(),
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK)
        },
    }
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    if report["rate_s-1"] is None:
        print("rate unavailable: frozen Wang--Landau measurement did not complete")
    else:
        print(f"rate = {report['rate_s-1']:.8e} s-1")
    print(f"rate qualified = {result['diagnostics'].get('transition_rate_converged')}; "
          f"Wang--Landau converged = {wl.diagnostics['converged']}; "
          f"measurement complete = {wl.diagnostics['measurement_complete']}")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
