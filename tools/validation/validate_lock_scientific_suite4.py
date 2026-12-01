#!/usr/bin/env python3
"""Aggregate the cross-program, multi-LAM, radical, and multi-spin evidence."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "docs/reports"


def _read(name: str) -> dict:
    path = REPORTS / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _read_path(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rigid = _read("lock_cross_rigid_20261015.json")
    rotor = _read("lock_cross_internal_rotor_20261015.json")
    acetone = _read("lock_acetone_qm_blind_extended_20261016.json")
    ho2 = _read("lock_radical_blind_benchmark_20261015.json")
    spin = _read("lock_qualification_suite2_20261015.json")
    multi = _read("lock_multi_lam_spin_20261015.json")
    differential = _read("lock_belgi_2mf_differential_20261016.json")
    tomography = _read("lock_belgi_2mf_operator_tomography_20261016.json")
    parity = _read("lock_belgi_2mf_unregularized_convergence_20261016.json.gz")
    ram36_registry = _read("lock_ram36_operator_registry_20261016.json")
    ram36_fit = _read("lock_ram36_fit_engine_20261016.json")
    ram36_performance = _read("lock_ch3sh_ram36_performance_20261016.json")
    ch3sh_root = ROOT / "examples/lock/ch3sh_ram36_2019"
    ch3sh_import = _read_path(ch3sh_root / "import_report.json")
    ch3sh_parameters = _read_path(ch3sh_root / "parameters_2019.json")
    ch3sh_printed = _read_path(ch3sh_root / "fixed_parameter_report.json")
    ch3sh_fixed = _read_path(ch3sh_root / "fixed_parameter_refined_report.json")
    ch3sh_refit = _read_path(ch3sh_root / "published_refit_report.json")

    cases = {
        "rigid_LOCK_WMS_Rot_SPFIT": {
            "kind": "cross-program operator limit",
            "passed": bool(rigid["acceptance"]["passed"]),
            "metric": rigid["lock_wms_rot"]["maximum_absolute_frequency_difference_MHz"],
            "units": "MHz maximum difference",
        },
        "one_and_two_internal_rotors_LOCK_XIAM_ERHAM": {
            "kind": "external-program reproduction plus LOCK variational limit",
            "passed": bool(rotor["acceptance"]["passed"]),
            "metric": rotor["lock"]["maximum_serial_parallel_energy_difference_MHz"],
            "units": "MHz serial-parallel difference",
        },
        "two_LAM_QM_seeded_acetone": {
            "kind": "experimental blind refinement",
            "passed": bool(acetone["accepted"]),
            "metric": acetone["fitted"]["holdout"]["rms_residual_MHz"],
            "units": "MHz holdout RMS",
        },
        "electron_spin_HO2": {
            "kind": "experimental radical blind refinement",
            "passed": ho2["ho2_lock_blind"]["status"] == "converged",
            "metric": ho2["ho2_lock_blind"]["metrics"]["validation_rms_residual_MHz"],
            "units": "MHz holdout RMS",
        },
        "three_nuclear_spins_and_intensities": {
            "kind": "analytic angular-momentum and intensity sum rule",
            "passed": spin["cases"]["three_nucleus_coupling_order_and_intensity_sum"][
                "status"
            ]
            == "pass",
            "metric": spin["cases"]["three_nucleus_coupling_order_and_intensity_sum"][
                "maximum_spectral_error_MHz"
            ],
            "units": "MHz maximum error",
        },
        "two_LAM_spin_hyperfine_intensities": {
            "kind": "coupled numerical qualification",
            "passed": bool(multi["acceptance"]["passed"]),
            "metric": multi["results"]["maximum_scaled_eigenpair_residual"],
            "units": "scaled residual",
        },
        "BELGI_full_differential": {
            "kind": "17,894-line experimental-model differential",
            "passed": bool(differential["passed"]),
            "metric": differential["raw"]["rms_MHz"],
            "units": "MHz LOCK-BELGI RMS",
        },
        "BELGI_exact_operator_tomography": {
            "kind": "blind exact Hellmann-Feynman operator response",
            "passed": bool(tomography["passed"]),
            "metric": tomography["nonlinear_verification"]["holdout"]["rms_MHz"],
            "units": "MHz nonlinear holdout RMS",
        },
        "BELGI_published_resolution_equivalence": {
            "kind": "17,894-line unregularized RAM equivalence fit",
            "passed": bool(
                parity["acceptance"]["belgi_equivalence_within_published_resolution"]
            ),
            "metric": parity["metrics"]["target_rms_residual_MHz"],
            "units": "MHz LOCK-BELGI RMS",
        },
        "RAM36_table_driven_operator_registry": {
            "kind": "general Hermitian k,n,p,q,r,s,t operator construction",
            "passed": bool(ram36_registry["passed"]),
            "metric": max(ram36_registry["hermiticity_errors_MHz"].values()),
            "units": "MHz maximum Hermiticity error",
        },
        "RAM36_general_nonlinear_fit": {
            "kind": "rank-aware robust fit, blend collapse and checkpoint restart",
            "passed": bool(ram36_fit["passed"]),
            "metric": ram36_fit["restart_maximum_prediction_difference_MHz"],
            "units": "MHz restart prediction difference",
        },
        "CH3SH_complete_public_source": {
            "kind": "official 2019 RAM36 data import",
            "passed": bool(ch3sh_import["passed"]),
            "metric": ch3sh_import["component_count"],
            "units": "transition components",
        },
        "CH3SH_124_parameter_translation": {
            "kind": "primary-source operator extraction and Cs(ab) validation",
            "passed": bool(ch3sh_parameters["passed"]),
            "metric": len(ch3sh_parameters["parameters"]),
            "units": "RAM36 parameters",
        },
        "CH3SH_RAM36_performance": {
            "kind": "cached operator assembly and parallel diagonalization",
            "passed": bool(ram36_performance["passed"]),
            "metric": ram36_performance["metrics"]["parallel_speedup"],
            "units": "parallel speedup",
        },
        "CH3SH_RAM36_published_precision_equivalence": {
            "kind": "complete 124-parameter RAM36 calculated-frequency differential",
            "passed": bool(ch3sh_fixed["passed"] and ch3sh_refit["passed"]),
            "metric": max(
                ch3sh_fixed["metrics"]["MW_unblended_lock_minus_RAM36_rms_MHz"],
                ch3sh_fixed["metrics"]["FIR_unblended_lock_minus_RAM36_rms_MHz"],
            ),
            "units": "MHz maximum unblended RMS",
        },
    }
    payload = {
        "schema": "matrix.lock.scientific_qualification_suite.v4",
        "cases": cases,
        "experimental_cases": [
            "two_LAM_QM_seeded_acetone",
            "electron_spin_HO2",
            "BELGI_full_differential",
            "BELGI_exact_operator_tomography",
            "BELGI_published_resolution_equivalence",
        ],
        "operator_or_cross_program_cases": [
            "rigid_LOCK_WMS_Rot_SPFIT",
            "one_and_two_internal_rotors_LOCK_XIAM_ERHAM",
            "three_nuclear_spins_and_intensities",
            "two_LAM_spin_hyperfine_intensities",
            "RAM36_table_driven_operator_registry",
            "RAM36_general_nonlinear_fit",
            "CH3SH_complete_public_source",
            "CH3SH_124_parameter_translation",
            "CH3SH_RAM36_performance",
            "CH3SH_RAM36_published_precision_equivalence",
        ],
        "limitations": [
            "the acetone compact data subset does not determine a measurement-level two-LAM Hamiltonian",
            "the three-nucleus case is an exact operator/intensity test rather than a molecular fit",
            "native CH3O transition-frequency parity remains incomplete until CALPGM block and line-assignment integration",
            "the published BELGI frequencies reconstructed from Table S3 are quantized at 1 kHz, so sub-0.1 kHz parity requires unrounded calculations",
            "the rounded CH3SH table constants alone give MW/FIR RMS values of 1.373/12.265 MHz; the refined artifact reconstructs the effective precision of the distributed calculation",
            "the public CH3SH files omit the intensity weights used by RAM36 for unresolved blends",
        ],
        "diagnostics": {
            "CH3SH_printed_parameter_full_J61": {
                "passed": bool(ch3sh_printed["passed"]),
                "metrics": ch3sh_printed["metrics"],
            },
            "CH3SH_refined_parameter_full_J61": {
                "passed": bool(ch3sh_fixed["passed"]),
                "metrics": ch3sh_fixed["metrics"],
            },
            "CH3SH_full_published_frequency_refit": {
                "passed": bool(ch3sh_refit["passed"]),
                "metrics": ch3sh_refit["metrics"],
            },
        },
        "source_artifacts": [
            "lock_cross_rigid_20261015.json",
            "lock_cross_internal_rotor_20261015.json",
            "lock_acetone_qm_blind_extended_20261016.json",
            "lock_radical_blind_benchmark_20261015.json",
            "lock_qualification_suite2_20261015.json",
            "lock_multi_lam_spin_20261015.json",
            "lock_belgi_2mf_differential_20261016.json",
            "lock_belgi_2mf_operator_tomography_20261016.json",
            "lock_belgi_2mf_unregularized_convergence_20261016.json.gz",
            "lock_ram36_operator_registry_20261016.json",
            "lock_ram36_fit_engine_20261016.json",
            "lock_ch3sh_ram36_performance_20261016.json",
            "../../examples/lock/ch3sh_ram36_2019/import_report.json",
            "../../examples/lock/ch3sh_ram36_2019/parameters_2019.json",
            "../../examples/lock/ch3sh_ram36_2019/fixed_parameter_report.json",
            "../../examples/lock/ch3sh_ram36_2019/fixed_parameter_refined_report.json",
            "../../examples/lock/ch3sh_ram36_2019/published_refit_report.json",
        ],
    }
    payload["passed"] = all(item["passed"] for item in cases.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"LOCK scientific suite v4: {sum(x['passed'] for x in cases.values())}/{len(cases)} passed")
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
