#!/usr/bin/env python3
"""Freeze and validate the general-LAM malonaldehyde production chain."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_rovib import select_local_channel_fit_hierarchy


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/lock/malonaldehyde_pes"
PES_SOURCE_SHA256 = "b3e48e09cb38e2f93b8170d9a5b0215b35da3d5190c00706f8737fb147207907"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selection_input(hierarchy: dict) -> dict[str, dict[str, object]]:
    candidates = {}
    for row in hierarchy["candidates"]:
        candidates[str(row["label"])] = {
            "success": bool(row["eligible"]),
            "metrics": {
                "parameter_count": int(row["parameter_count"]),
                "data_rank": int(row["data_rank"]),
                "augmented_rank": int(row["augmented_rank"]),
                "training_rms_MHz": float(row["training_rms_MHz"]),
                "datasets": {
                    "fit_range_holdout": {"rms_MHz": float(row["holdout_rms_MHz"])},
                    "J_extrapolation": {"rms_MHz": float(row["prospective_rms_MHz"])},
                },
            },
        }
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regenerated-model", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    qualification_path = EXAMPLE / "multichannel_qualification.json"
    model_path = EXAMPLE / "multichannel_effective_model.npz"
    hierarchy_path = EXAMPLE / "cdms_j50_hierarchy.json"
    fit_path = EXAMPLE / "cdms_j50_full_fit.json"
    residual_path = EXAMPLE / "cdms_j50_full_residual_analysis.json"
    dms_path = EXAMPLE / "malonaldehyde_dms.npz"
    dms_report_path = EXAMPLE / "malonaldehyde_dms.json"
    catalog_path = EXAMPLE / "physical_catalog_j15.csv"
    catalog_report_path = EXAMPLE / "physical_catalog_j15.json"
    qualification = _read(qualification_path)
    hierarchy = _read(hierarchy_path)
    dms_report = _read(dms_report_path)
    catalog_report = _read(catalog_report_path)
    with np.load(model_path) as model:
        kinetic_model = str(model["kinetic_model"])
        vam_treatment = str(model["vam_treatment"])
        model_gap_cm = float(
            (model["energies_MHz"][1] - model["energies_MHz"][0]) / 29979.2458
        )
    repeated = select_local_channel_fit_hierarchy(
        _selection_input(hierarchy),
        minimum_prospective_improvement=float(hierarchy["minimum_prospective_improvement"]),
        maximum_holdout_degradation=float(hierarchy["maximum_holdout_degradation"]),
    )
    selection_equal = (
        repeated["selected"] == hierarchy["selected"]
        and repeated["decisions"] == hierarchy["decisions"]
        and repeated["identifiability_summary"] == hierarchy["identifiability_summary"]
    )
    checks = {
        "general_lam_surface_exact": qualification.get(
            "general_lam_surface_roundtrip_max_error"
        ) == 0.0,
        "oracle_point_group_found": qualification.get("oracle_point_group") == "C2v",
        "smith_coordinates_automatic": qualification.get("general_lam_coordinate_kinds")
        == ["minimum_energy_path", "orthogonal_relaxation"],
        "dvr_source_levels_reproduced": float(
            qualification["level_max_difference_from_source_cm"]
        ) < 1.0e-8,
        "constant_metric_reassembly_reproduced": float(
            qualification["constant_metric_order2_level_max_difference_from_source_cm"]
        ) < 1.0e-8,
        "bowman_qim_is_production_coordinate": (
            "rectilinear saddle normal coordinates" in kinetic_model
            and "Bowman Qim" in qualification["production_kinetic_model"]
        ),
        "smith_qim_coordinate_is_automatic": (
            qualification["smith_qim_contract"]["schema"]
            == "matrix.smith.tunneling_coordinate.v1"
            and qualification["smith_qim_contract"]["coordinate_kind"]
            == "rectilinear_qim"
            and qualification["smith_qim_contract"]["oracle_point_group"] == "C2v"
            and float(qualification["smith_qim_source_direction_overlap"])
            > 1.0 - 1.0e-10
        ),
        "oracle_symmetry_action_carried_by_qim": (
            qualification["smith_qim_contract"]["symmetry_characters"]["E"] == 1
            and qualification["smith_qim_contract"]["symmetry_characters"]["C2y^1"] == -1
            and qualification["smith_qim_contract"]["symmetry_characters"]["sigma_yz"] == -1
        ),
        "qim_rebuilt_for_deuterated_isotopologue": (
            qualification["smith_qim_isotopologue_diagnostic"]["substitution"]
            == "1H->2H"
            and qualification["smith_qim_isotopologue_diagnostic"]["coordinate_rebuilt"]
            is True
            and 0.5
            < float(
                qualification["smith_qim_isotopologue_diagnostic"][
                    "curvature_ratio_D_over_H"
                ]
            )
            < 0.7
        ),
        "production_uses_constant_mass_without_vam": (
            "constant mass" in kinetic_model
            and "omitted" in vam_treatment
            and qualification["production_vam_treatment"] == "omitted"
        ),
        "production_qim_gap_reproduced": (
            abs(model_gap_cm - float(qualification["splitting_cm"])) < 1.0e-10
            and 18.0 < model_gap_cm < 20.0
        ),
        "induced_metric_kept_as_diagnostic": (
            float(qualification["full_metric_reassembly_splitting_cm"]) < 5.0
            and float(qualification["splitting_cm"]) > 18.0
            and "diagnostic" in qualification["scope"].lower()
        ),
        "automatic_hierarchy_reproduced": selection_equal,
        "automatic_hierarchy_selects_octic_RAS8": repeated["selected"] == "octic+RAS8",
        "selected_fit_converged": bool(_read(fit_path)["success"]),
        "outer_local_metric_separable": float(
            qualification["outer_local_metric_cross_max"]
        ) < 1.0e-10,
        "dms_validation_below_0p005_D": float(
            dms_report["validation_rms_debye"]
        ) < 0.005,
        "dms_pi_covariant": float(dms_report["pi_covariance_max_debye"]) < 1.0e-10,
        "contracted_dipole_hermitian": float(
            qualification["contracted_dipole_hermiticity_error_D"]
        ) < 1.0e-10,
        "physical_catalog_reproduced": (
            catalog_report["catalog_sha256"] == _sha256(catalog_path)
            and int(catalog_report["catalog_transition_count"]) > 0
        ),
        "catalog_uses_qim_production_model": (
            "rectilinear saddle normal coordinates" in
            catalog_report["production_model"]["kinetic_model"]
            and abs(
                float(catalog_report["production_model"]["tunneling_splitting_cm-1"])
                - model_gap_cm
            ) < 1.0e-10
        ),
        "qm_to_fit_gap_refinement_recorded": (
            abs(
                float(catalog_report["spectroscopic_refinement"]["relative_shift_percent"])
                - 13.280581030537043
            ) < 1.0e-9
        ),
    }
    if args.regenerated_model is not None:
        checks["regenerated_model_byte_identical"] = (
            _sha256(args.regenerated_model) == _sha256(model_path)
        )
    artifacts = {
        str(path.relative_to(ROOT)): {"sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in (
            qualification_path, model_path, hierarchy_path, fit_path, residual_path,
            dms_path, dms_report_path, catalog_path, catalog_report_path,
        )
    }
    payload = {
        "schema": "matrix.lock.malonaldehyde_end_to_end.v2",
        "system": "malonaldehyde proton transfer",
        "source_pes": {
            "url": "https://github.com/christophevaillant/pimd-tunneling/blob/master/pes_malonaldehyde.f90",
            "sha256": PES_SOURCE_SHA256,
            "reference_doi": "10.1063/1.4897486",
        },
        "reproduction": {
            "compile": (
                "gfortran -O2 -fPIC -shared <pes_malonaldehyde.f90> "
                "<pes_eval_c.f90> -o <libmalonaldehyde_pes>"
            ),
            "qualify": (
                "python examples/lock/malonaldehyde_pes/qualify_multichannel.py "
                "<high_level_reference> <libmalonaldehyde_pes> --output "
                "examples/lock/malonaldehyde_pes/multichannel_qualification.json "
                "--model-output examples/lock/malonaldehyde_pes/multichannel_effective_model.npz "
                "--dms examples/lock/malonaldehyde_pes/malonaldehyde_dms.npz"
            ),
            "validate": (
                "python tools/validation/validate_lock_malonaldehyde_end_to_end.py "
                "--regenerated-model <regenerated_model.npz> --out "
                "docs/reports/lock_malonaldehyde_end_to_end_20261017.json --check"
            ),
        },
        "checks": checks,
        "selection": repeated,
        "artifacts": artifacts,
        "passed": all(checks.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"LOCK malonaldehyde end-to-end: {sum(checks.values())}/{len(checks)} passed")
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
