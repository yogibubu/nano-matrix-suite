#!/usr/bin/env python3
"""Aggregate the third LOCK scientific qualification suite."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "docs/reports"


def _read(name: str) -> dict:
    path = REPORTS / name
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    rigid = _read("lock_cross_rigid_20261015.json")
    rotor = _read("lock_cross_internal_rotor_20261015.json")
    qm = _read("lock_qm_seeded_refinement_20261015.json")
    multi = _read("lock_multi_lam_spin_20261015.json")
    ram = _read("lock_ram_k_reference_full_20261015.json")
    belgi = _read("lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz")
    analytic = _read("lock_belgi_2mf_ram_k_global_fit_analytic_20261015.json.gz")
    ho2 = _read("lock_ho2_literature_validation_20261015.json")
    checks = {
        "rigid_LOCK_WMS_Rot_SPFIT": bool(rigid["acceptance"]["passed"]),
        "internal_rotor_LOCK_XIAM_ERHAM": bool(rotor["acceptance"]["passed"]),
        "QM_seeded_refinement": bool(qm["acceptance"]["passed"]),
        "multi_LAM_spin_hyperfine_intensities": bool(multi["acceptance"]["passed"]),
        "RAM_K_full_recomputation": bool(ram["acceptance"]["passed"]),
        "BELGI_17894_lines_J70": (
            belgi["configuration"]["line_count"] == 17_894
            and belgi["configuration"]["j_max"] == 70
            and belgi["metrics"]["rank"] == 21
            and belgi["metrics"]["residuals_above_1_MHz"] == 0
        ),
        "analytic_contracted_basis_fit": (
            analytic["configuration"]["jacobian"] == "analytic"
            and analytic["metrics"]["rank"] == 21
            and analytic["history"][0]["objective_after"]
            < analytic["history"][0]["objective_before"]
        ),
        "HO2_literature_prediction": ho2["metrics"]["rms_residual_MHz"] < 0.1,
    }
    payload = {
        "schema": "matrix.lock.scientific_qualification_suite.v3",
        "checks": checks,
        "evidence": {
            "rigid_maximum_difference_MHz": rigid["lock_wms_rot"][
                "maximum_absolute_frequency_difference_MHz"
            ],
            "multi_lam_sector_count": multi["model"]["symmetry_sector_count"],
            "multi_lam_hyperfine_lines": multi["results"]["intense_lines"],
            "ram_full_maximum_parity_difference_MHz": ram["prediction_parity"][
                "maximum_absolute_difference_MHz"
            ],
            "belgi_observed_rms_MHz": belgi["metrics"]["rms_residual_MHz"],
            "belgi_LOCK_minus_BELGI_rms_MHz": belgi["metrics"][
                "lock_minus_belgi_rms_MHz"
            ],
            "analytic_fit_robust_objective_reduction": (
                analytic["history"][0]["objective_before"]
                - analytic["history"][0]["objective_after"]
            ),
            "ho2_rms_MHz": ho2["metrics"]["rms_residual_MHz"],
        },
        "source_artifacts": [
            "lock_cross_rigid_20261015.json",
            "lock_cross_internal_rotor_20261015.json",
            "lock_qm_seeded_refinement_20261015.json",
            "lock_multi_lam_spin_20261015.json",
            "lock_ram_k_reference_full_20261015.json",
            "lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz",
            "lock_belgi_2mf_ram_k_global_fit_analytic_20261015.json.gz",
            "lock_ho2_literature_validation_20261015.json",
        ],
        "passed": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"LOCK scientific suite v3: {sum(checks.values())}/{len(checks)} passed")
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
