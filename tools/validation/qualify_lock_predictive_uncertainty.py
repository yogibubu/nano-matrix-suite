#!/usr/bin/env python3
"""Audit experimental and QM-predicate uncertainty claims in frozen LOCK cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "docs/reports/lock_predictive_uncertainty_qualification_20261018.json"


def _read(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def build_report() -> dict[str, object]:
    dme = _read("examples/lock/dme_g36_2009/import_report.json")
    two_mf = _read("docs/reports/lock_qm_predicate_refinement_20261017.json")
    dmtp = _read("examples/lock/dmtp_pi_qm/qm_predicate_refinement/training/fit.json")
    malon = _read("examples/lock/malonaldehyde_pes/cdms_j50_full_residual_analysis.json")
    cases = {
        "DME_published_ERHAM": {
            "weighted_rms": dme["published_ERHAM"]["weighted_rms"],
            "coverage": dme["published_ERHAM"]["coverage"],
            "calibration_status": "undercovered",
            "reason": "published all-data residuals exceed the tabulated line uncertainties",
        },
        "2_methylfuran_LOCK": {
            "validation_rms_MHz": two_mf["fit"]["metrics"]["validation_rms_MHz"],
            "reproduces_experimental_uncertainty": two_mf["reproduces_experimental_uncertainty"],
            "calibration_status": "rejected",
        },
        "DMTP_LOCK": {
            "validation_rms_MHz": dmtp["validation_rms_MHz"],
            "predicate_widths_calibrated": dmtp["predicate_widths_calibrated"],
            "calibration_status": "diagnostic_only",
            "reason": "equal line scale and model-discrepancy predicates are not calibrated probabilities",
        },
        "malonaldehyde_LOCK": {
            "weighted_rms": malon["overall"]["weighted_rms"],
            "calibration_status": "undercovered",
            "reason": "experimental line uncertainty alone omits model discrepancy",
        },
    }
    checks = {
        "DME_undercoverage_detected": cases["DME_published_ERHAM"]["weighted_rms"] > 1.0,
        "2MF_false_coverage_claim_prevented": not cases["2_methylfuran_LOCK"]["reproduces_experimental_uncertainty"],
        "DMTP_predicates_declared_uncalibrated": not cases["DMTP_LOCK"]["predicate_widths_calibrated"],
        "malonaldehyde_model_discrepancy_detected": cases["malonaldehyde_LOCK"]["weighted_rms"] > 1.0,
    }
    return {
        "schema": "matrix.lock.predictive_uncertainty_qualification.v1",
        "cases": cases,
        "decision": (
            "LOCK reports parameter covariance and predictive intervals only as calibrated when "
            "held-out standardized residuals support coverage. QM predicate widths remain explicit "
            "model assumptions until calibrated across molecules."
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
