"""Evaluate complete GFN2 on the frozen LCB26 MP2 geometry/Hessian targets."""

from __future__ import annotations

import json

import numpy as np

from matrix_gfn2 import GFN2Calculator

from audit_targets import ROOT, build_report


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_baseline_20261003.json"


def main() -> None:
    targets = build_report()
    cases = []
    for case in targets["cases"]:
        record = json.loads((ROOT / case["harmonic_record"]).read_text())
        coordinates = np.asarray(
            record["mp2_optimized_coordinates_angstrom_in_lcb26_frame"], dtype=float
        )
        reference_hessian = np.asarray(record["cartesian_hessian"]["values"], dtype=float)
        calculator = GFN2Calculator(
            record["atoms"],
            charge=case["charge"],
            multiplicity=case["multiplicity"],
            temperature_kelvin=0.0,
            density_solver="diagonalization",
        )
        result = calculator.evaluate(
            coordinates, retain_orbitals=True,
            compute_bond_orders=False, collect_telemetry=False,
        )
        if not result.converged or result.orbital_state is None:
            raise RuntimeError(f"complete GFN2 did not converge: {case['id']}")
        gradient = np.asarray(result.gradient_hartree_per_bohr, dtype=float)
        hessian = np.asarray(
            calculator.ground_state_hessian(result.orbital_state).hessian_hartree_per_bohr2,
            dtype=float,
        )
        if hessian.shape != reference_hessian.shape or not np.all(np.isfinite(hessian)):
            raise RuntimeError(f"invalid complete GFN2 Hessian: {case['id']}")
        residual = hessian - reference_hessian
        cases.append({
            "id": case["id"],
            "split": case["split"],
            "atom_count": case["atoms"],
            "gfn2_energy_hartree": float(result.energy_hartree),
            "gfn2_iterations": int(result.iterations),
            "gfn2_gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient**2))),
            "gfn2_gradient_max_hartree_per_bohr": float(np.max(np.abs(gradient))),
            "gfn2_minus_mp2_hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean(residual**2))),
            "gfn2_minus_mp2_hessian_max_hartree_per_bohr2": float(np.max(np.abs(residual))),
        })
        print(case["id"], cases[-1]["gfn2_gradient_max_hartree_per_bohr"],
              cases[-1]["gfn2_minus_mp2_hessian_rms_hartree_per_bohr2"], flush=True)
    summary = {}
    for split in ("train", "validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        summary[split] = {
            "count": len(members),
            "mean_gradient_rms_hartree_per_bohr": float(np.mean([
                case["gfn2_gradient_rms_hartree_per_bohr"] for case in members
            ])),
            "mean_hessian_rms_hartree_per_bohr2": float(np.mean([
                case["gfn2_minus_mp2_hessian_rms_hartree_per_bohr2"] for case in members
            ])),
        }
    output = {
        "schema": "matrix.localized_gfn2_lcb26_baseline.v1",
        "target_audit": str((ROOT / "docs/reports/localized_gfn2_lcb26_target_audit_20261003.json").relative_to(ROOT)),
        "target_campaign_sha256": targets["source_campaign_sha256"],
        "method": "complete MATRIX-GFN2, density_solver=diagonalization, temperature_kelvin=0",
        "evaluation_geometry": "LCB26 MP2/def2-TZVP optimized coordinates, in the stored parent Cartesian frame",
        "hessian_reference": "LCB26 MP2/def2-TZVP analytic Cartesian Hessian at the same geometry",
        "summary": summary,
        "cases": cases,
    }
    REPORT.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
