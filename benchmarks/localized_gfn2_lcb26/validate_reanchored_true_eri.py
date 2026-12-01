"""Predictive geometry check with ERIs anchored before seeing the MP2 target.

Uses the source LCB26 geometry and a deterministic 0.05 Angstrom perturbation
as two distinct starting anchors. Fitted coefficients remain frozen.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from audit_targets import ROOT
from audit_true_bond_eri import _audit_case
from collect_bond_fit_data import _case
from validate_optimized_geometries import _bond_mae
from validate_optimized_geometries_true_eri import _optimize


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
INDEX = ROOT / "data/lcb26/enriched/index.json"
ERI_FIT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_fit_20261003.json"
H2_FIT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_reanchored_validation_20261003.json"
PERTURBATION_RMS_ANGSTROM = 0.05
METHODS = ("gfn2", "true_eri_equilibria", "true_eri_equilibria_h2")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = json.loads(DATA.read_text())
    index = json.loads(INDEX.read_text())
    by_identifier = {row["identifier"]: row for row in index["records"]}
    fits = {
        "gfn2": np.zeros(9),
        "true_eri_equilibria": np.asarray(list(json.loads(ERI_FIT.read_text())[
            "parameters"].values()), dtype=float),
        "true_eri_equilibria_h2": np.asarray(list(json.loads(H2_FIT.read_text())[
            "parameters"].values()), dtype=float),
    }
    cases = []
    for case_index, target in enumerate(
        raw for raw in data["cases"]
        if raw["split"] in {"validation", "external_validation"}
    ):
        harmonic = json.loads((ROOT / target["source"]).read_text())
        row = by_identifier[harmonic["parent_identifier"]]
        source_path = ROOT / "data/lcb26" / row["record_path"]
        source = json.loads(source_path.read_text())
        if source["atoms"] != target["symbols"]:
            raise RuntimeError(f"LCB26 source atom order changed: {target['id']}")
        source_coordinates = np.asarray(source["coordinates_angstrom"], dtype=float)
        target_coordinates = np.asarray(target["coordinates_angstrom"], dtype=float)
        rng = np.random.default_rng(20261003 + case_index)
        perturbation = rng.standard_normal(source_coordinates.shape)
        perturbation -= np.mean(perturbation, axis=0)
        perturbation *= PERTURBATION_RMS_ANGSTROM / np.sqrt(
            np.mean(perturbation * perturbation)
        )
        starts = (
            ("lcb26_source", source_coordinates, source_coordinates),
            ("source_anchor_perturbed_start", source_coordinates,
             source_coordinates + perturbation),
            ("perturbed_lcb26_source", source_coordinates + perturbation,
             source_coordinates + perturbation),
        )
        anchor_cache = {}
        for start_name, anchor_coordinates, start_coordinates in starts:
            anchor_key = "source" if start_name != "perturbed_lcb26_source" else "perturbed"
            if anchor_key in anchor_cache:
                anchor, measured = anchor_cache[anchor_key]
            else:
                anchor = _case(
                    target["id"], target["split"], target["symbols"],
                    anchor_coordinates, target["charge"], target["multiplicity"],
                    source_path,
                )
                measured = _audit_case(anchor)
                anchor_cache[anchor_key] = (anchor, measured)
            if ([bond["atoms_zero_based"] for bond in anchor["bonds"]]
                    != [bond["atoms_zero_based"] for bond in target["bonds"]]):
                raise RuntimeError(f"bond topology changed: {target['id']}, {start_name}")
            outcomes = {}
            for method in METHODS:
                optimized = _optimize(
                    anchor, measured, fits[method],
                    start_coordinates_angstrom=start_coordinates,
                )
                optimized_coordinates = np.asarray(
                    optimized["optimized_coordinates_angstrom"], dtype=float
                )
                outcomes[method] = {
                    "converged": optimized["converged"],
                    "iterations": optimized["iterations"],
                    "active_coordinate_bounds": optimized["active_coordinate_bounds"],
                    "bond_mae_to_mp2_angstrom": _bond_mae(
                        target_coordinates, optimized_coordinates, target["bonds"]
                    ),
                    "optimized_coordinates_angstrom": optimized_coordinates.tolist(),
                }
            cases.append({
                "id": target["id"], "split": target["split"],
                "anchor": start_name,
                "source": str(source_path.relative_to(ROOT)),
                "source_sha256": _sha256(source_path),
                "anchor_coordinate_rms_to_mp2_angstrom": float(np.sqrt(
                    np.mean((anchor_coordinates - target_coordinates) ** 2)
                )),
                "initial_coordinate_rms_to_mp2_angstrom": float(np.sqrt(
                    np.mean((start_coordinates - target_coordinates) ** 2)
                )),
                "initial_bond_mae_to_mp2_angstrom": _bond_mae(
                    target_coordinates, start_coordinates, target["bonds"]
                ),
                "methods": outcomes,
            })
            print(target["id"], start_name, {
                method: outcomes[method]["bond_mae_to_mp2_angstrom"]
                for method in METHODS
            }, flush=True)
    report = {
        "schema": "matrix.localized_gfn2_true_eri_reanchored_validation.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "fit_data_sha256": _sha256(DATA),
        "index": str(INDEX.relative_to(ROOT)),
        "index_sha256": _sha256(INDEX),
        "fits": {"true_eri_equilibria": str(ERI_FIT.relative_to(ROOT)),
                 "true_eri_equilibria_h2": str(H2_FIT.relative_to(ROOT))},
        "fit_sha256": {"true_eri_equilibria": _sha256(ERI_FIT),
                       "true_eri_equilibria_h2": _sha256(H2_FIT)},
        "perturbation_seed_base": 20261003,
        "perturbation_coordinate_rms_angstrom": PERTURBATION_RMS_ANGSTROM,
        "target_use": "MP2 coordinates used only after optimization for scoring; ERI and gap anchored at source or perturbed source geometry",
        "selection_status": "not selected for a predictive method: bond errors change materially when the frozen electronic anchor is displaced by 0.05 angstrom, despite convergence from either start with the same source anchor",
        "next_technical_requirement": "define an anchor-independent correction or recompute ERI, gap, and their analytic response during geometry optimization",
        "cases": cases,
    }
    anchor_names = ("lcb26_source", "source_anchor_perturbed_start",
                    "perturbed_lcb26_source")
    for anchor in anchor_names:
        members = [case for case in cases if case["anchor"] == anchor]
        report[anchor + "_summary"] = {
            split: {
                "cases": len(split_members),
                "all_converged": all(
                    case["methods"][method]["converged"]
                    and not case["methods"][method]["active_coordinate_bounds"]
                    for case in split_members for method in METHODS
                ),
                "mean_case_bond_mae_to_mp2_angstrom": {
                    method: float(np.mean([
                        case["methods"][method]["bond_mae_to_mp2_angstrom"]
                        for case in split_members
                    ])) for method in METHODS
                },
            }
            for split in ("validation", "external_validation")
            if (split_members := [case for case in members if case["split"] == split])
        }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({anchor: report[anchor + "_summary"]
                      for anchor in anchor_names}, indent=2))


if __name__ == "__main__":
    main()
