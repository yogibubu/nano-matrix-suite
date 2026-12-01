"""Fit the analytic synthon bond correction on reference geometries only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/localized_gfn2_lcb26"))
sys.path.insert(0, str(ROOT / "packages/matrix-fragment-ndo/src"))
DATA_PATH = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
PREVIOUS_PATH = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_synthon_20261003.json"
PRIOR_V3_PATH = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_v3_20261003.json"
OUTPUT = ROOT / "docs/reports/gfn2_zaff_geometry_only_gradient_fit_20261004.json"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


fit = _module("synthon_fit_helpers", ROOT / "benchmarks/localized_gfn2_lcb26/fit_intrabond_synthon_continuous.py")
validation = _module("synthon_geometry_validator", ROOT / "benchmarks/localized_gfn2_lcb26/validate_optimized_geometries_synthon.py")


def _fit_parameters(cases: list[dict], regularization: float, initial: np.ndarray) -> tuple[np.ndarray, dict]:
    scale = 0.005

    def residual(parameters: np.ndarray) -> np.ndarray:
        pieces = []
        for case in cases:
            _, first, _ = fit.radial_values(case, parameters)
            corrected = fit._corrected_gradient(case, first)
            pieces.append(corrected.ravel() / (scale * np.sqrt(len(cases) * corrected.size)))
        pieces.append(np.sqrt(regularization) * parameters[:14])
        return np.concatenate(pieces)

    lower = np.r_[np.full(14, -1.0), 0.1, -3.0]
    upper = np.r_[np.full(14, 1.0), 8.0, 0.0]
    result = least_squares(
        residual, initial, bounds=(lower, upper), max_nfev=220,
        ftol=1.0e-9, xtol=1.0e-9, gtol=1.0e-9,
    )
    return result.x, {"success": bool(result.success), "message": str(result.message),
                      "evaluations": int(result.nfev), "cost": float(result.cost)}


def main() -> None:
    payload = json.loads(DATA_PATH.read_text())
    raw_by_id = {case["id"]: case for case in payload["cases"]}
    all_cases = [fit._prepare(raw) for raw in payload["cases"]]
    train = [case for case in all_cases if case["split"] in {"train_geometry", "train"}]
    validation_cases = [raw for raw in payload["cases"] if raw["split"] == "validation"]
    external_cases = [raw for raw in payload["cases"] if raw["split"] == "external_validation"]
    initial = np.asarray([
        0.15, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0,
    ])
    for case in all_cases:
        case["formula"] = tuple(sorted(Counter(raw_by_id[case["id"]]["symbols"]).items()))
    formula_groups = {}
    for case in train:
        formula_groups.setdefault(case["formula"], []).append(case)
    folds = [[] for _ in range(min(5, len(formula_groups)))]
    for formula, members in sorted(
        formula_groups.items(),
        key=lambda item: (-len(item[1]), hashlib.sha256(repr(item[0]).encode()).hexdigest()),
    ):
        folds[min(range(len(folds)), key=lambda index: len(folds[index]))].extend(members)
    cv_grid = []
    for regularization in (1.0e-5, 1.0e-4, 1.0e-3, 0.002, 0.01, 0.1):
        fold_scores = []
        for fold in folds:
            fold_ids = {case["id"] for case in fold}
            fold_train = [case for case in train if case["id"] not in fold_ids]
            fold_parameters, _ = _fit_parameters(fold_train, regularization, initial)
            fold_scores.append(fit._score(fold, fold_parameters)["mean_gradient_rms_after_hartree_per_bohr"])
        cv_grid.append({"coefficient_regularization": regularization,
                        "five_fold_mean_gradient_rms_hartree_per_bohr": float(np.mean(fold_scores))})
    regularization = min(cv_grid, key=lambda item: item["five_fold_mean_gradient_rms_hartree_per_bohr"])["coefficient_regularization"]
    parameters, optimizer_result = _fit_parameters(train, regularization, initial)
    fit_report = {
        "schema": "matrix.localized_gfn2_lcb26_intrabond_synthon_fit.v1",
        "coefficients": parameters.tolist(),
    }
    previous = json.loads(PREVIOUS_PATH.read_text())
    v3 = json.loads(PRIOR_V3_PATH.read_text())
    previous_by_id = {case["id"]: case for case in previous["cases"]}
    v3_by_id = {case["id"]: case for case in v3["cases"]}
    optimized = []
    for raw in validation_cases + external_cases:
        new = validation._optimize(raw, validation.SynthonIntrabondModel.from_fit_report(fit_report))
        old = previous_by_id[raw["id"]]
        optimized.append({
            "id": raw["id"], "split": raw["split"],
            "baseline": old["baseline"], "v2": old["v2"], "v3": v3_by_id[raw["id"]]["v3"],
            "previous_synthon": old["synthon"], "gradient_only_fit": new,
        })
    report = {
        "schema": "matrix.gfn2_zaff_geometry_only_gradient_fit.v1",
        "source_data": str(DATA_PATH.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "fit_data_counts": {
            "all_training_geometries": len(train),
            "lcb26_indexed_training_geometries": sum(c["split"] == "train_geometry" for c in train),
            "harmonic_training_geometries": sum(c["split"] == "train" for c in train),
            "heldout_validation_geometries": len(validation_cases),
            "external_geometries": len(external_cases),
        },
        "objective": {
            "target": "zero reference-method gradient at each LCB26 reference geometry",
            "fit_terms": "GFN2 plus analytic intrabond synthon correction gradients only",
            "hessian_terms_used": False,
            "per_molecule_weighting": "equal total gradient weight per molecule, normalized by Cartesian dimension",
            "gradient_scale_hartree_per_bohr": 0.005,
            "coefficient_regularization": regularization,
            "regularization_selection": {"method": "5-fold cross-validation grouped by elemental formula on training cases",
                                          "grid": cv_grid},
            "optimizer": optimizer_result,
        },
        "coefficients": parameters.tolist(),
        "geometry_optimization": {
            "method": "L-BFGS-B with analytic GFN2 plus analytic synthon-correction gradient",
            "local_coordinate_bounds_angstrom": 0.2,
            "cases": optimized,
        },
    }
    for split in ("validation", "external_validation"):
        members = [case for case in optimized if case["split"] == split]
        report["geometry_optimization"][split + "_summary"] = {
            "count": len(members),
            "all_converged": all(case["gradient_only_fit"]["converged"] for case in members),
            "mean_bond_mae_angstrom": {
                key: float(np.mean([case[key]["bond_mae_angstrom"] for case in members]))
                for key in ("baseline", "v2", "v3", "previous_synthon", "gradient_only_fit")
            },
            "mean_aligned_rmsd_angstrom": {
                key: float(np.mean([case[key]["aligned_rmsd_angstrom"] for case in members]))
                for key in ("baseline", "v2", "v3", "previous_synthon", "gradient_only_fit")
            },
        }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUTPUT)
    print(json.dumps(report["geometry_optimization"], indent=2))


if __name__ == "__main__":
    main()
