"""Formula-heldout equilibrium geometry checks on a reproducible LCB26 sample."""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
OUTPUT = ROOT / "docs/reports/gfn2_zaff_more_lcb26_equilibria_20261004.json"
GRADIENT_SCRIPT = ROOT / "benchmarks/gfn2_zaff_transferability/gradient_only_transfer.py"
EQUILIBRIUM_SCRIPT = ROOT / "benchmarks/gfn2_zaff_transferability/evaluate_equilibrium_parameters.py"
BUCKETS = ((2, 5), (6, 9), (10, 14), (15, 10_000))
PER_BUCKET = 3


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _formula(symbols: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(collections.Counter(symbols).items()))


def _formula_label(formula: tuple[tuple[str, int], ...]) -> str:
    return "".join(element + (str(count) if count > 1 else "") for element, count in formula)


def _sample(cases: list[dict]) -> list[dict]:
    groups: dict[tuple[tuple[str, int], ...], list[dict]] = collections.defaultdict(list)
    for case in cases:
        groups[_formula(tuple(case["symbols"]))].append(case)
    selected = []
    for lower, upper in BUCKETS:
        formulas = [formula for formula in groups if lower <= sum(count for _, count in formula) <= upper]
        formulas.sort(key=lambda formula: hashlib.sha256(repr(formula).encode()).hexdigest())
        for formula in formulas[:PER_BUCKET]:
            # A formula may contain multiple geometries of the same molecule;
            # choose one deterministically and withhold the whole formula.
            representative = min(groups[formula], key=lambda case: hashlib.sha256(case["id"].encode()).hexdigest())
            selected.append(representative)
    return selected


def main() -> None:
    gradmod = _load("gradient_transfer_helpers_more", GRADIENT_SCRIPT)
    eqmod = _load("equilibrium_helpers_more", EQUILIBRIUM_SCRIPT)
    payload = json.loads(DATA.read_text())
    raw_cases = payload["cases"]
    geometry_cases = [case for case in raw_cases if case["split"] == "train_geometry"]
    selected = _sample(geometry_cases)
    raw_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    prior, prior_counts = eqmod._family_stiffness_prior(raw_cases)
    output_cases = []

    for heldout in selected:
        held_formula = _formula(tuple(heldout["symbols"]))
        train_raw = [case for case in raw_cases
                     if case["split"] in {"train_geometry", "train"}
                     and _formula(tuple(case["symbols"])) != held_formula]
        train = [gradmod._case_geometry(case) for case in train_raw]
        model = gradmod._fit_shared(train, "synthon", ridge=0.003)
        target_case = gradmod._case_geometry(heldout)
        p = gradmod._predict(target_case, model, "synthon")
        k = np.asarray([prior[family] for family in target_case["primitive_families"]])
        baseline = eqmod._optimize(
            heldout, target_case, np.zeros_like(p), np.zeros_like(k), target_case["q"])
        corrected = eqmod._optimize(heldout, target_case, p, k, target_case["q"])
        output_cases.append({
            "id": heldout["id"], "formula": _formula_label(held_formula),
            "atom_count": len(heldout["symbols"]),
            "training_geometry_count_after_formula_exclusion": len(train),
            "baseline_gfn2": baseline, "synthon_parameterized": corrected,
            "mean_abs_equilibrium_bond_shift_angstrom": float(np.mean([
                abs(value) / eqmod.BOHR_PER_ANGSTROM
                for value, family in zip(-p / k, target_case["primitive_families"], strict=True)
                if family == "STRETCH"
            ])),
            "mean_abs_equilibrium_angle_shift_degree": (
                float(np.degrees(np.mean([
                    abs(value) for value, family in zip(-p / k, target_case["primitive_families"], strict=True)
                    if family == "BEND"
                ]))) if any(family == "BEND" for family in target_case["primitive_families"])
                else None
            ),
        })

    def summary(key: str) -> dict:
        rows = [case[key] for case in output_cases]
        return {
            "count": len(rows), "all_converged": all(row["converged"] for row in rows),
            "mean_bond_mae_angstrom": float(np.mean([row["bond_mae_angstrom"] for row in rows])),
            "mean_angle_mae_degree": float(np.mean([row["angle_mae_degree"] for row in rows])),
            "mean_aligned_rmsd_angstrom": float(np.mean([row["aligned_rmsd_angstrom"] for row in rows])),
            "median_bond_mae_angstrom": float(np.median([row["bond_mae_angstrom"] for row in rows])),
            "median_angle_mae_degree": float(np.median([row["angle_mae_degree"] for row in rows])),
            "median_aligned_rmsd_angstrom": float(np.median([row["aligned_rmsd_angstrom"] for row in rows])),
        }

    report = {
        "schema": "matrix.gfn2_zaff_more_lcb26_equilibria.v1",
        "data_source": str(DATA.relative_to(ROOT)), "data_sha256": raw_hash,
        "selection": {
            "method": "deterministic SHA256 ordering of elemental formulas, one representative geometry per formula",
            "atom_count_buckets": [list(bucket) for bucket in BUCKETS],
            "formulas_per_bucket": PER_BUCKET,
            "withholding": "each selected elemental formula is excluded from its own gradient fit, including all conformers",
            "ridge": 0.003,
            "reference_geometry_assumption": "LCB26 reference structures are treated as equilibrium geometries for the reference QM method",
            "curvature_prior": "positive median diagonal projection of existing GFN2 Hessians onto bond/angle coordinates",
            "curvature_values": prior, "curvature_observation_counts": prior_counts,
        },
        "cases": output_cases,
        "summary": {"baseline_gfn2": summary("baseline_gfn2"),
                    "synthon_parameterized": summary("synthon_parameterized")},
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": [{"formula": c["formula"], "id": c["id"], "atoms": c["atom_count"]}
                      for c in output_cases], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
