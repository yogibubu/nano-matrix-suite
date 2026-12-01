"""Compare uncorrected/corrected MATRIX-GFN2 with SI Table S2 myrtenol B_e."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import Structure, read_xyz_atoms_coords, rotational_constants_MHz
from matrix_geomlearn.postprocess import correct_optimized_geometry
from matrix_geomlearn.train import load_model, metrics, read_dataset


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/model.pt"
REFS = {
    "acplus_a": (1605.3, 978.5, 834.4),
    "acminus_a": (1719.9, 877.3, 808.1),
    "s_a": (1906.2, 817.1, 767.2),
}


def main() -> None:
    rows = []
    for name, se in REFS.items():
        run = HERE / "runs" / name
        summary = json.loads((run / "matrix_gfn2_cartesian-preoptimization/optimizer_summary.json").read_text())
        if not summary.get("converged"):
            raise RuntimeError(f"Unconverged optimization: {name}")
        atoms, xyz, _ = read_xyz_atoms_coords(run / "optimized.xyz")
        raw = np.asarray(rotational_constants_MHz(Structure(atoms, xyz.tolist()), isotopic=True), dtype=float)
        correction = correct_optimized_geometry(atoms, xyz, model_path=MODEL, run_dir=run / "correction")
        corrected = np.array([correction["rotational_constants_equilibrium_MHz"][axis] for axis in "ABC"])
        reference = np.array(se)
        rows.append({
            "conformer": name,
            "optimization_steps": summary.get("gaussian_equivalent_steps"),
            "reference_SE_MHz": dict(zip("ABC", reference.tolist())),
            "xtb_MHz": dict(zip("ABC", raw.tolist())),
            "corrected_MHz": dict(zip("ABC", corrected.tolist())),
            "xtb_MAE_MHz": float(np.mean(abs(raw - reference))),
            "corrected_MAE_MHz": float(np.mean(abs(corrected - reference))),
            "xtb_MARE_percent": float(np.mean(abs(raw / reference - 1)) * 100),
            "corrected_MARE_percent": float(np.mean(abs(corrected / reference - 1)) * 100),
            "realization": correction["realization"],
        })
    result = {
        "source": "Uribe et al., J. Chem. Phys. 161, 014307 (2024), SI Table S2; doi:10.60893/figshare.jcp.26047621.v1",
        "reference_kind": "semiexperimental equilibrium rotational constants from experimental ground-state values plus B3 vibrational corrections",
        "independence": "conformer holdout only: a different myrtenol conformer is present in model training",
        "model": str(MODEL.relative_to(ROOT)),
        "rows": rows,
        "mean_XTB_MAE_MHz": float(np.mean([row["xtb_MAE_MHz"] for row in rows])),
        "mean_corrected_MAE_MHz": float(np.mean([row["corrected_MAE_MHz"] for row in rows])),
    }
    report = json.loads((MODEL.parent / "report.json").read_text())
    records = read_dataset(MODEL.parent / "dataset.pt")
    test_names = set(report["split"]["test"])
    test_ids = [i for i, record in enumerate(records) if record["name"] in test_names]
    if len(test_ids) != len(test_names):
        raise ValueError("Held-out partition does not match saved dataset")
    model = load_model(MODEL)
    result["internal_heldout"] = {
        "all": metrics(model, records, test_ids),
        "intramolecular_hbond_candidates": metrics(
            model, records, [i for i in test_ids if records[i]["hbond_count"] > 0]
        ),
        "no_intramolecular_hbond_candidates": metrics(
            model, records, [i for i in test_ids if records[i]["hbond_count"] == 0]
        ),
    }
    (HERE / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
