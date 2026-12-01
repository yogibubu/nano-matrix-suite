"""Audit BDPCS3 pairs omitted from the frozen training dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import Structure, kabsch_align, rotational_constants_MHz
from matrix_geomlearn.data import angle_degrees, prepare_pair, read_xyz
from matrix_geomlearn.postprocess import correct_optimized_geometry
from matrix_geomlearn.train import read_dataset


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/dataset.pt"
MODEL_DIR = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_higher_order_v1"
REFERENCE_DIR = ROOT / "data/lcb26/geometries/BDPCS3"
SOURCE_DIR = ROOT / "data/lcb26/geometries/XTB_BDPCS3"
OUTPUT = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rmsd(coordinates: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    aligned = kabsch_align(coordinates, reference)
    return float(np.sqrt(np.mean(np.sum((aligned[mask] - reference[mask]) ** 2, axis=1))))


def _constants(symbols: list[str], coordinates: np.ndarray) -> dict[str, float]:
    values = rotational_constants_MHz(Structure(symbols, coordinates.tolist()), isotopic=True)
    return {key: float(value) for key, value in zip("ABC", values)}


def _mean_absolute(values: np.ndarray) -> float | None:
    return float(np.mean(np.abs(values))) if len(values) else None


def _score(name: str, source: Path, reference: Path, *, charge: int,
           multiplicity: int, known_scaffolds: set[str]) -> dict:
    record = prepare_pair(name, source, reference, charge=charge, multiplicity=multiplicity)
    symbols, x0 = read_xyz(source)
    _, target = read_xyz(reference)
    run_dir = OUTPUT / "runs" / name
    correction = correct_optimized_geometry(
        symbols, x0, model_path=MODEL_DIR / "model.pt", run_dir=run_dir,
        charge=charge, multiplicity=multiplicity,
    )
    _, corrected = read_xyz(run_dir / "geometry_corrected.xyz")
    bonds, angles = record["bonds"], record["angles"]
    corrected_bonds = np.linalg.norm(corrected[bonds[:, 0]] - corrected[bonds[:, 1]], axis=1)
    corrected_angles = np.asarray([angle_degrees(corrected, *triple) for triple in angles])
    heavy = np.asarray([symbol != "H" for symbol in symbols])
    constants = {label: _constants(symbols, xyz) for label, xyz in (
        ("reference", target), ("source", x0), ("corrected", corrected),
    )}
    constant_errors = {
        label: {axis: 100.0 * (constants[label][axis] / constants["reference"][axis] - 1.0)
                for axis in "ABC"}
        for label in ("source", "corrected")
    }
    return {
        "name": name, "atom_count": len(symbols), "scaffold_seen_in_training":
            record["scaffold"] in known_scaffolds,
        "hbond_candidate_count": record["hbond_count"],
        "all_atom_rmsd_A": {
            "source": _rmsd(x0, target, np.ones(len(symbols), dtype=bool)),
            "corrected": _rmsd(corrected, target, np.ones(len(symbols), dtype=bool)),
        },
        "heavy_atom_rmsd_A": {
            "source": _rmsd(x0, target, heavy),
            "corrected": _rmsd(corrected, target, heavy),
        },
        "bond_mae_A": {
            "source": _mean_absolute(record["bond_source"] - record["bond_target"]),
            "corrected": _mean_absolute(corrected_bonds - record["bond_target"]),
        },
        "angle_mae_deg": {
            "source": _mean_absolute(record["angle_source"] - record["angle_target"]),
            "corrected": _mean_absolute(corrected_angles - record["angle_target"]),
        },
        "rotational_constants_equilibrium_MHz": constants,
        "rotational_constant_signed_error_percent": constant_errors,
        "realization": correction["realization"],
    }


def main() -> None:
    training_report = json.loads((MODEL_DIR / "report.json").read_text())
    if _sha256(DATASET) != training_report["source_dataset_sha256"]:
        raise ValueError("Training dataset changed")
    if _sha256(MODEL_DIR / "model.pt") != training_report["model_sha256"]:
        raise ValueError("Frozen model changed")
    training_records = read_dataset(DATASET)
    known_names = {record["name"] for record in training_records}
    known_scaffolds = {record["scaffold"] for record in training_records}
    aliases = {
        alias: {"canonical_name": record["name"], "kind": kind}
        for record in training_records
        for kind, field in (("duplicate_source", "duplicate_aliases"),
                            ("conflicting_reference", "conflicting_reference_aliases"))
        for alias in record.get(field, [])
    }
    reference_manifest = json.loads((REFERENCE_DIR / "manifest.json").read_text())
    source_manifest = json.loads((SOURCE_DIR / "keymaker_matrix_gfn2_manifest.json").read_text())
    rows = []
    for item in reference_manifest["records"]:
        reference = ROOT / item["target_xyz"]
        name = reference.stem
        if f"BDPCS3:{name}" in known_names:
            continue
        source = SOURCE_DIR / reference.name
        source_record = source_manifest["records"].get(name)
        if source_record is None or source_record["status"] != "completed":
            raise ValueError(f"Missing converged MATRIX-GFN2 source for {name}")
        if _sha256(reference) != item["target_sha256"]:
            raise ValueError(f"Reference hash changed: {name}")
        if _sha256(source) != source_record["output_sha256"]:
            raise ValueError(f"Source hash changed: {name}")
        row = _score(name, source, reference, charge=source_record["charge"],
                     multiplicity=source_record["multiplicity"],
                     known_scaffolds=known_scaffolds)
        row["training_alias"] = aliases.get(f"BDPCS3:{name}")
        rows.append(row)
    if not rows:
        raise ValueError("No BDPCS3 pairs outside the training dataset")
    summary = {
        metric: {stage: float(np.mean([row[metric][stage] for row in rows]))
                 for stage in ("source", "corrected")}
        for metric in ("all_atom_rmsd_A", "heavy_atom_rmsd_A", "bond_mae_A", "angle_mae_deg")
    }
    summary["heavy_atom_improved_count"] = sum(
        row["heavy_atom_rmsd_A"]["corrected"] < row["heavy_atom_rmsd_A"]["source"]
        for row in rows
    )
    summary["rotational_constant_absolute_percent_error_mean"] = {
        stage: float(np.mean([
            abs(value) for row in rows
            for value in row["rotational_constant_signed_error_percent"][stage].values()
        ])) for stage in ("source", "corrected")
    }
    report = {
        "schema": "matrix.geomlearn.bdpcs3_additional_pairs.v1",
        "reference": "BDPCS3 equilibrium geometry; no experimental constants",
        "selection": "BDPCS3 reference pairs absent as canonical records from the frozen training dataset",
        "limitation": "All selected pairs are duplicate-source or conflicting-reference aliases of training records; none is an independent prospective test.",
        "rmsd_alignment": "All-atom Kabsch fit for both all-atom and heavy-atom RMSD",
        "model_sha256": training_report["model_sha256"],
        "source_dataset_sha256": training_report["source_dataset_sha256"],
        "molecule_count": len(rows),
        "independent_candidate_count": sum(
            row["training_alias"] is None and not row["scaffold_seen_in_training"]
            for row in rows
        ),
        "summary": summary,
        "rows": rows,
    }
    path = OUTPUT / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(path), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
