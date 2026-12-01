#!/usr/bin/env python3
"""Audit atom contracts for the amino-acid fragment catalog.

The audit is deliberately independent of QM completeness: a pending QM record
is still checked for every geometry that is present.  It also checks the L2
records explicitly referenced by the catalog builder.
"""

from __future__ import annotations

import json
from pathlib import Path

from matrix_chem import read_xyzin_geometry


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "lcb26"
OUT = ROOT / "artifacts" / "amino-fragment-atom-order-audit.json"


def atom_symbols(path: Path) -> list[str]:
    return list(read_xyzin_geometry(path).atoms)


def read_json(path: Path):
    return json.loads(path.read_text())


def audit_library(name: str, variants: tuple[str, ...]) -> dict:
    manifest_path = DATA / name / "manifest.json"
    manifest = read_json(manifest_path)
    rows = []
    for record in manifest["records"]:
        geometries = {}
        errors = []
        for variant in variants:
            conformer = record.get("conformers", {}).get(variant, {})
            present = {}
            for field in ("geometry_l1", "geometry_pl1"):
                raw = conformer.get(field)
                if not raw:
                    continue
                path = DATA / name / raw
                item = {"path": str(path.relative_to(ROOT)), "exists": path.exists()}
                if path.exists():
                    try:
                        item["atoms"] = atom_symbols(path)
                    except Exception as exc:  # pragma: no cover - audit diagnostic
                        item["error"] = f"{type(exc).__name__}: {exc}"
                present[field] = item
            geometries[variant] = present

        sequences = [
            item["atoms"]
            for variant in variants
            for item in geometries[variant].values()
            if "atoms" in item
        ]
        reference = sequences[0] if sequences else None
        if reference is not None:
            for variant in variants:
                for field, item in geometries[variant].items():
                    if "atoms" in item and item["atoms"] != reference:
                        errors.append(f"{variant}.{field}: atom sequence differs")
        for variant in variants:
            for field, item in geometries[variant].items():
                if not item["exists"]:
                    errors.append(f"{variant}.{field}: missing geometry")
                if "error" in item:
                    errors.append(f"{variant}.{field}: {item['error']}")
        rows.append(
            {
                "name": record["name"],
                "three_letter": record.get("three_letter"),
                "status": record.get("status"),
                "variants": geometries,
                "errors": errors,
            }
        )
    return {"manifest": str(manifest_path.relative_to(ROOT)), "records": rows}


def artifact_shape(record: dict, path: Path) -> dict:
    result = {"path": str(path.relative_to(ROOT)), "exists": path.exists()}
    if not path.exists():
        return result
    data = read_json(path)
    result["top_level_keys"] = sorted(data)
    n = record["atom_count"]
    checks = {}
    for key in ("cm5_charges", "hirshfeld_charges", "spin_densities", "cm5", "hirshfeld", "spins"):
        value = data.get(key)
        if isinstance(value, list):
            checks[key] = {"kind": "list", "length": len(value), "valid": len(value) == n}
        elif isinstance(value, dict):
            keys = list(value)
            checks[key] = {
                "kind": "dict",
                "length": len(keys),
                "valid": sorted(str(k) for k in keys) == [str(i) for i in range(1, n + 1)],
            }
    for key in ("mayer_matrix", "mayer_bond_order_matrix"):
        value = data.get(key)
        if isinstance(value, list):
            checks[key] = {
                "kind": "matrix",
                "shape": [len(value), len(value[0]) if value and isinstance(value[0], list) else 0],
                "valid": len(value) == n and all(isinstance(row, list) and len(row) == n for row in value),
            }
    result["artifact_checks"] = checks
    return result


def audit_l2_sources() -> dict:
    catalog = read_json(DATA / "amino_acids.json")
    index = {item["identifier"]: item for item in read_json(DATA / "enriched" / "index.json")["records"]}
    sources = catalog["backbone_sources"] + catalog["peptide_linkage_sources"]
    rows = []
    for identifier in sources:
        record = index.get(identifier)
        if record is None:
            rows.append({"identifier": identifier, "errors": ["not found in enriched index"]})
            continue
        geometry = DATA / record["geometry_path"]
        atoms = atom_symbols(geometry) if geometry.exists() else None
        artifact = DATA / record["record_path"]
        errors = []
        if not geometry.exists():
            errors.append("geometry missing")
        elif len(atoms) != record["atom_count"]:
            errors.append("geometry atom count differs from index")
        if not artifact.exists():
            errors.append("QM artifact missing")
        rows.append(
            {
                "identifier": identifier,
                "dataset": record["dataset"],
                "name": record["name"],
                "atom_count": record["atom_count"],
                "atoms": atoms,
                "geometry": str(geometry.relative_to(ROOT)),
                "artifact": artifact_shape(record, artifact),
                "errors": errors,
            }
        )
    # L2 records in this catalog are paired by conformer; compare each pair.
    pairs = []
    for left, right in zip(catalog["backbone_sources"][::2], catalog["backbone_sources"][1::2]):
        pairs.append((left, right))
    pairs.append(tuple(catalog["peptide_linkage_sources"]))
    for left, right in pairs:
        lrow = next(row for row in rows if row["identifier"] == left)
        rrow = next(row for row in rows if row["identifier"] == right)
        if lrow.get("atoms") != rrow.get("atoms"):
            lrow.setdefault("errors", []).append(f"atom sequence differs from {right}")
            rrow.setdefault("errors", []).append(f"atom sequence differs from {left}")
    return {"catalog_sources": sources, "records": rows, "pairs": [list(pair) for pair in pairs]}


def main() -> int:
    result = {
        "schema": "matrix.audit.amino-fragment-atom-order.v1",
        "root": str(ROOT),
        "amino_acids": audit_library("amino_acids", ("I", "II")),
        "aminoacidic_residues": audit_library("aminoacidic_residues", ("C5", "C7")),
        "l2": audit_l2_sources(),
    }
    result["summary"] = {
        "amino_acid_records": len(result["amino_acids"]["records"]),
        "aminoacidic_residue_records": len(result["aminoacidic_residues"]["records"]),
        "amino_acid_errors": sum(bool(row["errors"]) for row in result["amino_acids"]["records"]),
        "aminoacidic_residue_errors": sum(bool(row["errors"]) for row in result["aminoacidic_residues"]["records"]),
        "l2_records": len(result["l2"]["records"]),
        "l2_errors": sum(bool(row["errors"]) for row in result["l2"]["records"]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], sort_keys=True))
    for section in ("amino_acids", "aminoacidic_residues"):
        for row in result[section]["records"]:
            if row["errors"]:
                print(section, row["name"], row["errors"])
    for row in result["l2"]["records"]:
        if row["errors"]:
            print("l2", row["identifier"], row["errors"])
    return 1 if any(result["summary"][key] for key in ("amino_acid_errors", "aminoacidic_residue_errors", "l2_errors")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
