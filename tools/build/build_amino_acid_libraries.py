#!/usr/bin/env python3
"""Build the dedicated LCB26 amino-acid fragment-library manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from matrix_oracle import (
    AMINO_ACID_FRAGMENT_LIBRARY_SCHEMA,
    GDV_POPULATION_KEYWORD,
    SCIENTIFIC_POPULATION_LEVEL,
    amino_acid_definitions,
)


def build_libraries(lcb26_root: Path | str, completed_root: Path | str, output_root: Path | str) -> dict[str, object]:
    lcb26 = Path(lcb26_root).expanduser().resolve()
    completed = Path(completed_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    definitions = amino_acid_definitions(lcb26)
    libraries = {
        "amino_acids": _build_one_library(definitions, completed, output, "amino_acids", ("I", "II")),
        "aminoacidic_residues": _build_one_library(definitions, completed, output, "aminoacidic_residues", ("C5",)),
    }
    return {"schema": AMINO_ACID_FRAGMENT_LIBRARY_SCHEMA, "libraries": libraries}


def _build_one_library(definitions, completed, output, name, conformers):
    target = output / name
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for definition in definitions:
        row = {
            "one_letter": definition.one_letter,
            "three_letter": definition.three_letter,
            "name": definition.name,
            "family": name,
            "conformers": {},
        }
        for conformer in conformers:
            source = completed / name / definition.three_letter / conformer
            record = _import_conformer(source, target, definition.three_letter, conformer)
            row["conformers"][conformer] = record
        row["status"] = "COMPLETE" if all(_complete(item) for item in row["conformers"].values()) else (
            "PARTIAL" if any(item for item in row["conformers"].values()) else "PENDING_QM"
        )
        rows.append(row)
    payload = {
        "schema": AMINO_ACID_FRAGMENT_LIBRARY_SCHEMA,
        "library": name,
        "scientific_population_level": SCIENTIFIC_POPULATION_LEVEL,
        "gdv_population_keyword": GDV_POPULATION_KEYWORD,
        "records": rows,
        "complete_records": sum(row["status"] == "COMPLETE" for row in rows),
        "partial_records": sum(row["status"] == "PARTIAL" for row in rows),
        "pending_records": sum(row["status"] == "PENDING_QM" for row in rows),
    }
    temporary = target / "manifest.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target / "manifest.json")
    return payload


def _import_conformer(source: Path, target: Path, three_letter: str, conformer: str):
    if not source.is_dir():
        return {}
    destination = target / three_letter / conformer
    destination.mkdir(parents=True, exist_ok=True)
    result = {}
    for key, filename in (("geometry_l1", "geometry-l1.xyzin"), ("geometry_pl1", "geometry-pl1.xyzin"), ("population", "population.json")):
        path = source / filename
        if not path.is_file():
            continue
        target_path = destination / filename
        shutil.copy2(path, target_path)
        if key == "population":
            result.update(json.loads(path.read_text(encoding="utf-8")))
            result["population_artifact"] = str(target_path.relative_to(target))
        else:
            result[key] = str(target_path.relative_to(target))
    return result


def _complete(record: dict[str, object]) -> bool:
    return {"geometry_l1", "geometry_pl1", "cm5_charges_e", "mayer_bond_orders"} <= set(record)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lcb26-root", type=Path, required=True)
    parser.add_argument("--completed-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    payload = build_libraries(args.lcb26_root, args.completed_root, args.output_root)
    print(json.dumps({name: value["complete_records"] for name, value in payload["libraries"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
