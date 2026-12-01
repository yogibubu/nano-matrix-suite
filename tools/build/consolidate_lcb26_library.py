#!/usr/bin/env python3
"""Idempotently integrate the completed LCB25 electronic records into LCB26.

Only exact source-geometry/result pairs are promoted.  This prevents stale
batch shards, macOS metadata and basename collisions from entering the
unified library.  CM5/Mayer observations remain byte-for-byte scientific
inputs; radical spin populations are intentionally deferred to the declared
second pass.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

ATOMIC_NUMBERS = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
    "Cl": 17, "Br": 35, "I": 53, "Si": 14, "B": 5, "Li": 3,
}


def _safe_stem(path: Path) -> str:
    stem = path.stem
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in stem)


def _source_xyz_paths(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*.xyz")
        if "__MACOSX" not in path.parts and not path.name.startswith("._")
    )


def _normalize_record(record: dict[str, Any], *, identifier: str, geometry: str) -> dict[str, Any]:
    atoms = [str(atom) for atom in record.get("atoms", ())]
    electron_count = sum(ATOMIC_NUMBERS.get(atom, 0) for atom in atoms)
    # All current LCB25 jobs were neutral.  Keep this explicit so a future
    # charged batch cannot be silently assigned a wrong multiplicity.
    charge = int(record.get("molecular_charge", record.get("charge", 0)))
    electron_count -= charge
    odd_electron = electron_count % 2 == 1
    record["schema"] = "matrix.lcb26.electronic_enrichment.v1"
    record["identifier"] = identifier
    record["source_library"] = "LCB26"
    record["source_dataset"] = "PCS2"
    record["geometry_source"] = "LCB26"
    record["source_geometry"] = geometry
    record["protocol_stage"] = "LCB26_ELECTRONIC_ENRICHMENT_L0"
    record["molecular_charge"] = charge
    record["electron_count"] = electron_count
    record["multiplicity"] = int(record.get("multiplicity", 2 if odd_electron else 1))
    record["spin_population_status"] = (
        "DEFERRED_RADICAL_SECOND_PASS" if odd_electron else "NOT_REQUIRED_CLOSED_SHELL"
    )
    # Spin data are not part of this pass, even if a stale worker wrote them.
    record.pop("spin_populations_e", None)
    record.pop("spin_population_present", None)
    return record


def promote(lcb26_root: Path, lcb25_root: Path) -> dict[str, Any]:
    source_xyz = _source_xyz_paths(lcb25_root / "xyz")
    if not source_xyz:
        raise ValueError(f"no LCB25 XYZ sources found under {lcb25_root / 'xyz'}")
    source_root = (lcb25_root / "xyz").resolve()
    enriched_source = (lcb25_root / "enriched").resolve()
    pairs: list[tuple[Path, Path]] = []
    for xyz in source_xyz:
        relative = xyz.resolve().relative_to(source_root)
        result = enriched_source / relative.with_suffix(".cm5_mayer.json")
        if not result.is_file():
            raise FileNotFoundError(f"missing exact enrichment for {relative}: {result}")
        pairs.append((xyz, result))
    names = [_safe_stem(xyz) for xyz, _ in pairs]
    duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicate_names:
        raise ValueError(f"LCB26 PCS2 geometry name collision: {duplicate_names}")

    geometry_target = lcb26_root / "geometries" / "PCS2"
    enriched_target = lcb26_root / "enriched" / "PCS2"
    geometry_target.mkdir(parents=True, exist_ok=True)
    enriched_target.mkdir(parents=True, exist_ok=True)
    expected = {f"{name}.cm5_mayer.json" for name in names}
    for stale in enriched_target.glob("*.cm5_mayer.json"):
        if stale.name not in expected:
            stale.unlink()
    for stale in geometry_target.glob("*.xyz"):
        if stale.name not in {f"{name}.xyz" for name in names}:
            stale.unlink()

    records = []
    source_paths: list[Path] = []
    for (xyz, result), name in zip(pairs, names):
        geometry_name = f"geometries/PCS2/{name}.xyz"
        identifier = f"LCB26:PCS2:{name}"
        record = json.loads(result.read_text(encoding="utf-8"))
        record = _normalize_record(record, identifier=identifier, geometry=geometry_name)
        destination = enriched_target / f"{name}.cm5_mayer.json"
        destination.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        shutil.copy2(xyz, geometry_target / f"{name}.xyz")
        records.append(record)
        source_paths.append(xyz)

    return {"records": records, "source_paths": source_paths, "geometry_count": len(pairs)}


def annotate_rings_with_oracle(lcb26_root: Path, promoted: dict[str, Any]) -> None:
    """Run the resident ORACLE perception and persist its ring authority."""

    from matrix_oracle import analyze_structure

    target = lcb26_root / "enriched" / "PCS2"
    with TemporaryDirectory(prefix="lcb26-oracle-") as temporary:
        temporary_root = Path(temporary)
        for record, source in zip(promoted["records"], promoted["source_paths"]):
            output = temporary_root / f"{record['identifier'].replace(':', '_')}.xyzin"
            result = analyze_structure(
                source,
                output,
                source_kind="xyz",
                validate=True,
            )
            record["oracle_audit"] = {
                "schema": "matrix.oracle.analysis.v2",
                "status": result.status,
                "atom_count": result.atom_count,
                "bond_count": result.bond_count,
                "ring_count": result.ring_count,
                "point_group": result.point_group,
                "topology_sha256": result.topology_sha256,
                "primitive_count": result.primitive_count,
                "primitive_b_matrix_rank": result.primitive_b_matrix_rank,
                "primitive_b_matrix_sha256": result.primitive_b_matrix_sha256,
            }
            destination = target / f"{Path(record['source_geometry']).stem}.cm5_mayer.json"
            destination.write_text(
                json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcb26-root", type=Path, required=True)
    parser.add_argument("--lcb25-root", type=Path, required=True)
    parser.add_argument(
        "--skip-oracle-rings",
        action="store_true",
        help="do not run ORACLE; leaves ring_count unset until an explicit perception pass",
    )
    args = parser.parse_args()
    result = promote(args.lcb26_root.expanduser().resolve(), args.lcb25_root.expanduser().resolve())
    if not args.skip_oracle_rings:
        annotate_rings_with_oracle(args.lcb26_root.expanduser().resolve(), result)
    # The index builder is deliberately imported only after promotion so this
    # tool remains usable in the ORACLE worker environment.
    from matrix_link.lcb26_index import build_lcb26_index

    index = build_lcb26_index(args.lcb26_root)
    previous_manifest: dict[str, Any] = {}
    manifest_path = args.lcb26_root / "manifest.json"
    if manifest_path.is_file():
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_manifest = {}
    manifest = {
        "schema": "matrix.lcb26.unified_library_manifest.v2",
        "library": "LCB26",
        "purpose": "Unified geometry/electronic reference library for ORACLE and ARCHITECT",
        "datasets": {"PCS2": len(result["records"]), "PL2": sum(1 for row in index["records"] if row["dataset"] == "PL2")},
        "record_count": int(index["record_count"]),
        "raw_cm5_preserved": True,
        "mayer_orders_preserved": True,
        "hbond_depuration": "deferred_to_use_time",
        "radical_spin_density": "deferred_to_second_pass",
        "ring_count_authority": "ORACLE",
        "query_index": "enriched/index.json",
        # Keep the audited PL2 catalog entries available to human and machine
        # consumers while the unified query index remains the fast interface.
        "entries": previous_manifest.get("entries", []),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"INTEGRATED {len(result['records'])} PCS2 records; LCB26 INDEXED {index['record_count']} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
