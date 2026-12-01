#!/usr/bin/env python3
"""Promote one validated L0 population result onto an LCB26 geometry."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matrix_chem import read_xyz_atoms_coords
from matrix_oracle import analyze_structure


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _formula(atoms: list[str]) -> str:
    counts = Counter(atoms)
    order = (["C"] if "C" in counts else []) + (["H"] if "H" in counts else [])
    order.extend(sorted(element for element in counts if element not in {"C", "H"}))
    return "".join(
        element + (str(counts[element]) if counts[element] != 1 else "")
        for element in order
    )


def integrate(
    population: Path,
    geometry: Path,
    output: Path,
    *,
    name: str,
    canonical_smiles: str,
    geometry_level: str,
    reference_doi: str,
    reference_location: str,
) -> dict[str, object]:
    record = json.loads(population.read_text(encoding="utf-8"))
    atoms, coordinates, comment = read_xyz_atoms_coords(geometry)
    geometry_hash = _sha256(geometry)
    if not bool(record.get("converged")):
        raise ValueError("the L0 population calculation is not converged")
    if str(record.get("geometry_sha256")) != geometry_hash:
        raise ValueError("the L0 result does not match the supplied geometry")
    if tuple(record.get("atoms", ())) != tuple(atoms):
        raise ValueError("the L0 result and geometry have different atom ordering")
    if not np.allclose(
        np.asarray(record.get("coordinates_angstrom"), dtype=float),
        coordinates,
        rtol=0.0,
        atol=5.0e-13,
    ):
        raise ValueError("the L0 result coordinates differ from the supplied geometry")
    cm5 = np.asarray(record.get("cm5_raw_e", ()), dtype=float)
    mayer = np.asarray(record.get("mayer_bond_orders", ()), dtype=float)
    if cm5.shape != (len(atoms),) or mayer.shape != (len(atoms), len(atoms)):
        raise ValueError("the L0 CM5/Mayer payload is incomplete")
    if not np.all(np.isfinite(cm5)) or not np.all(np.isfinite(mayer)):
        raise ValueError("the L0 CM5/Mayer payload is not finite")
    charge = int(record.get("molecular_charge", 0))
    if abs(float(np.sum(cm5)) - charge) > 1.0e-7:
        raise ValueError("the raw CM5 charges do not conserve molecular charge")

    level = str(geometry_level).strip().upper()
    stem = geometry.stem
    identifier = f"LCB26:{level}:{stem}"
    record.update(
        {
            "identifier": identifier,
            "name": str(name),
            "canonical_smiles": str(canonical_smiles),
            "formula": _formula(list(atoms)),
            "source_library": "LCB26",
            "source_dataset": level,
            "source_geometry": f"geometries/{level}/{geometry.name}",
            "geometry_source": "LCB26",
            "geometry_level": level,
            "geometry_comment": comment,
            "geometry_sha256": geometry_hash,
            "r0_geometry_hash": geometry_hash,
            "geometry_reference": {
                "doi": str(reference_doi),
                "location": str(reference_location),
                "role": "L2_GEOMETRY_SOURCE",
            },
        }
    )
    multiplicity = int(record.get("multiplicity", 1))
    if multiplicity == 1:
        record.pop("spin_populations_e", None)
        record.pop("spin_population_present", None)
        record["spin_population_status"] = "NOT_REQUIRED_CLOSED_SHELL"
    else:
        spin = np.asarray(record.get("spin_populations_e", ()), dtype=float)
        if spin.shape != (len(atoms),) or not np.all(np.isfinite(spin)):
            raise ValueError("an open-shell LCB26 record requires finite spin populations")
        record["spin_population_present"] = True
        record["spin_population_status"] = "CALCULATED_OPEN_SHELL"

    with TemporaryDirectory(prefix="lcb26-reference-audit-") as scratch:
        audit = analyze_structure(
            geometry,
            Path(scratch) / f"{stem}.xyzin",
            source_kind="xyz",
            validate=True,
        )
    if audit.status != "PASS":
        raise ValueError(f"ORACLE rejected the LCB26 geometry: {audit.status}")
    record["oracle_audit"] = {
        "schema": "matrix.oracle.analysis.v2",
        "status": audit.status,
        "atom_count": audit.atom_count,
        "bond_count": audit.bond_count,
        "ring_count": audit.ring_count,
        "point_group": audit.point_group,
        "topology_sha256": audit.topology_sha256,
        "primitive_count": audit.primitive_count,
        "primitive_b_matrix_rank": audit.primitive_b_matrix_rank,
        "primitive_b_matrix_sha256": audit.primitive_b_matrix_sha256,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--canonical-smiles", required=True)
    parser.add_argument("--geometry-level", default="L2")
    parser.add_argument("--reference-doi", required=True)
    parser.add_argument("--reference-location", required=True)
    args = parser.parse_args()
    record = integrate(
        args.population.resolve(),
        args.geometry.resolve(),
        args.output.resolve(),
        name=args.name,
        canonical_smiles=args.canonical_smiles,
        geometry_level=args.geometry_level,
        reference_doi=args.reference_doi,
        reference_location=args.reference_location,
    )
    print(json.dumps({
        "identifier": record["identifier"],
        "geometry_sha256": record["geometry_sha256"],
        "spin_population_status": record["spin_population_status"],
        "ring_count": record["oracle_audit"]["ring_count"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
