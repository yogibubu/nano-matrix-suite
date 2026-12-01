"""Audit the existing LCB26 MP2 geometry/Hessian split for local calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "benchmarks/xtb_hessian_transferability/campaign.v1.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_target_audit_20261003.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _xyz_symbols(path: Path) -> tuple[str, ...]:
    lines = path.read_text().splitlines()
    atom_count = int(lines[0].strip())
    symbols = tuple(line.split()[0] for line in lines[2:2 + atom_count])
    if len(symbols) != atom_count:
        raise ValueError(f"XYZ atom count is inconsistent: {path}")
    return symbols


def build_report() -> dict[str, object]:
    campaign = json.loads(CAMPAIGN.read_text())
    cases = []
    split_counts = {"train": 0, "validation": 0, "external_validation": 0}
    for entry in campaign["cases"]:
        if entry["status"] != "COMPLETE" or entry["split"] not in split_counts:
            raise ValueError(f"incomplete or unrecognized LCB26 case: {entry['id']}")
        split_counts[entry["split"]] += 1
        record_path = ROOT / entry["harmonic_record"]
        geometry_path = ROOT / entry["geometry"]
        record = json.loads(record_path.read_text())
        symbols = tuple(record["atoms"])
        count = len(symbols)
        coordinates = np.asarray(
            record["mp2_optimized_coordinates_angstrom_in_lcb26_frame"], dtype=float
        )
        hessian = np.asarray(record["cartesian_hessian"]["values"], dtype=float)
        if (record["parent_identifier"] != entry["lcb26_identifier"]
                or record["electronic_structure"]["method"] != "MP2"
                or record["electronic_structure"]["basis"] != "def2-TZVP"
                or record["cartesian_hessian"]["units"] != "hartree/bohr^2"
                or count != entry["atoms"] or symbols != _xyz_symbols(geometry_path)
                or coordinates.shape != (count, 3)
                or hessian.shape != (3 * count, 3 * count)
                or not np.all(np.isfinite(coordinates))
                or not np.all(np.isfinite(hessian))):
            raise ValueError(f"LCB26 target identity, unit, or shape mismatch: {entry['id']}")
        atom_map = record["atom_map"]["lcb26_to_mp2_one_based"]
        if sorted(atom_map) != list(range(1, count + 1)):
            raise ValueError(f"LCB26 atom map is not a permutation: {entry['id']}")
        asymmetry = float(np.max(np.abs(hessian - hessian.T)))
        if asymmetry > 1.0e-8:
            raise ValueError(f"LCB26 analytic Hessian is asymmetric: {entry['id']}")
        cases.append({
            "id": entry["id"],
            "split": entry["split"],
            "lcb26_identifier": entry["lcb26_identifier"],
            "atoms": count,
            "charge": record["electronic_structure"]["charge"],
            "multiplicity": record["electronic_structure"]["multiplicity"],
            "harmonic_record": entry["harmonic_record"],
            "harmonic_record_sha256": _sha256(record_path),
            "source_geometry": entry["geometry"],
            "source_geometry_sha256": _sha256(geometry_path),
            "target_coordinates_field": "mp2_optimized_coordinates_angstrom_in_lcb26_frame",
            "target_hessian_field": "cartesian_hessian.values",
            "hessian_max_asymmetry_hartree_per_bohr2": asymmetry,
        })
    if (
        split_counts["train"] < 13
        or split_counts["validation"] != 7
        or split_counts["external_validation"] != 2
    ):
        raise ValueError(f"LCB26 calibration split changed: {split_counts}")
    return {
        "schema": "matrix.localized_gfn2_lcb26_target_audit.v1",
        "source_campaign": str(CAMPAIGN.relative_to(ROOT)),
        "source_campaign_sha256": _sha256(CAMPAIGN),
        "reference_method": "MP2/def2-TZVP",
        "target_quantities": ["optimized Cartesian geometry", "analytic Cartesian Hessian"],
        "geometry_units": "angstrom",
        "hessian_units": "hartree/bohr^2",
        "split_counts": split_counts,
        "cases": cases,
    }


if __name__ == "__main__":
    report = build_report()
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Audited {len(report['cases'])} LCB26 harmonic targets: {REPORT}")
