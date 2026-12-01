"""Reproducible integrity audit and conservative deduplication for LCB25 pairs."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .chemistry import Atom, distance, infer_bonds


# These records are excluded only because the files themselves provide direct,
# reproducible evidence of a bad label. The raw archives are never modified.
KNOWN_INVALID = {
    "acetylbenzene.xyz": (
        "mislabelled_structure",
        "Formula C8H6 and geometry are duplicates of phenylacetylene; acetylbenzene should contain oxygen.",
    ),
    "1,3-dihydro-1,4-benzodiazepin-2-one.xyz": (
        "mislabelled_structure",
        "Exact HPCS2/PCS2 duplicate with formula C8H8O2 and no nitrogen, incompatible with the name.",
    ),
    "6,11-dihydro-5H-benzo[b][1]benzazepine.xyz": (
        "mislabelled_structure",
        "Exact HPCS2/PCS2 duplicate with formula C8H8O2 and no nitrogen, incompatible with the name.",
    ),
}

# Preferred representative for genuine synonym/spelling duplicate groups.
PREFERRED_CANONICAL = {
    "ethene.xyz",
    "ethyne.xyz",
    "naphthalene.xyz",
    "phenylacetylene.xyz",
    "1,3-butadiyne.xyz",
}


def read_xyz(path: Path) -> list[Atom]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_atoms = int(lines[0].strip())
    records = lines[2 : 2 + n_atoms]
    if len(records) != n_atoms:
        raise ValueError(f"Incomplete XYZ: {path}")
    return [Atom(fields[0], tuple(map(float, fields[1:4]))) for fields in map(str.split, records)]


def formula(atoms: list[Atom]) -> str:
    counts = Counter(atom.symbol for atom in atoms)
    return "".join(f"{symbol}{counts[symbol]}" for symbol in sorted(counts))


def geometry_vector(atoms: list[Atom]) -> list[tuple[str, str, float]]:
    values = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            symbols = sorted((atoms[i].symbol, atoms[j].symbol))
            values.append((symbols[0], symbols[1], distance(atoms[i], atoms[j])))
    return sorted(values)


def geometry_rms(first: list[Atom], second: list[Atom]) -> float:
    if formula(first) != formula(second) or len(first) != len(second):
        return math.inf
    left = geometry_vector(first)
    right = geometry_vector(second)
    if [(a, b) for a, b, _ in left] != [(a, b) for a, b, _ in right]:
        return math.inf
    return math.sqrt(sum((x[2] - y[2]) ** 2 for x, y in zip(left, right)) / max(len(left), 1))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _duplicate_groups(
    names: list[str],
    source: dict[str, list[Atom]],
    target: dict[str, list[Atom]],
    tolerance: float,
) -> list[list[str]]:
    parent = {name: name for name in names}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_formula: dict[str, list[str]] = {}
    for name in names:
        by_formula.setdefault(formula(source[name]), []).append(name)
    for candidates in by_formula.values():
        for position, left in enumerate(candidates):
            for right in candidates[position + 1 :]:
                if geometry_rms(source[left], source[right]) > tolerance:
                    continue
                if geometry_rms(target[left], target[right]) <= tolerance:
                    union(left, right)
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(find(name), []).append(name)
    return [sorted(group) for group in groups.values() if len(group) > 1]


def audit_dataset(raw_dir: Path, duplicate_tolerance: float = 1e-5) -> tuple[list[str], dict[str, object]]:
    hpcs_paths = {path.name: path for path in (raw_dir / "HPCS2").glob("*.xyz")}
    pcs_paths = {path.name: path for path in (raw_dir / "PCS2").glob("*.xyz")}
    common = sorted(hpcs_paths.keys() & pcs_paths.keys())
    source = {name: read_xyz(hpcs_paths[name]) for name in common}
    target = {name: read_xyz(pcs_paths[name]) for name in common}
    exclusions: list[dict[str, object]] = []
    invalid_names: set[str] = set()

    for name in common:
        if [atom.symbol for atom in source[name]] != [atom.symbol for atom in target[name]]:
            invalid_names.add(name)
            exclusions.append({"file": name, "reason": "atom_order_or_formula_mismatch"})
            continue
        if set(infer_bonds(source[name])) != set(infer_bonds(target[name])):
            invalid_names.add(name)
            exclusions.append({"file": name, "reason": "connectivity_mismatch"})
    for name, (reason, detail) in KNOWN_INVALID.items():
        if name in common:
            invalid_names.add(name)
            exclusions.append(
                {
                    "file": name,
                    "reason": reason,
                    "detail": detail,
                    "formula": formula(source[name]),
                    "hpcs2_sha256": sha256(hpcs_paths[name]),
                    "pcs2_sha256": sha256(pcs_paths[name]),
                }
            )

    duplicate_groups = _duplicate_groups(common, source, target, duplicate_tolerance)
    duplicate_report = []
    for group in duplicate_groups:
        valid_group = [name for name in group if name not in invalid_names]
        preferred = sorted(set(valid_group) & PREFERRED_CANONICAL)
        canonical = preferred[0] if preferred else (min(valid_group) if valid_group else None)
        members = []
        for name in group:
            members.append(
                {
                    "file": name,
                    "formula": formula(source[name]),
                    "hpcs2_rms_to_canonical": (
                        geometry_rms(source[name], source[canonical]) if canonical else None
                    ),
                    "pcs2_rms_to_canonical": (
                        geometry_rms(target[name], target[canonical]) if canonical else None
                    ),
                }
            )
            if canonical and name != canonical and name not in invalid_names:
                invalid_names.add(name)
                exclusions.append(
                    {
                        "file": name,
                        "reason": "duplicate_of",
                        "canonical": canonical,
                    }
                )
        duplicate_report.append({"canonical": canonical, "members": members})

    retained = [name for name in common if name not in invalid_names]
    report: dict[str, object] = {
        "policy": {
            "raw_archives_modified": False,
            "duplicate_geometry_rms_tolerance_angstrom": duplicate_tolerance,
            "target_based_outlier_filtering": False,
            "smiles_used": False,
        },
        "counts": {
            "hpcs2_files": len(hpcs_paths),
            "pcs2_files": len(pcs_paths),
            "paired_before_audit": len(common),
            "retained_after_audit": len(retained),
            "excluded": len(invalid_names),
        },
        "unpaired_hpcs2": sorted(hpcs_paths.keys() - pcs_paths.keys()),
        "unpaired_pcs2": sorted(pcs_paths.keys() - hpcs_paths.keys()),
        "duplicate_groups": duplicate_report,
        "exclusions": sorted(exclusions, key=lambda row: str(row["file"])),
        "retained_files": retained,
    }
    return retained, report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/lcb25.audit.json"))
    args = parser.parse_args()
    _, report = audit_dataset(args.raw_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    main()
