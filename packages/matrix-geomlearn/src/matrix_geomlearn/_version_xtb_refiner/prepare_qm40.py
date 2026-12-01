"""Prepare deterministic, audited QM40 subsets for geometric pretraining.

QM40 stores one atom per CSV row. ``init_*`` coordinates are GFN2-xTB
preoptimizations and ``final_*`` coordinates are B3LYP/6-31G(2df,p)
optimizations. Output records retain the historical ``hpcs2``/``pcs2`` keys so
the existing trainer can consume them without changing the LCB25 pipeline; the
actual methods are always recorded explicitly in ``source_method`` and
``target_method``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .chemistry import (
    ELEMENTS,
    Atom,
    angle_cosine,
    atom_descriptors,
    distance,
    graph_distances,
    hydrogen_bond_candidates,
    infer_bonds,
    pauling_bond_order,
    scaffold_hash,
    valence_angles,
)
from .prepare import split_from_scaffold


SOURCE_METHOD = "GFN2-xTB (QM40 preoptimization)"
TARGET_METHOD = "B3LYP/6-31G(2df,p) (QM40)"
STRATUM_WEIGHTS = {"CHNO": 0.55, "F": 0.15, "S": 0.20, "Cl": 0.10}


@dataclass(frozen=True)
class Molecule:
    name: str
    smiles: str
    source: list[Atom]
    target: list[Atom]


def iter_qm40_molecules(path: Path) -> Iterator[Molecule]:
    """Stream contiguous per-atom QM40 rows as molecule records."""
    current_id: str | None = None
    current_smiles = ""
    source: list[Atom] = []
    target: list[Atom] = []

    def build() -> Molecule:
        assert current_id is not None
        return Molecule(current_id, current_smiles, list(source), list(target))

    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "Zinc_id", "smile", "atom", "init_x", "init_y", "init_z",
            "final_x", "final_y", "final_z",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"QM40 coordinate table is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            zinc_id = row["Zinc_id"].strip()
            smiles = row["smile"].strip()
            symbol = row["atom"].strip()
            if current_id is not None and zinc_id != current_id:
                yield build()
                source.clear()
                target.clear()
            if zinc_id != current_id:
                current_id = zinc_id
                current_smiles = smiles
            elif smiles != current_smiles:
                raise ValueError(f"Inconsistent SMILES for {zinc_id} at CSV row {row_number}")
            if symbol not in ELEMENTS:
                raise ValueError(f"Unsupported element {symbol!r} at CSV row {row_number}")
            try:
                source_xyz = tuple(float(row[key]) for key in ("init_x", "init_y", "init_z"))
                target_xyz = tuple(float(row[key]) for key in ("final_x", "final_y", "final_z"))
            except ValueError as error:
                raise ValueError(f"Invalid coordinate at CSV row {row_number}") from error
            source.append(Atom(symbol, source_xyz))
            target.append(Atom(symbol, target_xyz))
    if current_id is not None:
        yield build()


def molecule_stratum(symbols: set[str]) -> str:
    if "Cl" in symbols:
        return "Cl"
    if "S" in symbols:
        return "S"
    if "F" in symbols:
        return "F"
    return "CHNO"


def stable_rank(molecule: Molecule, seed: int) -> int:
    value = f"qm40-subset-v1|{seed}|{molecule.smiles}|{molecule.name}"
    return int(hashlib.sha256(value.encode()).hexdigest(), 16)


def stratum_quotas(size: int) -> dict[str, int]:
    quotas = {key: int(size * weight) for key, weight in STRATUM_WEIGHTS.items()}
    quotas["CHNO"] += size - sum(quotas.values())
    return quotas


def select_candidate_pool(
    csv_path: Path,
    subset_size: int,
    seed: int,
    min_atoms: int,
    max_atoms: int,
    candidate_factor: int,
) -> tuple[dict[str, list[Molecule]], dict[str, object]]:
    """Keep only the lowest deterministic hashes in each chemical stratum."""
    quotas = stratum_quotas(subset_size)
    heaps: dict[str, list[tuple[int, str, Molecule]]] = {key: [] for key in quotas}
    seen_smiles: set[str] = set()
    counts: Counter[str] = Counter()
    total = duplicate_smiles = outside_size = 0
    for molecule in iter_qm40_molecules(csv_path):
        total += 1
        if molecule.smiles in seen_smiles:
            duplicate_smiles += 1
            continue
        seen_smiles.add(molecule.smiles)
        if not min_atoms <= len(molecule.source) <= max_atoms:
            outside_size += 1
            continue
        stratum = molecule_stratum({atom.symbol for atom in molecule.source})
        counts[stratum] += 1
        limit = max(quotas[stratum] * candidate_factor, quotas[stratum] + 32)
        rank = stable_rank(molecule, seed)
        item = (-rank, molecule.name, molecule)
        heap = heaps[stratum]
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    pools = {
        key: [item[2] for item in sorted(heap, key=lambda item: (-item[0], item[1]))]
        for key, heap in heaps.items()
    }
    report = {
        "molecules_streamed": total,
        "duplicate_smiles_skipped": duplicate_smiles,
        "outside_atom_count_range": outside_size,
        "eligible_by_stratum": dict(counts),
        "candidate_pool_by_stratum": {key: len(value) for key, value in pools.items()},
        "requested_quotas": quotas,
    }
    return pools, report


def load_blocked_lcb25_scaffolds(path: Path) -> tuple[set[str], dict[str, int]]:
    blocked: set[str] = set()
    counts: Counter[str] = Counter()
    if not path.is_file():
        return blocked, {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["split"] in {"validation", "test"}:
                blocked.add(record["scaffold"])
                counts[record["split"]] += 1
    return blocked, dict(counts)


def _connected(n_atoms: int, bonds: list[tuple[int, int]]) -> bool:
    return bool(n_atoms) and all(value >= 0 for value in graph_distances(n_atoms, bonds, 0))


def _kabsch_rmsd(source: list[Atom], target: list[Atom]) -> float:
    left = np.asarray([atom.xyz for atom in source], dtype=np.float64)
    right = np.asarray([atom.xyz for atom in target], dtype=np.float64)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    u, _, vh = np.linalg.svd(left.T @ right)
    correction = np.ones(3)
    correction[-1] = np.sign(np.linalg.det(u @ vh))
    aligned = left @ (u @ np.diag(correction) @ vh)
    return float(np.sqrt(np.mean(np.sum((aligned - right) ** 2, axis=1))))


def _angle(atoms: list[Atom], triple: tuple[int, int, int]) -> float:
    i, j, k = triple
    cosine = max(-1.0, min(1.0, angle_cosine(atoms[i], atoms[j], atoms[k])))
    return math.acos(cosine)


def audit_molecule(
    molecule: Molecule,
    blocked_scaffolds: set[str],
    decay: float,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    symbols = [atom.symbol for atom in molecule.source]
    detail: dict[str, object] = {
        "name": molecule.name,
        "smiles": molecule.smiles,
        "atom_count": len(symbols),
        "stratum": molecule_stratum(set(symbols)),
    }
    if symbols != [atom.symbol for atom in molecule.target]:
        detail["reason"] = "atom_order_or_formula_mismatch"
        return None, detail
    coordinates = [value for atom in molecule.source + molecule.target for value in atom.xyz]
    if not all(math.isfinite(value) for value in coordinates):
        detail["reason"] = "non_finite_coordinate"
        return None, detail
    source_bonds = infer_bonds(molecule.source)
    target_bonds = infer_bonds(molecule.target)
    if not source_bonds:
        detail["reason"] = "no_covalent_bonds"
        return None, detail
    if not _connected(len(symbols), source_bonds):
        detail["reason"] = "disconnected_source_graph"
        return None, detail
    if source_bonds != target_bonds:
        detail["reason"] = "connectivity_mismatch"
        detail["source_bond_count"] = len(source_bonds)
        detail["target_bond_count"] = len(target_bonds)
        return None, detail
    scaffold = scaffold_hash(molecule.source, source_bonds)
    if scaffold in blocked_scaffolds:
        detail["reason"] = "lcb25_validation_or_test_scaffold_overlap"
        detail["scaffold"] = scaffold
        return None, detail

    angles = valence_angles(len(symbols), source_bonds)
    hydrogen_bonds = hydrogen_bond_candidates(molecule.source, source_bonds)
    bond_deltas = [
        distance(molecule.target[i], molecule.target[j])
        - distance(molecule.source[i], molecule.source[j])
        for i, j in source_bonds
    ]
    angle_deltas = [
        (_angle(molecule.target, triple) - _angle(molecule.source, triple)) * 180.0 / math.pi
        for triple in angles
    ]
    rmsd = _kabsch_rmsd(molecule.source, molecule.target)
    detail.update(
        {
            "reason": "retained",
            "scaffold": scaffold,
            "split": split_from_scaffold(scaffold),
            "bond_count": len(source_bonds),
            "angle_count": len(angles),
            "hbond_candidate_count": len(hydrogen_bonds),
            "kabsch_rmsd_angstrom": rmsd,
            "max_abs_bond_delta_angstrom": max(map(abs, bond_deltas), default=0.0),
            "max_abs_angle_delta_degrees": max(map(abs, angle_deltas), default=0.0),
            "bond_deltas_angstrom": bond_deltas,
            "angle_deltas_degrees": angle_deltas,
        }
    )
    record: dict[str, object] = {
        "name": molecule.name,
        "smiles": molecule.smiles,
        "split": detail["split"],
        "scaffold": scaffold,
        "source_method": SOURCE_METHOD,
        "target_method": TARGET_METHOD,
        "total_charge": 0,
        "multiplicity": 1,
        "symbols": symbols,
        "atomic_numbers": [atom.atomic_number for atom in molecule.source],
        "masses": [atom.mass for atom in molecule.source],
        "hpcs2": [list(atom.xyz) for atom in molecule.source],
        "pcs2": [list(atom.xyz) for atom in molecule.target],
        "bonds": [
            {
                "atoms": [i, j],
                "distance": distance(molecule.source[i], molecule.source[j]),
                "pauling_order": pauling_bond_order(
                    molecule.source[i], molecule.source[j], decay
                ),
            }
            for i, j in source_bonds
        ],
        "angles": [list(value) for value in angles],
        "hydrogen_bonds": hydrogen_bonds,
        "atom_descriptors": atom_descriptors(
            molecule.source, source_bonds, decay, hydrogen_bonds
        ),
    }
    return record, detail


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean_abs": 0.0, "p95_abs": 0.0, "max_abs": 0.0}
    absolute = np.abs(np.asarray(values, dtype=np.float64))
    return {
        "count": len(values),
        "mean_abs": float(absolute.mean()),
        "p95_abs": float(np.percentile(absolute, 95)),
        "max_abs": float(absolute.max()),
    }


def prepare_qm40(
    csv_path: Path,
    output: Path,
    lcb25_dataset: Path,
    subset_size: int = 1000,
    seed: int = 20261010,
    min_atoms: int = 3,
    max_atoms: int = 26,
    candidate_factor: int = 4,
    decay: float = 0.30,
) -> dict[str, object]:
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")
    if min_atoms <= 0 or max_atoms < min_atoms:
        raise ValueError("invalid atom-count range")
    pools, selection_report = select_candidate_pool(
        csv_path, subset_size, seed, min_atoms, max_atoms, candidate_factor
    )
    blocked_scaffolds, blocked_split_counts = load_blocked_lcb25_scaffolds(lcb25_dataset)
    quotas = stratum_quotas(subset_size)
    retained: list[dict[str, object]] = []
    retained_audit: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    unprocessed: list[Molecule] = []
    audited_names: set[str] = set()

    for stratum in STRATUM_WEIGHTS:
        accepted = 0
        for molecule in pools[stratum]:
            if accepted >= quotas[stratum]:
                unprocessed.append(molecule)
                continue
            audited_names.add(molecule.name)
            record, detail = audit_molecule(molecule, blocked_scaffolds, decay)
            if record is None:
                exclusions.append(detail)
                continue
            retained.append(record)
            retained_audit.append(detail)
            accepted += 1

    if len(retained) < subset_size:
        for molecule in sorted(unprocessed, key=lambda value: stable_rank(value, seed)):
            if len(retained) >= subset_size:
                break
            if molecule.name in audited_names:
                continue
            audited_names.add(molecule.name)
            record, detail = audit_molecule(molecule, blocked_scaffolds, decay)
            if record is None:
                exclusions.append(detail)
                continue
            retained.append(record)
            retained_audit.append(detail)

    if len(retained) < subset_size:
        raise RuntimeError(
            f"Only {len(retained)} audited molecules available for requested subset of {subset_size}"
        )
    retained.sort(key=lambda row: str(row["name"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for record in retained:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    split_counts = Counter(str(row["split"]) for row in retained)
    stratum_counts = Counter(str(row["stratum"]) for row in retained_audit)
    element_counts = Counter(
        symbol for row in retained for symbol in row["symbols"]  # type: ignore[union-attr]
    )
    sizes = [len(row["symbols"]) for row in retained]  # type: ignore[arg-type]
    bond_deltas = [
        value for row in retained_audit for value in row["bond_deltas_angstrom"]  # type: ignore[union-attr]
    ]
    angle_deltas = [
        value for row in retained_audit for value in row["angle_deltas_degrees"]  # type: ignore[union-attr]
    ]
    summary: dict[str, object] = {
        "source_method": SOURCE_METHOD,
        "target_method": TARGET_METHOD,
        "molecules": len(retained),
        "selection_seed": seed,
        "atom_count_filter": {"min": min_atoms, "max": max_atoms},
        "atom_count": {
            "min": min(sizes),
            "max": max(sizes),
            "mean": sum(sizes) / len(sizes),
        },
        "split_counts": dict(split_counts),
        "stratum_counts": dict(stratum_counts),
        "elements": dict(sorted(element_counts.items())),
        "bonds": sum(len(row["bonds"]) for row in retained),  # type: ignore[arg-type]
        "angles": sum(len(row["angles"]) for row in retained),  # type: ignore[arg-type]
        "hydrogen_bond_candidates": sum(
            len(row["hydrogen_bonds"]) for row in retained  # type: ignore[arg-type]
        ),
        "bond_delta_angstrom": _distribution(bond_deltas),
        "angle_delta_degrees": _distribution(angle_deltas),
        "molecules_exceeding_model_bond_bound": sum(
            float(row["max_abs_bond_delta_angstrom"]) > 0.10 for row in retained_audit
        ),
        "molecules_exceeding_model_angle_bound": sum(
            float(row["max_abs_angle_delta_degrees"]) > 10.0 for row in retained_audit
        ),
    }
    audit = {
        "policy": {
            "source_csv_modified": False,
            "target_based_outlier_filtering": False,
            "connectivity_must_match": True,
            "molecules_must_be_connected": True,
            "deduplication": "exact QM40 SMILES before deterministic selection",
            "lcb25_leakage_filter": "exclude scaffold hashes present in LCB25 validation or test",
        },
        "input": {
            "coordinate_csv": str(csv_path),
            "lcb25_dataset_read_only": str(lcb25_dataset),
            "blocked_lcb25_scaffolds": len(blocked_scaffolds),
            "blocked_lcb25_split_counts": blocked_split_counts,
        },
        "selection": selection_report,
        "counts": {
            "requested": subset_size,
            "retained": len(retained),
            "audited_candidates": len(audited_names),
            "excluded_audited_candidates": len(exclusions),
            "exclusion_reasons": dict(Counter(str(row["reason"]) for row in exclusions)),
        },
        "retained": retained_audit,
        "exclusions": exclusions,
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    output.with_suffix(".audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/external/qm40/extracted/QM40 dataset/QM40_xyz.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/qm40/processed/qm40-1k.jsonl"),
    )
    parser.add_argument(
        "--lcb25-dataset", type=Path, default=Path("data/processed/lcb25.jsonl")
    )
    parser.add_argument("--subset-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--min-atoms", type=int, default=3)
    parser.add_argument("--max-atoms", type=int, default=26)
    parser.add_argument("--candidate-factor", type=int, default=4)
    parser.add_argument("--pauling-decay", type=float, default=0.30)
    args = parser.parse_args()
    summary = prepare_qm40(
        args.csv,
        args.output,
        args.lcb25_dataset,
        args.subset_size,
        args.seed,
        args.min_atoms,
        args.max_atoms,
        args.candidate_factor,
        args.pauling_decay,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
