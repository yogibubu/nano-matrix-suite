#!/usr/bin/env python3
"""Strict LCB26 leave-one-out validation using MATRIX/SWITCH only."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz, write_xyz
from matrix_fragments import (
    assemble_l1_parameter_geometry,
    assemble_overlapping_fragments,
    read_xyz_switch_graph,
    write_overlap_assembly,
)
from matrix_oracle.lcb26_mapping import L2MappingError, compare_assembly_to_l2
from matrix_smith.survibfit.synthon_similarity import (
    compare_molecules,
    fit_gaussian_model,
    gaussian_similarity,
)
from matrix_switch import (
    canonical_smiles,
    find_substructure_matches,
    graph_from_topology,
    parse_smiles,
    smiles_to_cartesian,
)
from matrix_oracle import query_lcb26_l1_geometry


TARGET_ID = "1,3-dihydroxyacetone-c-c"
TARGET_SMILES = "OCC(=O)CO"
CONFORMER_LABEL = "c,c"


def _descriptor_matrix(record: dict) -> np.ndarray:
    rows = []
    for atom in record.get("synthon_descriptors", ()):
        rows.append([
            float(atom.get("cm5_charge_e", 0.0)),
            float(atom.get("covalency", 0.0)),
            float(atom.get("pi_index", 0.0)),
            float(atom.get("pi_pi_index", 0.0)),
            float(atom.get("sigma_index", 0.0)),
            float(atom.get("zeff_normalized", 0.0)),
            float(atom.get("atomic_number", 0.0)),
        ])
    if not rows:
        raise ValueError("record has no synthon descriptors")
    return np.asarray(rows, dtype=float)


def _global_donor_ranking(
    target_record: Path,
    target_ring_count: int,
    donor_entries: list[tuple[dict, Path, Path]],
) -> list[dict]:
    """Use the existing MATRIX synthon-Gaussian similarity for all donors."""
    target = json.loads(target_record.read_text(encoding="utf-8"))
    target_model = fit_gaussian_model(_descriptor_matrix(target), regularization=5.0e-2)
    ranking = []
    for entry, geometry_path, record_path in donor_entries:
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            synthon = gaussian_similarity(
                target_model,
                fit_gaussian_model(_descriptor_matrix(record), regularization=5.0e-2),
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
        donor_ring_count = int(entry.get("ring_count", 0))
        ring = 1.0 if donor_ring_count == target_ring_count else float(np.exp(-4.0))
        ranking.append({
            "identifier": str(entry.get("id", entry.get("identifier", ""))),
            "geometry_path": str(geometry_path),
            "similarity_combined": float(0.75 * synthon + 0.25 * ring),
            "similarity_synthon_gaussian": float(synthon),
            "similarity_ring_gaussian": float(ring),
        })
    ranking.sort(key=lambda row: (-row["similarity_combined"], row["identifier"]))
    if not ranking:
        raise ValueError("global Gaussian synthon ranking produced no usable donor")
    return ranking


def _global_l1_donor_ranking(
    target_smiles: str,
    donor_entries: list[tuple[dict, Path]],
    scratch: Path,
) -> list[dict]:
    """Rank geometry-only L1 donors with MATRIX's Gaussian synthon metric."""
    target_geometry = smiles_to_cartesian(target_smiles, title="SWITCH target proxy")
    target_proxy = scratch / "switch_target_proxy.xyz"
    write_xyz(
        target_proxy,
        target_geometry.atoms,
        target_geometry.coordinates_angstrom,
        comment=target_geometry.comment,
    )
    ranking = []
    for entry, geometry_path in donor_entries:
        try:
            comparison = compare_molecules(
                target_proxy,
                geometry_path,
                covariance_mode="full",
                regularization=5.0e-2,
                standardize=True,
                include_ring_comparison=False,
            )
        except Exception:
            continue
        ranking.append({
            "identifier": str(entry["identifier"]),
            "geometry_path": str(geometry_path),
            "similarity_combined": float(comparison["similarity_combined"]),
            "similarity_synthon_gaussian": float(comparison["similarity_exp_minus_db"]),
            "similarity_ring_gaussian": None,
        })
    ranking.sort(key=lambda row: (-row["similarity_combined"], row["identifier"]))
    if not ranking:
        raise ValueError("global L1 Gaussian synthon ranking produced no usable donor")
    return ranking


def _entry_geometry(root: Path, entry: dict) -> Path:
    value = entry.get("geometry", entry.get("geometry_path"))
    if not value:
        raise ValueError(f"entry has no geometry: {entry}")
    return root / str(value)


def _l1_human_label(row: dict, path: Path) -> str:
    """Describe an L1 donor without relying on its internal filename code."""
    geometry = read_xyz(path)
    counts: dict[str, int] = {}
    for symbol in geometry.atoms:
        counts[symbol] = counts.get(symbol, 0) + 1
    formula = "".join(
        symbol + (str(counts[symbol]) if counts[symbol] != 1 else "")
        for symbol in sorted(counts, key=lambda item: (item != "C", item != "H", item))
    )
    graph = _heavy_switch_graph(read_xyz_switch_graph(path))
    structure = canonical_smiles(graph)
    identifier = str(row.get("identifier", path.stem))
    return f"L1 {formula}; struttura {structure}; id archivio {identifier}"


def _best_complete_secondary_fragment(canonical_target: str, ranking: list[dict]) -> Path | None:
    """Select a missing-part donor from existing MCS overlap quality."""
    if len(ranking) < 2:
        return None
    seed = Path(ranking[0]["geometry_path"])
    target_heavy_count = len(parse_smiles(canonical_target).atoms)
    target_graph = parse_smiles(canonical_target)
    choices = []
    for row in ranking[1:32]:
        candidate = Path(row["geometry_path"])
        candidate_graph = read_xyz_switch_graph(candidate)
        if not _has_target_hetero_environment(target_graph, candidate_graph):
            continue
        # A supplementary donor must be a local missing-part block, not a
        # large unrelated molecule that happens to contain a three-atom MCS.
        if len(candidate_graph.atoms) > target_heavy_count + 1:
            continue
        try:
            assembly = assemble_overlapping_fragments(
                canonical_target,
                [seed, candidate],
                max_fragment_atoms=100,
                min_overlap_atoms=3,
                beam_width=128,
                extract_common_subgraphs=True,
                strict_quality=True,
                relax=False,
                strict_hydrogen_interfaces=True,
                preferred_seed_paths=(seed, candidate),
                weighted_internal_closure=False,
            )
        except Exception:
            continue
        if len(assembly.steps) != 2:
            continue
        # Reject candidates whose assembled XYZ cannot be perceived as a
        # complete L1 valence graph.  This is an L1/SWITCH gate, not an L2
        # comparison and not a molecule-specific exclusion.
        with TemporaryDirectory(prefix="l1-secondary-check-") as check_dir:
            check_path = Path(check_dir) / "assembly.xyz"
            write_xyz(check_path, assembly.atoms, assembly.coordinates_angstrom)
            try:
                read_xyz_switch_graph(check_path)
            except Exception:
                continue
        overlap = float(assembly.steps[-1].overlap_rmsd_angstrom)
        choices.append((
            float(row["similarity_combined"]) - 0.5 * overlap,
            float(row["similarity_combined"]),
            -overlap,
            candidate,
        ))
    if not choices:
        return None
    return max(choices, key=lambda item: item[:3])[-1]


def _seed_is_chemically_complete(target_graph, donor_graph) -> bool:
    """Require the seed to contain the target's non-carbon core.

    A donor may be smaller at a carbon attachment site, but it may not omit a
    target heteroatom or replace its functional core with an unrelated carbon
    fragment.  This is an element-level SWITCH gate; the bond, hydrogen and
    connectedness checks remain in ``find_substructure_matches``.
    """
    target_core = Counter(atom.symbol for atom in target_graph.atoms if atom.symbol != "C")
    donor_core = Counter(atom.symbol for atom in donor_graph.atoms if atom.symbol != "C")
    return all(donor_core[element] >= count for element, count in target_core.items())


def _has_target_hetero_environment(target_graph, donor_graph) -> bool:
    """Require a supplementary donor to contain a target-like hetero site."""
    def signatures(graph):
        adjacency = {index: [] for index in range(len(graph.atoms))}
        for bond in graph.bonds:
            adjacency[bond.left].append((graph.atoms[bond.right].symbol, round(bond.order, 1)))
            adjacency[bond.right].append((graph.atoms[bond.left].symbol, round(bond.order, 1)))
        return {
            (atom.symbol, tuple(sorted(adjacency[atom.index])))
            for atom in graph.atoms
            if atom.symbol != "C"
        }
    return bool(signatures(target_graph) & signatures(donor_graph))


def _l1_compare(assembly_path: Path, reference_path: Path, canonical_target: str) -> dict:
    """Compare two L1 geometries in internal bond/valence-angle coordinates."""
    assembly = read_xyz(assembly_path)
    reference = read_xyz(reference_path)
    reference_graph = _heavy_switch_graph(read_xyz_switch_graph(reference_path))
    target_graph = _heavy_switch_graph(parse_smiles(canonical_target))
    assembly_symbols = tuple(symbol for symbol in assembly.atoms if symbol != "H")
    if assembly_symbols != tuple(atom.symbol for atom in target_graph.atoms):
        raise ValueError("strict L1↔L1 comparison rejected: heavy-atom elements differ")
    # Assembly connectivity is the immutable SWITCH target constitution.  Do
    # not re-perceive bonds from assembled distances: close contacts must not
    # change the L1 graph being validated.
    assembly_graph = graph_from_topology(
        assembly_symbols,
        tuple(bond.key for bond in target_graph.bonds),
        bond_orders={bond.key: bond.order for bond in target_graph.bonds},
    )
    matches = find_substructure_matches(
        reference_graph,
        assembly_graph,
        use_chirality=False,
        uniquify=True,
        max_matches=256,
    )
    if not matches:
        raise ValueError("strict L1↔L1 SWITCH mapping rejected: graphs are not isomorphic")
    query_to_reference = matches[0]
    heavy_count = len(reference_graph.atoms)
    if len(assembly_graph.atoms) != heavy_count:
        raise ValueError("strict L1↔L1 comparison rejected: heavy-atom counts differ")
    assembly_indices = [index for index, symbol in enumerate(assembly.atoms) if symbol != "H"]
    reference_indices = [index for index, symbol in enumerate(reference.atoms) if symbol != "H"]
    assembly_heavy = np.asarray(assembly.coordinates_angstrom[assembly_indices], dtype=float)
    reference_heavy = np.asarray(reference.coordinates_angstrom[reference_indices], dtype=float)
    mapped_reference = reference_heavy[list(query_to_reference)]
    def distance(coords, pair):
        return float(np.linalg.norm(coords[pair[0]] - coords[pair[1]]))

    def angle(coords, triple):
        left, center, right = triple
        u, v = coords[left] - coords[center], coords[right] - coords[center]
        cosine = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1.0e-15)
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    target_bonds = [bond.key for bond in target_graph.bonds]
    bond_rows = []
    for left, right in target_bonds:
        estimated = distance(assembly_heavy, (left, right))
        reference_value = distance(reference_heavy, (query_to_reference[left], query_to_reference[right]))
        bond_rows.append({
            "type": "bond",
            "atoms": [left + 1, right + 1],
            "estimated_angstrom": estimated,
            "reference_angstrom": reference_value,
            "error_angstrom": estimated - reference_value,
        })
    bond_errors = np.asarray([row["error_angstrom"] for row in bond_rows], dtype=float)
    adjacency = [set() for _ in target_graph.atoms]
    for left, right in target_bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    target_angles = [
        (left, center, right)
        for center, neighbors in enumerate(adjacency)
        for left in neighbors
        for right in neighbors
        if left < right
    ]
    angle_rows = []
    for left, center, right in target_angles:
        estimated = angle(
            assembly_heavy,
            (left, center, right),
        )
        reference_value = angle(
            reference_heavy,
            (query_to_reference[left], query_to_reference[center], query_to_reference[right]),
        )
        angle_rows.append({
            "type": "valence_angle",
            "atoms": [left + 1, center + 1, right + 1],
            "estimated_degrees": estimated,
            "reference_degrees": reference_value,
            "error_degrees": estimated - reference_value,
        })
    angle_errors = np.asarray([row["error_degrees"] for row in angle_rows], dtype=float)
    rotation, translation = _kabsch_l1(assembly_heavy, mapped_reference)
    aligned_heavy = assembly_heavy @ rotation + translation
    heavy_rmsd = float(np.sqrt(np.mean(np.sum((aligned_heavy - mapped_reference) ** 2, axis=1))))
    cartesian_rmsd = None
    if tuple(assembly.atoms) == tuple(reference.atoms):
        aligned_all = np.asarray(assembly.coordinates_angstrom, dtype=float) @ rotation + translation
        cartesian_rmsd = float(
            np.sqrt(np.mean(np.sum((aligned_all - np.asarray(reference.coordinates_angstrom, dtype=float)) ** 2, axis=1)))
        )
    return {
        "mapping_complete": True,
        "mapping_is_one_to_one": len(set(query_to_reference)) == heavy_count,
        "topology_isomorphic": True,
        "bond_rmse_angstrom": float(np.sqrt(np.mean(bond_errors ** 2))) if bond_errors.size else 0.0,
        "bond_mae_angstrom": float(np.mean(np.abs(bond_errors))) if bond_errors.size else 0.0,
        "bond_max_abs_angstrom": float(np.max(np.abs(bond_errors))) if bond_errors.size else 0.0,
        "angle_rmse_degrees": float(np.sqrt(np.mean(angle_errors ** 2))) if angle_errors.size else 0.0,
        "angle_mae_degrees": float(np.mean(np.abs(angle_errors))) if angle_errors.size else 0.0,
        "angle_max_abs_degrees": float(np.max(np.abs(angle_errors))) if angle_errors.size else 0.0,
        "best_fit_heavy_atom_rmsd_angstrom": heavy_rmsd,
        "best_fit_cartesian_rmsd_angstrom": cartesian_rmsd,
        "cartesian_rmsd_atom_scope": "all_atoms_if_xyz_order_matches_else_heavy_atoms",
        "internal_coordinate_table": bond_rows + angle_rows,
        "mapping_assembly_heavy_to_l1": [[index, query_to_reference[index]] for index in range(heavy_count)],
        "cartesian_coordinates_used_only_for_realization": True,
        "exocyclic_dihedrals_compared": False,
    }


def _heavy_switch_graph(graph):
    """Drop inferred H counts for the heavy-atom L1 constitution mapping."""
    return graph_from_topology(
        tuple(atom.symbol for atom in graph.atoms),
        tuple(bond.key for bond in graph.bonds),
        bond_orders={bond.key: bond.order for bond in graph.bonds},
    )


def _kabsch_l1(moving: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moving_center = moving.mean(axis=0)
    fixed_center = fixed.mean(axis=0)
    left, _, right_t = np.linalg.svd((moving - moving_center).T @ (fixed - fixed_center))
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_t
    return rotation, fixed_center - moving_center @ rotation


def _target_entry(manifest_path: Path, target_id: str) -> tuple[dict, list[dict]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((item for item in manifest["entries"] if item.get("id") == target_id), None)
    if entry is not None:
        index = json.loads((manifest_path.parent / "enriched/index.json").read_text(encoding="utf-8"))
        enriched = next(
            (
                item for item in index["records"]
                if (
                    str(item.get("identifier", "")).rsplit(":", 1)[-1] == target_id
                    or target_id in item.get("aliases", [])
                )
            ),
            None,
        )
        if enriched is not None:
            merged = dict(entry)
            merged.update({key: value for key, value in enriched.items() if key in {"record_path", "ring_count"}})
            return merged, [item for item in index["records"] if item.get("geometry_path")]
        return entry, list(manifest["entries"])
    index = json.loads((manifest_path.parent / "enriched/index.json").read_text(encoding="utf-8"))
    entry = next(
        item for item in index["records"]
        if (
            str(item.get("identifier", "")).rsplit(":", 1)[-1] == target_id
            or target_id in item.get("aliases", [])
        )
    )
    return entry, [item for item in index["records"] if item.get("geometry_path")]


def validate(
    output_dir: Path,
    *,
    target_id: str = TARGET_ID,
    target_smiles: str = TARGET_SMILES,
    conformer_label: str = CONFORMER_LABEL,
    excluded_ids: tuple[str, ...] = (),
    fragment_library: str = "lcb26",
    excluded_l1_ids: tuple[str, ...] = (),
    l1_reference_id: str | None = None,
    l1_reference_geometry: Path | None = None,
) -> dict:
    manifest_path = ROOT / "data/lcb26/manifest.json"
    lcb26_root = manifest_path.parent
    if fragment_library == "l1":
        target_entry = None
        source_entries: list[dict] = []
        excluded: set[str] = set(excluded_ids or (target_id,))
        target_ring_count = 0
    else:
        target_entry, source_entries = _target_entry(manifest_path, target_id)
        excluded = set(excluded_ids or (target_id,))
        target_ring_count = int(target_entry.get("ring_count", 0))
    graph = parse_smiles(target_smiles)
    canonical_target = canonical_smiles(graph)
    if fragment_library not in {"lcb26", "l1", "l2"}:
        raise ValueError("fragment_library must be lcb26, l1, or l2")
    output_dir.mkdir(parents=True, exist_ok=True)
    if fragment_library == "l1":
        l1_rows = query_lcb26_l1_geometry(lcb26_root)
        excluded_l1 = set(excluded_l1_ids)
        excluded_l1.add(str(l1_reference_id))
        if l1_reference_geometry is not None:
            reference_path = Path(l1_reference_geometry).expanduser().resolve()
            if not reference_path.is_file():
                raise ValueError(f"missing L1 reference geometry: {reference_path}")
        else:
            if not l1_reference_id:
                raise ValueError("L1 validation requires --l1-reference-id or --l1-reference-geometry")
            reference_rows = query_lcb26_l1_geometry(lcb26_root, identifier=l1_reference_id)
            exact_reference_rows = [
                row for row in reference_rows if str(row["identifier"]) == str(l1_reference_id)
            ]
            if len(exact_reference_rows) == 1:
                reference_row = exact_reference_rows[0]
            elif len(reference_rows) == 1:
                reference_row = reference_rows[0]
            else:
                raise ValueError(f"L1 reference identifier is not unique: {l1_reference_id}")
        reference_path = lcb26_root / "l1_geometries" / str(reference_row["geometry_path"])
        reference_identity = canonical_smiles(
            _heavy_switch_graph(read_xyz_switch_graph(reference_path))
        )
        # Molecular leave-one-out excludes every conformer with the same
        # constitutional identity as the withheld reference.
        for row in l1_rows:
            candidate_path = lcb26_root / "l1_geometries" / str(row["geometry_path"])
            try:
                candidate_identity = canonical_smiles(
                    _heavy_switch_graph(read_xyz_switch_graph(candidate_path))
                )
            except Exception:
                continue
            if candidate_identity == reference_identity:
                excluded_l1.add(str(row["identifier"]))
        l1_donors = [
            (row, lcb26_root / "l1_geometries" / str(row["geometry_path"]))
            for row in l1_rows
            if str(row["identifier"]) not in excluded_l1
        ]
        with TemporaryDirectory(prefix="lcb26-l1-similarity-") as scratch:
            global_ranking = _global_l1_donor_ranking(
                target_smiles,
                l1_donors,
                Path(scratch),
            )
        # MCS/valence admissibility is applied when each donor contributes
        # primitives.  Keep every globally ranked donor available because a
        # lower-ranked local fragment can be the only source for one target
        # bond or angle; incompatible donors contribute no observations.
        ranking = global_ranking
        donor_paths = [Path(row["geometry_path"]) for row in ranking]
        donor_paths = donor_paths[: max(32, min(len(donor_paths), 128))]
    elif fragment_library == "l2":
        # L2 and PL2 are one geometry-reference family for this workflow;
        # PCS2 geometries are the paired L2 amino-acid references in LCB26.
        allowed_levels = {"L2", "PL2", "PCS2"}
        reference_path = _entry_geometry(lcb26_root, target_entry)
        reference_identity = canonical_smiles(
            _heavy_switch_graph(read_xyz_switch_graph(reference_path))
        )
        donors: list[tuple[dict, Path, Path]] = []
        for entry in source_entries:
            if str(entry.get("level", entry.get("dataset", ""))) not in allowed_levels:
                continue
            record_path = entry.get("record_path")
            if not record_path:
                continue
            geometry_path = _entry_geometry(lcb26_root, entry)
            try:
                identity = canonical_smiles(
                    _heavy_switch_graph(read_xyz_switch_graph(geometry_path))
                )
            except Exception:
                continue
            if identity == reference_identity:
                continue
            donors.append((entry, geometry_path, lcb26_root / str(record_path)))
        ranking = _global_donor_ranking(
            lcb26_root / str(target_entry["record_path"]),
            target_ring_count,
            donors,
        )
        donor_paths = [Path(row["geometry_path"]) for row in ranking]
    else:
        donors: list[tuple[dict, Path, Path]] = []
        for entry in source_entries:
            identifier = str(entry.get("id", entry.get("identifier", "")))
            record_path = entry.get("record_path")
            aliases = {str(alias) for alias in entry.get("aliases", ())}
            same_identity = identifier.rsplit(":", 1)[-1] in excluded or bool(aliases & excluded)
            if same_identity or not record_path or (target_ring_count == 0 and int(entry.get("ring_count", 0)) > 0):
                continue
            try:
                donors.append((entry, _entry_geometry(lcb26_root, entry), lcb26_root / str(record_path)))
            except ValueError:
                continue
        ranking = _global_donor_ranking(lcb26_root / str(target_entry["record_path"]), target_ring_count, donors)
        donor_paths = [Path(row["geometry_path"]) for row in ranking]
    target_record_path = (
        lcb26_root / str(target_entry["record_path"])
        if target_entry is not None
        else None
    )
    if fragment_library != "l1":
        reference_path = _entry_geometry(lcb26_root, target_entry)
    if fragment_library in {"l1", "l2"}:
        # Keep the complete admissible ranking available: a lower-ranked
        # local donor may be the only source for one target bond/angle.  Its
        # observation is still down-weighted by the global similarity.
        # Keep the chemically nearest L2/PL2 family as the admissible pool.
        # The synthon filter then chooses independently for each primitive;
        # distant catalog records must not enter merely because they contain
        # an accidental three-atom MCS.
        ranked_donors = ranking[:128] if fragment_library == "l2" else ranking
        best_similarity = max(float(row["similarity_combined"]) for row in ranked_donors)
        donor_weights = {
            Path(row["geometry_path"]).resolve(): float(
                np.exp(float(row["similarity_combined"]) - best_similarity)
            )
            for row in ranked_donors
        }
        donor_labels = {
            Path(row["geometry_path"]).resolve(): (
                _l1_human_label(row, lcb26_root / "l1_geometries" / str(row["geometry_path"]))
                if fragment_library == "l1"
                else f"{row.get('name', row['identifier'])} ({row['identifier']})"
            )
            for row in ranked_donors
        }
        electronic_records = None
        if fragment_library == "l2":
            enriched_by_geometry = {
                str((lcb26_root / str(entry["geometry_path"])).resolve()): entry
                for entry in source_entries
                if entry.get("geometry_path") and entry.get("record_path")
            }
            electronic_records = {
                Path(row["geometry_path"]).resolve(): json.loads(
                    (lcb26_root / str(enriched_by_geometry[str(Path(row["geometry_path"]).resolve())]["record_path"])).read_text(encoding="utf-8")
                )
                for row in ranked_donors
            }
        heavy_coordinates, parameter_audit = assemble_l1_parameter_geometry(
            canonical_target,
            tuple(donor_weights),
            donor_weights=donor_weights,
            donor_labels=donor_labels,
            electronic_records=electronic_records,
            parameter_source="L2_PL2_geometry_only" if fragment_library == "l2" else "L1_geometry_only",
            selection_priority="similarity" if fragment_library == "l2" else "composition",
            max_fragment_atoms=10000,
            min_overlap_atoms=3,
            strict_parameters=True,
            strict_hydrogen_interfaces=fragment_library == "l1",
            allow_relaxed_hydrogen_fallback=fragment_library == "l2",
        )
        target_proxy = smiles_to_cartesian(canonical_target, title="MATRIX L1 parameter seed")
        reconstructed_path = output_dir / "reconstructed.xyz"
        write_xyz(
            reconstructed_path,
            target_proxy.atoms,
            np.vstack((heavy_coordinates, target_proxy.coordinates_angstrom[len(heavy_coordinates):])),
            comment="MATRIX L1 bond/valence-angle parameter reconstruction",
        )
        assembly_path = output_dir / "assembly.json"
        assembly_path.write_text(json.dumps(parameter_audit, indent=2) + "\n", encoding="utf-8")
        result = None
    else:
        secondary = _best_complete_secondary_fragment(canonical_target, ranking)
        if secondary is not None:
            donor_paths = [donor_paths[0], secondary]
        result = assemble_overlapping_fragments(
            canonical_target,
            donor_paths,
            max_fragment_atoms=100,
            min_overlap_atoms=3,
            beam_width=1024,
            extract_common_subgraphs=True,
            strict_quality=True,
            relax=False,
            strict_hydrogen_interfaces=True,
            weighted_internal_closure=True,
            preferred_seed_paths=tuple(donor_paths),
        )
        reconstructed_path, assembly_path = write_overlap_assembly(
            result,
            output_dir / "reconstructed.xyz",
            manifest_path=output_dir / "assembly.json",
        )
    reconstructed = read_xyz(reconstructed_path)
    if fragment_library in {"l1", "l2"}:
        comparison = _l1_compare(reconstructed_path, reference_path, canonical_target)
    else:
        assert target_record_path is not None
        l2_record = json.loads(target_record_path.read_text(encoding="utf-8"))
        try:
            comparison = compare_assembly_to_l2(
                canonical_target,
                reconstructed.atoms,
                reconstructed.coordinates_angstrom,
                tuple(str(atom) for atom in l2_record["atoms"]),
                l2_record["coordinates_angstrom"],
                l2_record["mayer_bond_components"],
            )
        except L2MappingError as exc:
            raise ValueError(f"strict assembly↔L2 comparison rejected: {exc}") from exc
        mapping = comparison.pop("mapping")
        comparison["mapping"] = {
            "assembly_to_l2": list(mapping.assembly_to_l2),
            "heavy_assembly_to_l2": [list(pair) for pair in mapping.heavy_assembly_to_l2],
            "hydrogen_assembly_to_l2": [list(pair) for pair in mapping.hydrogen_assembly_to_l2],
        }
    try:
        reference_display = str(reference_path.relative_to(ROOT))
    except ValueError:
        reference_display = str(reference_path)
    report = {
        "schema": "matrix.lcb26.leave_one_out.v2",
        "protocol": "leave-one-chemical-identity-out",
        "engine": {"constitution": "SWITCH", "mcs": "SWITCH", "mapping": "SWITCH/MATRIX"},
        "fragment_library": fragment_library,
        "target": {
            "id": l1_reference_id or target_id,
            "canonical_smiles": canonical_target,
            "conformer_label": conformer_label,
            "reference_geometry": reference_display,
            "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "reference_used_only_for_post_reconstruction_scoring": True,
            "reference_level": "L1" if fragment_library == "l1" else "L2/PL2",
            "excluded_same_identity_records": sorted(
                excluded_l1 if fragment_library == "l1" else excluded
            ),
        },
        "global_donor_selection": {
            "metric": "existing MATRIX synthon Gaussian overlap",
            "target_geometry_used": False,
            "best_donor": ranking[0],
            "ranking": ranking[:32],
        },
        "reconstruction": {
            "selected_sources": [
                str(row["identifier"])
                for row in parameter_audit["donors_used"]
            ] if fragment_library in {"l1", "l2"} else [str(step.source_path.relative_to(ROOT)) for step in result.steps],
            "steps": len(parameter_audit["donors_used"]) if fragment_library in {"l1", "l2"} else len(result.steps),
            "quality_warnings": [] if fragment_library in {"l1", "l2"} else list(result.quality_warnings),
            "relaxation_method": "NONE" if fragment_library in {"l1", "l2"} else result.relaxation_method,
            **({"parameter_audit": parameter_audit} if fragment_library in {"l1", "l2"} else {}),
            **comparison,
        },
        "artifacts": {
            "reconstructed_xyz": reconstructed_path.name,
            "assembly_manifest": assembly_path.name,
        },
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-id", default=TARGET_ID)
    parser.add_argument("--target-smiles", default=TARGET_SMILES)
    parser.add_argument("--conformer-label", default=CONFORMER_LABEL)
    parser.add_argument("--exclude-id", action="append", dest="excluded_ids")
    parser.add_argument("--fragment-library", choices=("lcb26", "l1", "l2"), default="lcb26")
    parser.add_argument("--exclude-l1-id", action="append", dest="excluded_l1_ids")
    parser.add_argument("--l1-reference-id")
    parser.add_argument("--l1-reference-geometry", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(
        args.output_dir,
        target_id=args.target_id,
        target_smiles=args.target_smiles,
        conformer_label=args.conformer_label,
        excluded_ids=tuple(args.excluded_ids or (args.target_id,)),
        fragment_library=args.fragment_library,
        excluded_l1_ids=tuple(args.excluded_l1_ids or ()),
        l1_reference_id=args.l1_reference_id,
        l1_reference_geometry=args.l1_reference_geometry,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
