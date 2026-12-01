"""Paired LCB26 geometry preparation, using only source-side descriptors."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from matrix_chem.topology.elements import atomic_number
from matrix_chem.topology.pipeline import build_topology_objects

ELEMENTS = (1, 5, 6, 7, 8, 9, 15, 16, 17)
NODE_FIELDS = tuple(f"Z_{z}" for z in ELEMENTS) + (
    "ORACLE_charge", "coordination", "electron_domains", "covalency",
    "delocalization", "strain", "sigma_index", "pi_index", "pi_pi_index",
    "polarizability", "atomic_number_scaled",
)
EDGE_FIELDS = ("distance_A", "bond_order", "covalent", "spatial", "hydrogen_bond", "hbond_strength")


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    count = int(lines[0].strip())
    rows = [line.split() for line in lines[2:2 + count]]
    if len(rows) != count or any(len(row) < 4 for row in rows):
        raise ValueError(f"invalid XYZ: {path}")
    elements = [row[0] for row in rows]
    coords = np.array([[float(x) for x in row[1:4]] for row in rows], dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError(f"nonfinite coordinates: {path}")
    return elements, coords


def angle_degrees(coords: np.ndarray, i: int, j: int, k: int) -> float:
    a, b = coords[i] - coords[j], coords[k] - coords[j]
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def _graph_distance_within_two(neighbors: list[list[int]], i: int, j: int) -> bool:
    return j in neighbors[i] or any(j in neighbors[k] for k in neighbors[i])


def hydrogen_bonds(
    elements: list[str], coords: np.ndarray, neighbors: list[list[int]]
) -> dict[tuple[int, int], float]:
    """Geometric intramolecular D-H...A candidates, not a chemical H-bond assignment."""
    accepted: dict[tuple[int, int], float] = {}
    donor_types = {"N", "O", "S"}
    acceptor_types = {"N", "O", "S", "F", "Cl"}
    for h, symbol in enumerate(elements):
        if symbol != "H":
            continue
        for donor in neighbors[h]:
            if elements[donor] not in donor_types:
                continue
            for acceptor, acceptor_symbol in enumerate(elements):
                if acceptor_symbol not in acceptor_types or acceptor == donor:
                    continue
                if _graph_distance_within_two(neighbors, h, acceptor):
                    continue
                ha = float(np.linalg.norm(coords[h] - coords[acceptor]))
                da = float(np.linalg.norm(coords[donor] - coords[acceptor]))
                if ha > 3.2 or da > 3.8:
                    continue
                dha = angle_degrees(coords, donor, h, acceptor)
                if dha < 90.0:
                    continue
                strength = max(0.0, (3.2 - ha) / 3.2) * max(0.0, (3.8 - da) / 3.8)
                strength *= ((1.0 - math.cos(math.radians(dha))) / 2.0) ** 2
                key = tuple(sorted((h, acceptor)))
                accepted[key] = max(accepted.get(key, 0.0), strength)
    return accepted


def _scaffold_key(z: np.ndarray, bonds: list[tuple[int, int]]) -> str:
    """Three-round heavy-atom WL hash; identical scaffolds cannot cross splits."""
    heavy = {i for i, value in enumerate(z) if value > 1}
    if not heavy:
        return hashlib.sha256(repr(sorted(z.tolist())).encode()).hexdigest()
    adjacent = {i: [] for i in heavy}
    for i, j in bonds:
        if i in heavy and j in heavy:
            adjacent[i].append(j)
            adjacent[j].append(i)
    labels = {i: str(z[i]) for i in heavy}
    for _ in range(3):
        labels = {
            i: hashlib.sha256((labels[i] + ":" + ",".join(sorted(labels[j] for j in adjacent[i]))).encode()).hexdigest()[:16]
            for i in heavy
        }
    return hashlib.sha256("|".join(sorted(labels.values())).encode()).hexdigest()


def geometry_fingerprint(elements: list[str], coords: np.ndarray) -> tuple:
    """Permutation- and rigid-motion-invariant, element-resolved pair distances."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            pair = tuple(sorted((elements[i], elements[j])))
            groups[pair].append(int(round(float(np.linalg.norm(coords[i] - coords[j])) * 100.0)))
    return tuple((pair, tuple(sorted(values))) for pair, values in sorted(groups.items()))


def prepare_pair(name: str, source: Path, target: Path, *, charge: int, multiplicity: int) -> dict:
    symbols, x = read_xyz(source)
    target_symbols, y = read_xyz(target)
    if symbols != target_symbols:
        raise ValueError(f"atom identity/order differs for {name}")
    z = np.asarray([atomic_number(symbol) for symbol in symbols], dtype=int)
    _, graph, _, synthons, _ = build_topology_objects(x, z)
    charges = np.asarray([synthons.charge(i) for i in range(len(z))])
    bond_orders = np.zeros((len(z), len(z)), dtype=float)
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            bond_orders[i, j] = bond_orders[j, i] = synthons.bond_order(i, j)
    descriptor_source = "ORACLE geometric atomic synthons from source XYZ"
    bonds = sorted(tuple(sorted(pair)) for pair in graph.bonds)
    neighbors = [sorted(graph.adjacency[i]) for i in range(len(z))]
    node = []
    for i in range(len(z)):
        node.append(
            [float(z[i] == element) for element in ELEMENTS] + [
                float(charges[i]), float(synthons.cna(i)),
                float(synthons.electron_domains(i)), float(synthons.covalency(i)),
                float(synthons.delocalization(i)), float(synthons.strain(i)),
                float(synthons.sigma_index(i)), float(synthons.pi_index(i)),
                float(synthons.pi_pi_index(i)), float(synthons.polarizability(i)),
                float(z[i] / 20.0),
            ]
        )
    hbond = hydrogen_bonds(symbols, x, neighbors)
    bond_set = set(bonds)
    edges, edge_features = [], []
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            distance = float(np.linalg.norm(x[i] - x[j]))
            if distance > 6.0 and (i, j) not in bond_set:
                continue
            is_bond = (i, j) in bond_set
            hb = hbond.get((i, j), 0.0)
            feat = [distance, float(bond_orders[i, j]), float(is_bond),
                    float(not is_bond and hb == 0.0), float(hb > 0.0), hb]
            edges.extend(((i, j), (j, i)))
            edge_features.extend((feat, feat))
    bond_source = np.asarray([np.linalg.norm(x[i] - x[j]) for i, j in bonds], dtype=np.float32)
    bond_target = np.asarray([np.linalg.norm(y[i] - y[j]) for i, j in bonds], dtype=np.float32)
    bond_order = np.asarray([bond_orders[i, j] for i, j in bonds], dtype=np.float32)
    angles = []
    for center, around in enumerate(neighbors):
        for at, i in enumerate(around):
            for k in around[at + 1:]:
                angles.append((i, center, k))
    angle_source = np.asarray([angle_degrees(x, *ijk) for ijk in angles], dtype=np.float32)
    angle_target = np.asarray([angle_degrees(y, *ijk) for ijk in angles], dtype=np.float32)
    angle_adjacent = np.asarray(
        [[np.linalg.norm(x[i] - x[j]), np.linalg.norm(x[k] - x[j]),
          bond_orders[i, j], bond_orders[k, j]] for i, j, k in angles],
        dtype=np.float32,
    ).reshape(-1, 4)
    return {
        "name": name, "symbols": symbols, "scaffold": _scaffold_key(z, bonds),
        "descriptor_source": descriptor_source,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "target_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "coordinates": x.astype(np.float32),
        "node": np.asarray(node, dtype=np.float32),
        "edge_index": np.asarray(edges, dtype=np.int64).reshape(-1, 2),
        "edge_features": np.asarray(edge_features, dtype=np.float32).reshape(-1, len(EDGE_FIELDS)),
        "bonds": np.asarray(bonds, dtype=np.int64).reshape(-1, 2),
        "bond_source": bond_source, "bond_target": bond_target, "bond_order": bond_order,
        "angles": np.asarray(angles, dtype=np.int64).reshape(-1, 3),
        "angle_source": angle_source, "angle_target": angle_target,
        "angle_adjacent": angle_adjacent, "hbond_count": len(hbond),
    }


def prepare_dataset(root: Path, *, include_bdpcs3: bool = False) -> list[dict]:
    source_dir = root / "data/lcb26/geometries/XTB"
    target_dir = root / "data/lcb26/geometries/PCS2"
    manifest = json.loads((source_dir / "keymaker_matrix_gfn2_manifest.json").read_text())
    names = sorted(manifest["records"])
    records = []
    source_signatures: dict[tuple, dict] = {}
    for index, name in enumerate(names, 1):
        source, target = source_dir / f"{name}.xyz", target_dir / f"{name}.xyz"
        record = manifest["records"][name]
        if not source.is_file() or not target.is_file() or record["status"] != "completed":
            raise ValueError(f"missing or incomplete source/target pair: {name}")
        source_elements, source_coords = read_xyz(source)
        target_elements, target_coords = read_xyz(target)
        if source_elements != target_elements:
            raise ValueError(f"atom identity/order differs for {name}")
        signature = geometry_fingerprint(source_elements, source_coords)
        target_signature = geometry_fingerprint(target_elements, target_coords)
        duplicate = source_signatures.get(signature)
        if duplicate is not None:
            if duplicate["target_signature"] != target_signature:
                raise ValueError(
                    f"identical source geometry has conflicting PCS2 labels: {duplicate['name']} and {name}"
                )
            duplicate["record"]["duplicate_aliases"].append(name)
            continue
        prepared = prepare_pair(
            name, source, target, charge=record["charge"], multiplicity=record["multiplicity"]
        )
        prepared["reference_level"] = "PCS2"
        prepared["duplicate_aliases"] = []
        records.append(prepared)
        source_signatures[signature] = {
            "name": name, "target_signature": target_signature, "record": prepared,
        }
        if index % 40 == 0 or index == len(names):
            print(f"Prepared {index}/{len(names)} pairs", flush=True)
    if include_bdpcs3:
        reference_dir = root / "data/lcb26/geometries/BDPCS3"
        optimized_dir = root / "data/lcb26/geometries/XTB_BDPCS3"
        reference_manifest = json.loads((reference_dir / "manifest.json").read_text())
        optimized_manifest = json.loads(
            (optimized_dir / "keymaker_matrix_gfn2_manifest.json").read_text()
        )
        for index, item in enumerate(reference_manifest["records"], 1):
            target = root / item["target_xyz"]
            source = optimized_dir / target.name
            name = f"BDPCS3:{target.stem}"
            optimized = optimized_manifest["records"].get(target.stem)
            if optimized is None or optimized.get("status") != "completed" or not source.is_file():
                raise ValueError(f"missing or incomplete MATRIX-GFN2/BDPCS3 pair: {name}")
            if hashlib.sha256(source.read_bytes()).hexdigest() != optimized["output_sha256"]:
                raise ValueError(f"MATRIX-GFN2 geometry hash changed: {name}")
            if hashlib.sha256(target.read_bytes()).hexdigest() != item["target_sha256"]:
                raise ValueError(f"BDPCS3 reference hash changed: {name}")
            source_elements, source_coords = read_xyz(source)
            target_elements, target_coords = read_xyz(target)
            if source_elements != target_elements:
                raise ValueError(f"atom identity/order differs for {name}")
            signature = geometry_fingerprint(source_elements, source_coords)
            target_signature = geometry_fingerprint(target_elements, target_coords)
            duplicate = source_signatures.get(signature)
            if duplicate is not None:
                if duplicate["target_signature"] != target_signature:
                    duplicate["record"].setdefault("conflicting_reference_aliases", []).append(name)
                    print(f"Excluded conflicting BDPCS3 label for near-identical XTB geometry: {name}",
                          flush=True)
                    continue
                duplicate["record"]["duplicate_aliases"].append(name)
                continue
            prepared = prepare_pair(
                name, source, target, charge=optimized["charge"],
                multiplicity=optimized["multiplicity"],
            )
            prepared["reference_level"] = "BDPCS3"
            prepared["duplicate_aliases"] = []
            records.append(prepared)
            source_signatures[signature] = {
                "name": name, "target_signature": target_signature, "record": prepared,
            }
            if index % 40 == 0 or index == len(reference_manifest["records"]):
                print(f"Prepared {index}/{len(reference_manifest['records'])} BDPCS3 pairs", flush=True)
    return records


def split_scaffolds(records: list[dict], seed: int = 20261011) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, record in enumerate(records):
        groups.setdefault(record["scaffold"], []).append(i)
    keys = list(groups)
    np.random.default_rng(seed).shuffle(keys)
    partitions = {"train": [], "validation": [], "test": []}
    targets = (0.78 * len(records), 0.11 * len(records))
    for key in keys:
        subset = "train" if len(partitions["train"]) < targets[0] else (
            "validation" if len(partitions["validation"]) < targets[1] else "test")
        partitions[subset].extend(groups[key])
    if any(not value for value in partitions.values()):
        raise ValueError("scaffold split produced an empty subset")
    return partitions
