"""Import certified DPCS3 geometries and call SMITH's existing BDPCS3 tool.

This script only orchestrates the established ``modify_geom`` implementation;
it intentionally contains no bond-correction equations or back-transform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np

from matrix_chem import Structure, kabsch_align, rotational_constants_MHz
from matrix_chem.topology.elements import atomic_number
from matrix_chem.topology.pipeline import build_topology_objects
from matrix_geomlearn.data import geometry_fingerprint, read_xyz


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _molecular_graph(symbols: list[str], coords: np.ndarray) -> nx.Graph:
    numbers = np.asarray([atomic_number(symbol) for symbol in symbols], dtype=int)
    _, topology, _, _, _ = build_topology_objects(coords, numbers)
    graph = nx.Graph()
    graph.add_nodes_from((i, {"element": symbol}) for i, symbol in enumerate(symbols))
    graph.add_edges_from(topology.bonds)
    return graph


def _pcs2_index(directory: Path) -> dict[str, list[tuple[str, nx.Graph]]]:
    index: dict[str, list[tuple[str, nx.Graph]]] = {}
    for path in sorted(directory.glob("*.xyz")):
        symbols, coords = read_xyz(path)
        graph = _molecular_graph(symbols, coords)
        key = nx.weisfeiler_lehman_graph_hash(graph, node_attr="element")
        index.setdefault(key, []).append((path.stem, graph))
    return index


def build(repo: Path, *, limit: int | None = None) -> dict:
    archive = repo / "data/lcb26/l1_geometries"
    destination = repo / "data/lcb26/geometries/BDPCS3"
    rejected = destination / "rejected"
    destination.mkdir(parents=True, exist_ok=True)
    pcs2 = _pcs2_index(repo / "data/lcb26/geometries/PCS2")
    source_manifest = json.loads((archive / "manifest.json").read_text())
    candidates = []
    for entry in source_manifest["records"]:
        if (entry.get("method"), entry.get("dispersion"), entry.get("basis_family")) != (
            "rDSD-PBEP86", "D3BJ", "3F12"
        ) or not entry.get("optimization_completed") or not entry.get("normal_termination"):
            continue
        candidates.append((archive / entry["file"], entry))
    si_source = repo / "benchmarks/geomlearn_myrtenol/myrtenol_acplus_gminus_DPCS3.xyz"
    if si_source.is_file():
        candidates.append((si_source, {
            "identifier": "myrtenol_acplus_gminus_si",
            "source_path": "https://aip.figshare.com/articles/dataset/Supplement_Number_1/26047621 (p. S22)",
            "method": "rDSD-PBEP86", "dispersion": "D3BJ", "basis_family": "3F12",
            "optimization_completed": True, "normal_termination": True,
        }))
    seen: dict[tuple, str] = {}
    records: list[dict] = []
    aliases: list[dict] = []
    overlaps: list[dict] = []
    failures: list[dict] = []
    for source, entry in candidates:
        if limit is not None and len(records) >= limit:
            break
        symbols, coords = read_xyz(source)
        signature = geometry_fingerprint(symbols, coords)
        if signature in seen:
            aliases.append({"identifier": entry["identifier"], "canonical": seen[signature],
                            "source_xyz": str(source.relative_to(repo))})
            continue
        seen[signature] = entry["identifier"]
        graph = _molecular_graph(symbols, coords)
        key = nx.weisfeiler_lehman_graph_hash(graph, node_attr="element")
        matches = [name for name, pcs2_graph in pcs2.get(key, [])
                   if nx.is_isomorphic(graph, pcs2_graph,
                                      node_match=lambda a, b: a["element"] == b["element"])]
        if matches:
            previous_target = destination / f"{source.stem}.bdpcs3.xyz"
            if previous_target.exists():
                excluded = destination / "excluded_pcs2"
                excluded.mkdir(exist_ok=True)
                previous_target.replace(excluded / previous_target.name)
            overlaps.append({"identifier": entry["identifier"],
                             "source_xyz": str(source.relative_to(repo)),
                             "pcs2_names": matches})
            continue
        target = destination / f"{source.stem}.bdpcs3.xyz"
        command = [
            sys.executable, "-m", "matrix_smith.survibfit.modify_geom",
            "--xyz", str(source), "--out", str(target),
            "--xyz-units", "ang", "--out-units", "ang", "--rule", "bdpcs3",
            "--bdpcs3-version", "legacy", "--report", "--isotopes", "",
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            if target.exists():
                rejected.mkdir(exist_ok=True)
                target.replace(rejected / target.name)
            failures.append({"identifier": entry["identifier"], "error": completed.stderr[-2000:]})
            continue
        try:
            corrected_symbols, corrected = read_xyz(target)
            if corrected_symbols != symbols or corrected.shape != coords.shape:
                raise ValueError("atom identities or order changed")
            if not np.isfinite(corrected).all():
                raise ValueError("nonfinite corrected geometry")
            aligned = kabsch_align(corrected, coords)
            max_shift = float(np.max(np.linalg.norm(aligned - coords, axis=1)))
            if max_shift > 0.30:
                raise ValueError(f"unexpectedly large atomic shift: {max_shift:.4f} A")
            abc = rotational_constants_MHz(Structure(symbols, corrected.tolist()), isotopic=True)
        except Exception as exc:
            if target.exists():
                rejected.mkdir(exist_ok=True)
                target.replace(rejected / target.name)
            failures.append({"identifier": entry["identifier"], "error": str(exc)})
            continue
        records.append({
            "identifier": entry["identifier"], "source_level": "DPCS3",
            "reference_level": "BDPCS3-legacy", "source_xyz": str(source.relative_to(repo)),
            "target_xyz": str(target.relative_to(repo)), "source_sha256": _sha256(source),
            "target_sha256": _sha256(target), "source_provenance": entry.get("source_path"),
            "atom_count": len(symbols), "max_atomic_shift_A": max_shift,
            "rotational_constants_equilibrium_MHz": [float(x) for x in abc],
        })
        if len(records) % 25 == 0:
            print(f"BDPCS3 {len(records)} completed; {len(failures)} failures", flush=True)
    manifest = {
        "schema": "matrix.lcb26.bdpcs3_reference_archive.v1",
        "correction_tool": "matrix_smith.survibfit.modify_geom",
        "correction_version": "legacy", "correction_fit": False,
        "reference_level_policy": "Use PCS2 whenever its element-labelled molecular graph exists; BDPCS3 records contain only other molecules.",
        "source_archive": str((archive / "manifest.json").relative_to(repo)),
        "candidate_count": len(candidates), "record_count": len(records),
        "alias_count": len(aliases), "pcs2_overlap_count": len(overlaps),
        "failure_count": len(failures),
        "records": records, "aliases": aliases, "pcs2_overlaps": overlaps,
        "failures": failures,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = build(args.repo.resolve(), limit=args.limit)
    print({key: result[key] for key in ("candidate_count", "record_count", "alias_count", "pcs2_overlap_count", "failure_count")})


if __name__ == "__main__":
    main()
