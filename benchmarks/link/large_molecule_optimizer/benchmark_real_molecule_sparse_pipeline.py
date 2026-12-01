#!/usr/bin/env python3
"""Stage-resolved ORACLE--SMITH--LINK benchmark on stored molecular geometries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import tempfile
from time import perf_counter

import numpy as np

from matrix_chem import build_primitive_contract, build_topology_objects
from matrix_chem.primitive_coordinates import primitive_b_matrix_sparse
from matrix_chem.spatial_regions import PersistentNeighborList
from matrix_chem.topology.elements import atomic_number
from matrix_smith.bmatrix import SparseBMatrix
from matrix_smith.cache import load_sparse_b_matrix, store_sparse_b_matrix
from matrix_smith.minimum_sparse_certificate import certify_minimum_sparse_rows


SCHEMA = "matrix.link.real_molecule_sparse_pipeline.v1"


def _xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0].strip())
    records = [line.split() for line in lines[2 : 2 + count]]
    if len(records) != count or any(len(record) < 4 for record in records):
        raise ValueError(f"incomplete XYZ geometry: {path}")
    atoms = tuple(record[0] for record in records)
    numbers = np.asarray([atomic_number(atom) for atom in atoms], dtype=int)
    coordinates = np.asarray([[float(value) for value in row[1:4]] for row in records])
    return atoms, numbers, coordinates


def _timed(records: dict[str, float], name: str, function):
    started = perf_counter()
    result = function()
    records[name] = perf_counter() - started
    return result


def run_case(path: Path) -> dict[str, object]:
    _atoms, numbers, coordinates = _xyz(path)
    timing: dict[str, float] = {}
    topology = _timed(
        timing, "oracle_topology_cold_seconds",
        lambda: build_topology_objects(coordinates, numbers),
    )
    neighbor_list = PersistentNeighborList(topology[0].local_cutoff_angstrom)
    candidates = _timed(
        timing, "oracle_neighbor_list_build_seconds",
        lambda: neighbor_list.candidate_pairs(coordinates),
    )
    translated = coordinates + np.asarray((1.0e-3, -2.0e-3, 1.0e-3))
    warm_candidates = neighbor_list.candidate_pairs(translated)
    warm_topology = _timed(
        timing, "oracle_topology_warm_seconds",
        lambda: build_topology_objects(
            translated, numbers, candidate_pairs=warm_candidates
        ),
    )
    if tuple(topology[1].bonds) != tuple(warm_topology[1].bonds):
        raise RuntimeError("warm neighbor-list topology changed under rigid translation")
    contract = _timed(
        timing, "oracle_primitive_contract_seconds",
        lambda: build_primitive_contract(topology[1], coordinates),
    )
    primitive_csr = _timed(
        timing, "smith_primitive_csr_seconds",
        lambda: primitive_b_matrix_sparse(contract.primitives, coordinates),
    )
    matrix = SparseBMatrix.from_csr(
        primitive_csr.data,
        primitive_csr.indices,
        primitive_csr.indptr,
        column_count=primitive_csr.shape[1],
        row_labels=tuple(primitive.label for primitive in contract.primitives),
        backend="oracle-real-molecule-primitive-csr.v1",
    )
    certificate = _timed(
        timing, "smith_conditioning_certificate_seconds",
        lambda: certify_minimum_sparse_rows(matrix, expected_rank=contract.b_matrix_rank),
    )
    if certificate.status != "PASS":
        raise RuntimeError("real-molecule sparse certificate failed")
    cartesian = np.linspace(-1.0e-6, 1.0e-6, matrix.column_count)
    internal = _timed(timing, "link_b_matvec_seconds", lambda: matrix.matvec(cartesian))
    _timed(timing, "link_bt_matvec_seconds", lambda: matrix.transpose_matvec(internal))
    with tempfile.TemporaryDirectory(prefix="matrix-real-cache-") as directory:
        _timed(
            timing, "smith_cache_store_seconds",
            lambda: store_sparse_b_matrix(
                directory, "real", matrix, state_sha256="a" * 64
            ),
        )
        restored = _timed(
            timing, "smith_cache_warm_load_seconds",
            lambda: load_sparse_b_matrix(
                directory, "real", state_sha256="a" * 64
            ),
        )
        if restored is None or restored.nnz != matrix.nnz:
            raise RuntimeError("memory-mapped sparse cache failed")
    raw_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss = raw_rss if __import__("sys").platform == "darwin" else 1024 * raw_rss
    return {
        "path": str(path),
        "atoms": len(numbers),
        "bonds": len(topology[1].bonds),
        "candidate_pairs": len(candidates),
        "primitive_count": len(contract.primitives),
        "primitive_rank": contract.b_matrix_rank,
        "wilson_nnz": matrix.nnz,
        "structural_rank": certificate.structural_rank,
        "connected_components": certificate.connected_components,
        "neighbor_list_rebuilds": neighbor_list.rebuild_count,
        "neighbor_list_reuses": neighbor_list.reuse_count,
        "cache_hits": 1,
        "cache_misses": 0,
        "peak_rss_bytes": peak_rss,
        "timing": timing,
        "total_seconds": float(sum(timing.values())),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    defaults = (
        root / "benchmarks/zaff_cpcm/uracil_water/uracil_14w_gfnff_optimized.xyz",
        root / "benchmarks/seraph/reference_solvent_library/carbon_tetrachloride_bath.xyz",
        root / "benchmarks/seraph/reference_solvent_library/acetonitrile_bath.xyz",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=defaults)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    cases = [run_case(path.expanduser().resolve()) for path in arguments.paths]
    large = [record for record in cases if int(record["atoms"]) >= 256]
    slopes = {}
    if len(large) >= 2:
        sizes = np.log(np.asarray([record["atoms"] for record in large], dtype=float))
        for name, values in {
            "total_time": [record["total_seconds"] for record in large],
            "wilson_nnz": [record["wilson_nnz"] for record in large],
            "peak_rss": [record["peak_rss_bytes"] for record in large],
            "oracle_topology_cold": [
                record["timing"]["oracle_topology_cold_seconds"] for record in large
            ],
            "oracle_primitive_contract": [
                record["timing"]["oracle_primitive_contract_seconds"] for record in large
            ],
        }.items():
            slopes[name] = float(np.polyfit(sizes, np.log(np.asarray(values)), 1)[0])
    limits = {
        "total_time": 1.35,
        "wilson_nnz": 1.15,
        "peak_rss": 1.35,
        "oracle_topology_cold": 1.35,
        "oracle_primitive_contract": 1.35,
    }
    payload = {
        "schema": SCHEMA,
        "cases": cases,
        "large_case_log_log_slopes": slopes,
        "scaling_limits": limits,
        "scaling_gate": (
            "PASS"
            if slopes and all(slopes[name] <= limit for name, limit in limits.items())
            else "FAIL"
        ),
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
