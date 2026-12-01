#!/usr/bin/env python3
"""Benchmark the sparse ORACLE -> SMITH -> LINK coordinate pipeline.

Each molecular size runs in a fresh process.  The synthetic covalent chain has
bounded degree and deliberately avoids calculator work, so the record isolates
the coordinate infrastructure whose asymptotic contract is under test.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from matrix_chem import build_primitive_contract, build_topology_objects
from matrix_chem.symmetry import MolecularSymmetry, SymmetryOperation
from matrix_link.internal_coordinates import CertifiedSparseInverseOperator
from matrix_link.typed_onic import TypedOnicRuntime
from matrix_smith import (
    build_audited_composite_onic_definition,
    build_natural_internal_block,
    evaluate_natural_internal_block,
)
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive
from matrix_smith.evaluation import build_sparse_gic_b_matrix
from matrix_smith.symmetrization import _select_ranked_primitives_with_diagnostics


SCHEMA = "matrix.link.sparse_coordinate_pipeline_profile.v1"
_FAMILY = {
    "bond": "STRETCH",
    "hbond_dist": "STRETCH",
    "pseudo_bond": "STRETCH",
    "angle": "BEND",
    "linear_bend": "BEND",
    "dihedral": "TORSION",
    "out_of_plane": "OUT_OF_PLANE",
}


def _timed(records: dict[str, float], name: str, operation):
    started = perf_counter()
    value = operation()
    records[name] = perf_counter() - started
    return value


def _chain(atom_count: int) -> tuple[np.ndarray, np.ndarray]:
    atom = np.arange(atom_count, dtype=float)
    coordinates = np.column_stack(
        (1.3 * atom, 0.35 * ((-1.0) ** atom), 0.2 * np.sin(0.7 * atom))
    )
    return coordinates, np.full(atom_count, 6, dtype=int)


def _gic_candidates(contract) -> tuple[GICPrimitive, ...]:
    return tuple(
        GICPrimitive(
            identifier=f"P{index:06d}",
            name=f"P{index:06d}",
            family=_FAMILY[primitive.kind],
            function=primitive.function,
            atoms=tuple(atom + 1 for atom in primitive.atoms),
            mode=primitive.mode,
            ref_atoms=tuple(atom + 1 for atom in primitive.ref),
            provenance="ORACLE",
        )
        for index, primitive in enumerate(contract.primitives)
    )


def _identity_symmetry(atom_count: int) -> MolecularSymmetry:
    identity = SymmetryOperation(
        "E",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        tuple(range(1, atom_count + 1)),
        0.0,
    )
    return MolecularSymmetry(
        "C1",
        (identity,),
        tuple((index,) for index in range(1, atom_count + 1)),
        0.0,
        0.0,
    )


def _run_child(atom_count: int) -> dict[str, object]:
    coordinates, numbers = _chain(atom_count)
    records: dict[str, float] = {}
    topology = _timed(
        records,
        "oracle_topology_seconds",
        lambda: build_topology_objects(coordinates, numbers),
    )
    discrete = topology[1]
    primitive_contract = _timed(
        records,
        "oracle_primitive_contract_seconds",
        lambda: build_primitive_contract(discrete, coordinates),
    )
    candidates = _timed(
        records,
        "oracle_to_smith_candidates_seconds",
        lambda: _gic_candidates(primitive_contract),
    )
    target_rank = 3 * atom_count - 6
    selected, rank, selection_diagnostics = _timed(
        records,
        "smith_minimum_conditioning_seconds",
        lambda: _select_ranked_primitives_with_diagnostics(
            candidates,
            coordinates,
            target_rank=target_rank,
            rank_tolerance=1.0e-10,
            condition_ordinary=False,
        ),
    )
    if rank != target_rank:
        raise RuntimeError(f"SMITH selected rank {rank}, expected {target_rank}")
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index:06d}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
        )
        for index, primitive in enumerate(selected)
    )
    definition = GICDefinition(
        backend="matrix-smith-native.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=rank,
        rank=rank,
        candidate_count=len(candidates),
        reference_coordinates_angstrom=tuple(map(tuple, coordinates)),
        primitives=selected,
        gics=gics,
    )
    assembled_b = _timed(
        records,
        "smith_csr_assembly_seconds",
        lambda: build_sparse_gic_b_matrix(definition, coordinates_angstrom=coordinates),
    )
    block = _timed(
        records,
        "smith_natural_block_seconds",
        lambda: build_natural_internal_block(
            definition,
            atom_indices_one_based=tuple(range(1, atom_count + 1)),
        ),
    )
    block_evaluation = _timed(
        records,
        "smith_block_evaluation_seconds",
        lambda: evaluate_natural_internal_block(block, definition, coordinates),
    )
    composite = _timed(
        records,
        "smith_composite_certificate_seconds",
        lambda: build_audited_composite_onic_definition(
            tuple("C" for _ in range(atom_count)),
            coordinates,
            blocks=(block,),
            block_b_matrices=(block_evaluation.b_matrix,),
            symmetry=_identity_symmetry(atom_count),
        ),
    )
    runtime = TypedOnicRuntime(composite, payloads={"MOL1": definition})
    evaluation = _timed(
        records,
        "link_sparse_runtime_evaluation_seconds",
        lambda: runtime.evaluate(coordinates),
    )
    operator = _timed(
        records,
        "link_inverse_operator_setup_seconds",
        lambda: CertifiedSparseInverseOperator(
            evaluation.b_matrix,
            evaluation.direct_sum_certificate,
            coordinates_angstrom=coordinates,
        ),
    )
    vector = np.linspace(-1.0e-5, 1.0e-5, rank)
    displacement = _timed(
        records,
        "link_cartesian_map_action_seconds",
        lambda: operator.matvec(vector),
    )
    _timed(
        records,
        "link_metric_action_seconds",
        lambda: operator.metric_matvec(vector),
    )
    residual = float(np.linalg.norm(operator.b_matvec(displacement) - vector))
    raw_peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_bytes = raw_peak_rss if sys.platform == "darwin" else raw_peak_rss * 1024
    certificate = evaluation.direct_sum_certificate
    return {
        "atoms": atom_count,
        "active_coordinates": rank,
        "primitive_count": len(primitive_contract.primitives),
        "primitive_storage": primitive_contract.b_matrix_storage,
        "primitive_rank_method": primitive_contract.b_matrix_rank_method,
        "smith_rank_method": selection_diagnostics.rank_method,
        "wilson_nnz": evaluation.b_matrix.nnz,
        "assembled_wilson_nnz": assembled_b.nnz,
        "inverse_solver": operator.solver_method,
        "inverse_stored_values": operator.stored_value_count,
        "direct_sum_components": certificate.component_count,
        "separator_rows": certificate.separator_row_count,
        "largest_row_block": certificate.largest_row_block,
        "right_inverse_residual": residual,
        "component_seconds": records,
        "coordinate_pipeline_seconds": float(sum(records.values())),
        "peak_rss_bytes": peak_rss_bytes,
    }


def _slope(records: list[dict[str, object]], field: str) -> float:
    sizes = np.log(np.asarray([record["atoms"] for record in records], dtype=float))
    values = np.log(np.asarray([record[field] for record in records], dtype=float))
    return float(np.polyfit(sizes, values, 1)[0])


def _profile(sizes: tuple[int, ...]) -> dict[str, object]:
    records = []
    for size in sizes:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child-size", str(size)],
            check=True,
            capture_output=True,
            text=True,
        )
        records.append(json.loads(completed.stdout))
    root = Path(__file__).resolve().parents[3]
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    slopes = {
        "coordinate_pipeline_time": _slope(records, "coordinate_pipeline_seconds"),
        "inverse_stored_values": _slope(records, "inverse_stored_values"),
        "wilson_nnz": _slope(records, "wilson_nnz"),
        "peak_rss": _slope(records, "peak_rss_bytes"),
    }
    limits = {
        "inverse_stored_values": 1.10,
        "wilson_nnz": 1.10,
        "peak_rss": 1.25,
        "coordinate_pipeline_time": 1.35,
    }
    return {
        "schema": SCHEMA,
        "scope": "bounded-degree synthetic covalent coordinate pipeline; calculator excluded",
        "timing_policy": "fresh_process_report_only",
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "logical_cpu_count": os.cpu_count(),
        },
        "git_commit": commit,
        "git_worktree_dirty": dirty,
        "records": records,
        "log_log_slopes": slopes,
        "scaling_limits": limits,
        "scaling_gate": "PASS" if all(slopes[key] <= limit for key, limit in limits.items()) else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=(256, 512, 1024, 2048, 4096, 8192),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-size", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.child_size is not None:
        print(json.dumps(_run_child(arguments.child_size), sort_keys=True))
        return 0
    if len(arguments.sizes) < 2 or any(size < 256 for size in arguments.sizes):
        raise SystemExit("provide at least two sizes, each with at least 256 atoms")
    payload = _profile(tuple(arguments.sizes))
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
