#!/usr/bin/env python3
"""Transform the erythromycin xTB Hessian and expose SONIC block locality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_architect import curvilinear_internal_hessian_from_cartesian  # noqa: E402
from matrix_chem import (  # noqa: E402
    preprocess_to_enriched_xyz,
    read_geometry,
    write_validation_section,
)
from matrix_switch import STRICT_SWITCH  # noqa: E402
from matrix_smith import build_gic_b_matrix, write_gicforge_build_sections  # noqa: E402
from matrix_xtb import hessian_input_from_xtb_files, read_xtb_point_result  # noqa: E402


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def _family_group(family: str) -> str:
    folded = family.upper()
    if "RING" in folded or "PUCKER" in folded or "BUTTERFLY" in folded:
        return "ring puckering"
    if "STRETCH" in folded or folded in {"BOND", "R"}:
        return "stretching"
    if "BEND" in folded or "ANGLE" in folded:
        return "bending"
    if "TORS" in folded or "DIHED" in folded:
        return "torsion"
    return "other"


def _normalized_hessian(hessian: np.ndarray) -> np.ndarray:
    diagonal = np.maximum(np.abs(np.diag(hessian)), 1.0e-12)
    return np.abs(hessian) / np.sqrt(np.outer(diagonal, diagonal))


def main() -> int:
    arguments = _arguments()
    if arguments.workers < 1:
        raise ValueError("workers must be positive")
    run_dir = HERE / "results" / "hessian_locality" / "erythromycin"
    source = run_dir / "input.xyz"
    contract = run_dir / "erythromycin.xyzin"
    preprocess_to_enriched_xyz(source, contract)
    write_validation_section(contract)
    definition = write_gicforge_build_sections(
        contract,
        symmetrize=False,
        ring_puckering_model="triangular_flap",
    )
    geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
    coordinates = np.asarray(geometry.coordinates_angstrom, dtype=float)

    timings = {}
    matrices = {}
    for label, workers in (("serial", 1), ("parallel", arguments.workers)):
        start = perf_counter()
        matrices[label] = build_gic_b_matrix(
            definition,
            coordinates_angstrom=coordinates,
            parallel_workers=workers,
        )
        timings[label] = perf_counter() - start
    if not np.allclose(matrices["serial"].rows, matrices["parallel"].rows, atol=1.0e-13):
        raise RuntimeError("serial and parallel Wilson B matrices differ")

    hessian_input = hessian_input_from_xtb_files(
        run_dir / "hessian",
        geometry=source,
        spectrum=run_dir / "vibspectrum",
        output=run_dir / "xtb.out",
        method="GFN2-xTB",
        version="6.7.1",
    )
    point = read_xtb_point_result(
        run_dir / "xtb_grad.out",
        gradient=run_dir / "gradient",
        geometry=source,
    )
    transformed = curvilinear_internal_hessian_from_cartesian(
        definition,
        hessian_input.cartesian_hessian,
        point.gradient_hartree_per_bohr,
        coordinates_angstrom=coordinates,
        parallel_workers=arguments.workers,
    )

    groups = tuple(_family_group(gic.family) for gic in definition.gics)
    group_order = ("stretching", "bending", "torsion", "other", "ring puckering")
    order = np.asarray(
        sorted(range(len(groups)), key=lambda index: (group_order.index(groups[index]), index)),
        dtype=int,
    )
    ordered_groups = tuple(groups[index] for index in order)
    normalized = _normalized_hessian(transformed.hessian_internal)
    ordered = normalized[np.ix_(order, order)]
    ring_indices = tuple(index for index, group in enumerate(groups) if group == "ring puckering")
    skeleton_indices = tuple(index for index, group in enumerate(groups) if group != "ring puckering")
    coupling = normalized[np.ix_(ring_indices, skeleton_indices)]
    boundaries = []
    start = 0
    for group in group_order:
        count = ordered_groups.count(group)
        if count:
            boundaries.append({"family": group, "start": start, "stop": start + count})
            start += count

    np.savez_compressed(
        run_dir / "sonic_hessian_locality.npz",
        normalized_hessian=ordered,
        ordering=order,
        labels=np.asarray([definition.gics[index].name for index in order]),
        groups=np.asarray(ordered_groups),
    )
    payload = {
        "schema": "matrix.smith.biological_hessian_locality.v1",
        "molecule": "erythromycin",
        "pubchem_cid": 12560,
        "method": "GFN2-xTB",
        "atom_count_including_hydrogen": len(geometry.atoms),
        "coordinate_count": len(definition.gics),
        "coordinate_rank": definition.rank,
        "ring_puckering_coordinate_count": len(ring_indices),
        "coordinate_blocks": boundaries,
        "normalized_ring_skeleton_rms": float(
            np.linalg.norm(coupling) / np.sqrt(coupling.size)
        ),
        "normalized_ring_skeleton_max": float(np.max(coupling)),
        "b_matrix_serial_seconds": timings["serial"],
        "b_matrix_parallel_seconds": timings["parallel"],
        "b_matrix_parallel_workers": arguments.workers,
        "b_matrix_parallel_speedup": timings["serial"] / timings["parallel"],
        "b_prime_backend": transformed.b_prime_backend,
        "b_prime_nnz": transformed.b_prime_nnz,
        "curvature_correction_norm": transformed.correction_norm,
        "serial_parallel_b_identical": True,
        "data_file": "sonic_hessian_locality.npz",
    }
    (run_dir / "sonic_hessian_locality.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
