#!/usr/bin/env python3
"""Validate automatic ring reconstruction in large biological molecules."""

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

from matrix_chem import build_topology_objects, read_geometry  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_switch import STRICT_SWITCH  # noqa: E402
from matrix_gui.owner_engines.ring_reconstruction import (  # noqa: E402
    RingReconstructionSettings,
    RingReconstructionWorkflow,
)
from matrix_smith import cremer_pople_cartesian_components  # noqa: E402


CASES = (
    ("paclitaxel", 36314),
    ("vancomycin", 14969),
    ("rifampicin", 135398735),
    ("erythromycin", 12560),
)
CP_DISPLACEMENT_NORM_ANGSTROM = 0.02
RESIDUAL_TOLERANCE_ANGSTROM = 2.0e-8


def _topology(source: Path):
    geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _continuous, _graph, ringset, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    rings = tuple(tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings)
    return geometry, rings


def _shared_neighbors(
    rings: tuple[tuple[int, ...], ...], ring_index: int
) -> int:
    atoms = set(rings[ring_index])
    return sum(
        len(atoms.intersection(other)) >= 2
        for index, other in enumerate(rings)
        if index != ring_index
    )


def _target_ring(rings: tuple[tuple[int, ...], ...]) -> int:
    """Select a large, maximally coupled ring without molecule-specific indices."""

    return min(
        range(len(rings)),
        key=lambda index: (
            -len(rings[index]),
            -_shared_neighbors(rings, index),
            tuple(rings[index]),
        ),
    )


def _target(reference: np.ndarray) -> np.ndarray:
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    return reference + CP_DISPLACEMENT_NORM_ANGSTROM * direction


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=tuple(name for name, _cid in CASES),
        help="run one molecule (used to distribute independent cases)",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="merge completed per-molecule records without repeating reconstruction",
    )
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    if arguments.collect:
        if arguments.case is not None:
            raise ValueError("--collect and --case are mutually exclusive")
        collected = []
        for name, _cid in CASES:
            payload = json.loads(
                (output / f"summary-{name}.json").read_text(encoding="utf-8")
            )
            record = payload["cases"][0]
            _geometry, rings = _topology(HERE / "data" / f"{name}.smi")
            ring_index = _target_ring(rings)
            record["target_ring_atoms_one_based"] = [
                atom + 1 for atom in rings[ring_index]
            ]
            collected.append(record)
        summary = {
            "schema": "matrix.smith.biological_polycycle_reconstruction.validation.v1",
            "input_contract": (
                "PubChem isomeric SMILES are the only molecular input; the program "
                "generates the three-dimensional geometry and automatically performs "
                "connectivity and cycle perception, canonical ring ordering, target "
                "selection, coupled reconstruction, and graph/stereochemical audits"
            ),
            "target_policy": (
                "select the largest perceived ring, maximize the number of rings that "
                "share an edge when sizes tie, and use canonical atom order as the "
                "final deterministic tie-breaker"
            ),
            "cp_displacement_norm_angstrom": CP_DISPLACEMENT_NORM_ANGSTROM,
            "cases": collected,
            "passed": sum(bool(record["passed"]) for record in collected),
            "total": len(CASES),
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["passed"] == summary["total"] else 1
    records: list[dict[str, object]] = []
    selected = tuple(
        case for case in CASES if arguments.case is None or case[0] == arguments.case
    )
    for name, cid in selected:
        source = HERE / "data" / f"{name}.smi"
        geometry, rings = _topology(source)
        ring_index = _target_ring(rings)
        ring = rings[ring_index]
        reference = cremer_pople_cartesian_components(
            geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
        )
        start = perf_counter()
        state = RingReconstructionWorkflow().run(
            RingReconstructionSettings(
                source=source,
                target_cp_components=tuple(float(value) for value in _target(reference)),
                output_dir=output / name,
                ring_index=ring_index,
            )
        )
        wall_time = perf_counter() - start
        passed = bool(
            state.accepted
            and state.cp_residual_norm_angstrom <= RESIDUAL_TOLERANCE_ANGSTROM
            and state.maximum_molecular_bond_error_angstrom
            <= RESIDUAL_TOLERANCE_ANGSTROM
            and state.topology_preserved
            and state.stereochemistry_preserved
        )
        records.append(
            {
                "case": name,
                "input_format": "SMILES",
                "pubchem_cid": cid,
                "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                "atom_count_including_hydrogen": len(geometry.atoms),
                "ring_count": len(rings),
                "ring_sizes": sorted(len(item) for item in rings),
                "target_ring_index_one_based": ring_index + 1,
                "target_ring_atoms_one_based": [atom + 1 for atom in ring],
                "target_ring_size": len(ring),
                "target_shared_ring_neighbors": _shared_neighbors(rings, ring_index),
                "ring_system_ring_count": state.ring_system_ring_count,
                "ring_system_atom_count": len(state.ring_system_atoms),
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
                ),
                "angle_rms_degrees": state.angle_rms_degrees,
                "evaluations": state.evaluations,
                "wall_time_seconds": wall_time,
                "topology_preserved": state.topology_preserved,
                "stereochemistry_preserved": state.stereochemistry_preserved,
                "accepted": state.accepted,
                "passed": passed,
            }
        )
    summary = {
        "schema": "matrix.smith.biological_polycycle_reconstruction.validation.v1",
        "input_contract": (
            "PubChem isomeric SMILES are the only molecular input; the program "
            "generates the three-dimensional geometry and automatically performs "
            "connectivity and cycle perception, canonical ring ordering, target "
            "selection, coupled reconstruction, and graph/stereochemical audits"
        ),
        "target_policy": (
            "select the largest perceived ring, maximize the number of rings that "
            "share an edge when sizes tie, and use canonical atom order as the "
            "final deterministic tie-breaker"
        ),
        "cp_displacement_norm_angstrom": CP_DISPLACEMENT_NORM_ANGSTROM,
        "cases": records,
        "passed": sum(bool(record["passed"]) for record in records),
        "total": len(selected),
    }
    summary_name = "summary.json" if arguments.case is None else f"summary-{arguments.case}.json"
    (output / summary_name).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
