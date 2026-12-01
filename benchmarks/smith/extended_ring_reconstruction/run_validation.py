#!/usr/bin/env python3
"""Validate automatic SMILES/XYZ handling on crowns and [6]helicene."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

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


CROWNS = (
    ("12-crown-4", 9269, 12),
    ("15-crown-5", 36336, 15),
    ("18-crown-6", 28557, 18),
    ("21-crown-7", 93160, 21),
)
CP_DISPLACEMENT_NORM_ANGSTROM = 0.04
RESIDUAL_TOLERANCE_ANGSTROM = 2.0e-8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _target(reference: np.ndarray) -> np.ndarray:
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    return reference + CP_DISPLACEMENT_NORM_ANGSTROM * direction


def _topology(source: Path):
    geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    rings = tuple(tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings)
    return geometry, graph, rings


def _adjacency(rings: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    neighbors = [set() for _ring in rings]
    for left in range(len(rings)):
        for right in range(left + 1, len(rings)):
            if len(set(rings[left]).intersection(rings[right])) >= 2:
                neighbors[left].add(right)
                neighbors[right].add(left)
    return tuple(tuple(sorted(row)) for row in neighbors)


def _helicene_targets(
    rings: tuple[tuple[int, ...], ...],
) -> tuple[tuple[str, int], ...]:
    neighbors = _adjacency(rings)
    terminals = tuple(index for index, row in enumerate(neighbors) if len(row) == 1)
    if len(rings) != 6 or len(terminals) != 2:
        raise ValueError("[6]helicene must be perceived as a six-cycle path graph")
    terminal = min(terminals)
    distances = {terminal: 0}
    queue = [terminal]
    while queue:
        current = queue.pop(0)
        for neighbor in neighbors[current]:
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    internal = min(index for index, distance in distances.items() if distance == 2)
    return (("terminal6", terminal), ("internal6", internal))


def _ring_normal(coordinates: np.ndarray, ring: tuple[int, ...]) -> np.ndarray:
    vertices = coordinates[np.asarray(ring, dtype=int)]
    center = vertices.mean(axis=0)
    shifted = vertices - center
    normal = sum(
        np.cross(shifted[index], shifted[(index + 1) % len(shifted)])
        for index in range(len(shifted))
    )
    return normal / np.linalg.norm(normal)


def _helicity(
    coordinates: np.ndarray,
    rings: tuple[tuple[int, ...], ...],
) -> float:
    neighbors = _adjacency(rings)
    terminals = sorted(index for index, row in enumerate(neighbors) if len(row) == 1)
    left, right = (rings[index] for index in terminals)
    left_center = coordinates[np.asarray(left, dtype=int)].mean(axis=0)
    right_center = coordinates[np.asarray(right, dtype=int)].mean(axis=0)
    return float(
        np.dot(
            np.cross(
                _ring_normal(coordinates, left),
                _ring_normal(coordinates, right),
            ),
            right_center - left_center,
        )
    )


def _run_case(
    source: Path,
    output: Path,
    ring_index: int,
):
    geometry, _graph, rings = _topology(source)
    ring = rings[ring_index]
    reference = cremer_pople_cartesian_components(
        geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
    )
    state = RingReconstructionWorkflow().run(
        RingReconstructionSettings(
            source=source,
            target_cp_components=tuple(float(value) for value in _target(reference)),
            output_dir=output,
            ring_index=ring_index,
        )
    )
    return geometry, rings, state


def main() -> int:
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name, cid, expected_size in CROWNS:
        source = HERE / "data" / f"{name}.smi"
        geometry, _graph, rings = _topology(source)
        if len(rings) != 1 or len(rings[0]) != expected_size:
            raise ValueError(f"{name}: expected one {expected_size}-membered ring")
        _reference, _rings, state = _run_case(source, output / name, 0)
        passed = bool(
            state.accepted
            and state.cp_residual_norm_angstrom <= RESIDUAL_TOLERANCE_ANGSTROM
            and state.maximum_molecular_bond_error_angstrom
            <= RESIDUAL_TOLERANCE_ANGSTROM
        )
        records.append(
            {
                "case": name,
                "input_format": "SMILES",
                "pubchem_cid": cid,
                "ring_size": expected_size,
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
                ),
                "angle_rms_degrees": state.angle_rms_degrees,
                "evaluations": state.evaluations,
                "accepted": state.accepted,
                "passed": passed,
            }
        )

    source = HERE / "data" / "hexahelicene.xyz"
    reference_geometry, _graph, rings = _topology(source)
    initial_helicity = _helicity(reference_geometry.coordinates_angstrom, rings)
    for target_name, ring_index in _helicene_targets(rings):
        _reference, _rings, state = _run_case(
            source,
            output / "hexahelicene" / target_name,
            ring_index,
        )
        final_geometry = read_geometry(state.output_geometry)
        final_helicity = _helicity(final_geometry.coordinates_angstrom, rings)
        handedness_preserved = bool(
            abs(initial_helicity) > 1.0e-6
            and abs(final_helicity) > 1.0e-6
            and initial_helicity * final_helicity > 0.0
        )
        passed = bool(
            state.accepted
            and state.ring_system_ring_count == 6
            and len(state.ring_system_atoms) == 26
            and handedness_preserved
        )
        records.append(
            {
                "case": "[6]helicene",
                "target": target_name,
                "input_format": "XYZ",
                "pubchem_cid": 98863,
                "ring_index_one_based": ring_index + 1,
                "ring_system_ring_count": state.ring_system_ring_count,
                "ring_system_atom_count": len(state.ring_system_atoms),
                "initial_helicity_scalar": initial_helicity,
                "final_helicity_scalar": final_helicity,
                "helical_handedness_preserved": handedness_preserved,
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
                ),
                "angle_rms_degrees": state.angle_rms_degrees,
                "evaluations": state.evaluations,
                "accepted": state.accepted,
                "passed": passed,
            }
        )

    summary = {
        "schema": "matrix.smith.extended_ring_reconstruction.validation.v1",
        "input_contract": (
            "user supplies SMILES or XYZ; the program performs topology and "
            "cycle perception, canonical ordering, target selection, coupled "
            "reconstruction and final audits automatically; [6]helicene uses "
            "XYZ because ordinary SMILES does not select helical handedness"
        ),
        "helicene_source_sdf": "data/hexahelicene_pubchem_98863.sdf",
        "helicene_source_sdf_sha256": _sha256(
            HERE / "data" / "hexahelicene_pubchem_98863.sdf"
        ),
        "cp_displacement_norm_angstrom": CP_DISPLACEMENT_NORM_ANGSTROM,
        "cases": records,
        "passed": sum(bool(record["passed"]) for record in records),
        "total": len(records),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
