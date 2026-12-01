#!/usr/bin/env python3
"""Validate coupled reconstruction and substituent transport in one workflow."""

from __future__ import annotations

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
from matrix_switch import STRICT_SWITCH, parse_smiles  # noqa: E402
from matrix_gui.owner_engines.ring_reconstruction import (  # noqa: E402
    RingReconstructionSettings,
    RingReconstructionWorkflow,
)
from matrix_smith import (  # noqa: E402
    cremer_pople_cartesian_components,
    detach_ring_system_substituents,
)


CASES = (
    ("methyl-decalin", "fused", 3),
    ("chloro-norbornane", "bridged", 3),
)
CP_DISPLACEMENT_NORM_ANGSTROM = 0.04


def _target(reference: np.ndarray) -> np.ndarray:
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    return reference + CP_DISPLACEMENT_NORM_ANGSTROM * direction


def _chiral_centers(source: Path) -> tuple[int, ...]:
    smiles = source.read_text(encoding="utf-8").split()[0]
    graph = parse_smiles(smiles)
    return tuple(
        atom.index
        for atom in graph.atoms
        if atom.chirality is not None
    )


def _oriented_neighbor_volumes(
    coordinates: np.ndarray,
    bonds: tuple[tuple[int, int], ...],
    centers: tuple[int, ...],
) -> tuple[float, ...]:
    adjacency = [set() for _ in coordinates]
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    values = []
    for center in centers:
        neighbors = sorted(adjacency[center])
        if len(neighbors) != 4:
            raise ValueError(f"chiral center {center + 1} does not have four neighbors")
        vertices = coordinates[np.asarray(neighbors, dtype=int)]
        values.append(
            float(
                np.linalg.det(
                    np.column_stack(
                        (
                            vertices[0] - vertices[3],
                            vertices[1] - vertices[3],
                            vertices[2] - vertices[3],
                        )
                    )
                )
            )
        )
    return tuple(values)


def main() -> int:
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name, topology, expected_chiral_centers in CASES:
        source = HERE / "data" / f"{name}.smi"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        rings = tuple(tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings)
        selected = rings[0]
        plan = detach_ring_system_substituents(
            geometry.coordinates_angstrom,
            graph.bonds,
            rings,
        )
        heavy_components = tuple(
            component
            for component in plan.components
            if any(numbers[atom] > 1 for atom in component.atoms)
        )
        centers = _chiral_centers(source)
        initial_volumes = _oriented_neighbor_volumes(
            geometry.coordinates_angstrom,
            tuple(graph.bonds),
            centers,
        )
        reference_cp = cremer_pople_cartesian_components(
            geometry.coordinates_angstrom[np.asarray(selected, dtype=int)]
        )
        state = RingReconstructionWorkflow().run(
            RingReconstructionSettings(
                source=source,
                target_cp_components=tuple(float(value) for value in _target(reference_cp)),
                output_dir=output / name,
            )
        )
        final_geometry = read_geometry(state.output_geometry)
        final_volumes = _oriented_neighbor_volumes(
            final_geometry.coordinates_angstrom,
            tuple(graph.bonds),
            centers,
        )
        chirality_preserved = bool(
            len(centers) == expected_chiral_centers
            and all(abs(value) > 1.0e-6 for value in (*initial_volumes, *final_volumes))
            and all(
                initial * final > 0.0
                for initial, final in zip(initial_volumes, final_volumes, strict=True)
            )
        )
        passed = bool(
            state.accepted
            and state.reconstruction_mode == "coupled-ring-system"
            and state.ring_system_ring_count >= 2
            and len(heavy_components) == 1
            and chirality_preserved
        )
        records.append(
            {
                "case": name,
                "topology": topology,
                "ring_system_ring_count": state.ring_system_ring_count,
                "ring_system_atom_count": len(state.ring_system_atoms),
                "heavy_substituent_components": len(heavy_components),
                "chiral_centers": [center + 1 for center in centers],
                "oriented_volumes_initial": list(initial_volumes),
                "oriented_volumes_final": list(final_volumes),
                "chirality_preserved": chirality_preserved,
                "cp_displacement_norm_angstrom": CP_DISPLACEMENT_NORM_ANGSTROM,
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
                ),
                "substituent_rigidity_error_angstrom": (
                    state.substituent_rigidity_error_angstrom
                ),
                "topology_preserved": state.topology_preserved,
                "tetrahedral_centers_audited": [
                    center + 1 for center in state.tetrahedral_centers_audited
                ],
                "stereochemistry_preserved": state.stereochemistry_preserved,
                "accepted": state.accepted,
                "passed": passed,
            }
        )
    summary = {
        "schema": "matrix.smith.substituted_polycyclic_reconstruction.validation.v1",
        "input_geometry_policy": (
            "SMILES interpreted and seeded by MATRIX SWITCH in strict-switch "
            "mode, followed by the canonical GFN-FF relaxation; versions and "
            "checksums are frozen in each Keymaker manifest. These are "
            "geometry/topology tests, not electronic-structure minima."
        ),
        "target_policy": (
            "add a deterministic complete-CP displacement of norm 0.04 angstrom "
            "to the first ORACLE ring"
        ),
        "acceptance": (
            "coupled ring-block convergence, one heavy mono-anchor component, "
            "complete graph and bond preservation, rigid substituent transport, "
            "and preservation of every audited tetrahedral volume sign"
        ),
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
