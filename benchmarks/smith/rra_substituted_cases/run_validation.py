#!/usr/bin/env python3
"""Exercise Keymaker on the chlorine-substituted rings reported with RRA."""

from __future__ import annotations

import json
import math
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


CASES = (
    ("3R-5S-dichloro-1-2-dithiolane", 0.634, 42.0, 2),
    ("3S-5S-dichloro-1-2-dithiolane", 0.541, 51.3, 2),
    ("3S-chloro-1-2-dithiolane", 0.602, 352.7, 1),
)


def _target(amplitude: float, phase_degrees: float) -> tuple[float, float]:
    phase = math.radians(phase_degrees)
    # Table IV uses the IUPAC S1-S2-C3-C4-C5 order and
    # z_j ~ cos(phi + 2*pi*m*j/N).  Projection on the MATRIX cosine/sine
    # basis therefore gives (q cos(phi), -q sin(phi)).
    return amplitude * math.cos(phase), -amplitude * math.sin(phase)


def _chlorinated_ring_volumes(
    coordinates: np.ndarray,
    atoms: tuple[str, ...],
    bonds: tuple[tuple[int, int], ...],
    ring: tuple[int, ...],
) -> tuple[float, ...]:
    adjacency = [set() for _ in atoms]
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    values = []
    for position, center in enumerate(ring):
        chlorine = next(
            (neighbor for neighbor in adjacency[center] if atoms[neighbor].upper() == "CL"),
            None,
        )
        if chlorine is None:
            continue
        left = ring[(position - 1) % len(ring)]
        right = ring[(position + 1) % len(ring)]
        vectors = np.column_stack(
            (
                coordinates[left] - coordinates[center],
                coordinates[right] - coordinates[center],
                coordinates[chlorine] - coordinates[center],
            )
        )
        values.append(float(np.linalg.det(vectors)))
    return tuple(values)


def main() -> int:
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name, amplitude, phase, expected_centers in CASES:
        source = HERE / "data" / f"{name}.smi"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        ring = tuple(int(atom) for atom in ringset.rings[0].atoms)
        initial_volumes = _chlorinated_ring_volumes(
            geometry.coordinates_angstrom,
            geometry.atoms,
            tuple(graph.bonds),
            ring,
        )
        state = RingReconstructionWorkflow().run(
            RingReconstructionSettings(
                source=source,
                target_cp_components=_target(amplitude, phase),
                output_dir=output / name,
            )
        )
        final_geometry = read_geometry(state.output_geometry)
        final_volumes = _chlorinated_ring_volumes(
            final_geometry.coordinates_angstrom,
            final_geometry.atoms,
            tuple(graph.bonds),
            ring,
        )
        chirality_preserved = bool(
            len(initial_volumes) == len(final_volumes) == expected_centers
            and all(
                initial * final > 0.0
                for initial, final in zip(initial_volumes, final_volumes, strict=True)
            )
        )
        passed = bool(state.accepted and chirality_preserved)
        records.append(
            {
                "case": name,
                "published_q2_angstrom": amplitude,
                "published_phi2_degrees": phase,
                "canonical_target_components_angstrom": list(_target(amplitude, phase)),
                "chlorinated_stereocenters": expected_centers,
                "oriented_volumes_initial": list(initial_volumes),
                "oriented_volumes_final": list(final_volumes),
                "chirality_preserved": chirality_preserved,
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
        "schema": "matrix.smith.rra_substituted_cases.validation.v1",
        "source": (
            "Lema-Saavedra and Fernandez-Ramos, J. Chem. Phys. 164, 074109 "
            "(2026), Table IV"
        ),
        "doi": "10.1063/5.0315467",
        "phase_policy": (
            "Table IV uses the IUPAC S1-S2-C3-C4-C5 ring order, identical to "
            "the deterministic ORACLE order for these inputs. Its published "
            "z_j proportional to cos(phi2 + 4*pi*(j-1)/5) convention maps to "
            "MATRIX Cartesian components [q2*cos(phi2), -q2*sin(phi2)]. This "
            "tests reconstruction and substituent transport, not a new "
            "electronic-structure optimization."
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
