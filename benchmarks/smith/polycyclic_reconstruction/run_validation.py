#!/usr/bin/env python3
"""Validate coupled CP reconstruction of fused and bridged ring systems."""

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
from matrix_switch import STRICT_SWITCH  # noqa: E402
from matrix_gui.owner_engines.ring_reconstruction import (  # noqa: E402
    RingReconstructionSettings,
    RingReconstructionWorkflow,
)
from matrix_smith import cremer_pople_cartesian_components  # noqa: E402


CASES = ("azulene", "decalin", "norbornane")
CP_DISPLACEMENT_NORM_ANGSTROM = 0.04


def _target(reference: np.ndarray) -> np.ndarray:
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    return reference + CP_DISPLACEMENT_NORM_ANGSTROM * direction


def main() -> int:
    references = ROOT / "benchmarks" / "smith" / "ring_validation" / "results" / "references"
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name in CASES:
        source = references / f"{name}.xyz"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        _continuous, _graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        selected = tuple(int(atom) for atom in ringset.rings[0].atoms)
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
        passed = bool(
            state.accepted
            and state.reconstruction_mode == "coupled-ring-system"
            and state.ring_system_ring_count >= 2
            and state.maximum_molecular_bond_error_angstrom <= 2.0e-8
        )
        records.append(
            {
                "case": name,
                "selected_ring_size": len(selected),
                "ring_system_ring_count": state.ring_system_ring_count,
                "ring_system_atom_count": len(state.ring_system_atoms),
                "cp_displacement_norm_angstrom": CP_DISPLACEMENT_NORM_ANGSTROM,
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
                ),
                "angle_rms_degrees": state.angle_rms_degrees,
                "angle_max_degrees": state.angle_max_degrees,
                "evaluations": state.evaluations,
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
        "schema": "matrix.smith.polycyclic_reconstruction.validation.v1",
        "target_policy": (
            "add a deterministic complete-CP displacement of norm 0.04 angstrom "
            "to the first ORACLE ring"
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
