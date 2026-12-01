#!/usr/bin/env python3
"""Validate complete-ring reconstruction and substituent repositioning."""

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
from matrix_smith import (  # noqa: E402
    cremer_pople_cartesian_components,
    detach_ring_substituents,
)


CASES = (
    ("methylcyclohexane", 1, False),
    ("gem-dimethylcyclohexane", 2, False),
    ("methyl-oxane", 1, False),
    ("spiro-4-5-decane", 1, True),
)


def main() -> int:
    results_dir = HERE / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name, expected_heavy_components, expect_extended_protection in CASES:
        source = HERE / "data" / f"{name}.smi"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        rings = tuple(tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings)
        ring = rings[0]
        protected = tuple(sorted({atom for candidate in rings for atom in candidate}))
        plan = detach_ring_substituents(
            geometry.coordinates_angstrom,
            graph.bonds,
            ring,
            protected_atoms=protected,
        )
        heavy_components = sum(
            any(numbers[atom] > 1 for atom in component.atoms)
            for component in plan.components
        )
        reference_cp = cremer_pople_cartesian_components(
            geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
        )
        target_cp = 1.06 * reference_cp
        state = RingReconstructionWorkflow().run(
            RingReconstructionSettings(
                source=source,
                target_cp_components=tuple(float(value) for value in target_cp),
                output_dir=results_dir / name,
            )
        )
        protection_ok = (len(protected) > len(ring)) == expect_extended_protection
        passed = bool(
            state.accepted
            and heavy_components == expected_heavy_components
            and protection_ok
        )
        records.append(
            {
                "case": name,
                "ring_size": len(ring),
                "ring_count": len(rings),
                "heavy_substituent_components": heavy_components,
                "expected_heavy_substituent_components": expected_heavy_components,
                "protected_ring_atoms": len(protected),
                "substituent_rigidity_error_angstrom": (
                    state.substituent_rigidity_error_angstrom
                ),
                "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                "maximum_ring_bond_error_angstrom": (
                    state.maximum_ring_bond_error_angstrom
                ),
                "maximum_molecular_bond_error_angstrom": (
                    state.maximum_molecular_bond_error_angstrom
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
        "schema": "matrix.smith.substituent_repositioning.validation.v1",
        "input_geometry_policy": (
            "SMILES interpreted and seeded by MATRIX SWITCH in strict-switch "
            "mode, followed by the canonical GFN-FF relaxation; versions and "
            "checksums are frozen in each Keymaker manifest. These are "
            "geometry/topology tests, not electronic-structure minima."
        ),
        "target_cp_scale": 1.06,
        "cases": records,
        "passed": sum(bool(record["passed"]) for record in records),
        "total": len(records),
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
