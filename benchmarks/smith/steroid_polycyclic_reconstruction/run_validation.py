#!/usr/bin/env python3
"""Validate coupled reconstruction across a series of steroid hormones."""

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


CASES = (
    ("estradiol", 5757),
    ("testosterone", 6013),
    ("progesterone", 5994),
    ("cortisol", 5754),
    ("aldosterone", 5839),
)
CP_DISPLACEMENT_NORM_ANGSTROM = 0.04
RESIDUAL_TOLERANCE_ANGSTROM = 2.0e-8


def _target(reference: np.ndarray) -> np.ndarray:
    direction = np.cos(np.arange(len(reference), dtype=float) + 0.37)
    direction /= np.linalg.norm(direction)
    return reference + CP_DISPLACEMENT_NORM_ANGSTROM * direction


def _target_rings(rings: tuple[tuple[int, ...], ...]) -> tuple[tuple[str, int], ...]:
    adjacency = [set() for _ring in rings]
    for left in range(len(rings)):
        for right in range(left + 1, len(rings)):
            if len(set(rings[left]).intersection(rings[right])) >= 2:
                adjacency[left].add(right)
                adjacency[right].add(left)
    five = [index for index, ring in enumerate(rings) if len(ring) == 5]
    if len(five) != 1:
        raise ValueError(f"expected one five-membered steroid ring, found {five}")
    d_ring = five[0]
    c_candidates = [
        index for index in adjacency[d_ring] if len(rings[index]) == 6
    ]
    if len(c_candidates) != 1:
        raise ValueError("could not identify the six-membered ring fused to D")
    c_ring = c_candidates[0]
    b_candidates = [
        index
        for index in adjacency[c_ring]
        if index != d_ring and len(rings[index]) == 6
    ]
    if len(b_candidates) != 1:
        raise ValueError("could not identify the central B ring from cycle adjacency")
    return (("D5", d_ring), ("B6", b_candidates[0]))


def main() -> int:
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for name, cid in CASES:
        source = HERE / "data" / f"{name}.smi"
        geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        rings = tuple(
            tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings
        )
        if sorted(len(ring) for ring in rings) != [5, 6, 6, 6]:
            raise ValueError(f"{name}: expected the 6-6-6-5 steroid nucleus")
        for target_name, ring_index in _target_rings(rings):
            ring = rings[ring_index]
            reference_cp = cremer_pople_cartesian_components(
                geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
            )
            state = RingReconstructionWorkflow().run(
                RingReconstructionSettings(
                    source=source,
                    target_cp_components=tuple(
                        float(value) for value in _target(reference_cp)
                    ),
                    output_dir=output / name / target_name,
                    ring_index=ring_index,
                )
            )
            passed = bool(
                state.accepted
                and state.reconstruction_mode == "coupled-ring-system"
                and state.ring_system_ring_count == 4
                and len(state.ring_system_atoms) == 17
                and state.cp_residual_norm_angstrom <= RESIDUAL_TOLERANCE_ANGSTROM
                and state.maximum_molecular_bond_error_angstrom
                <= RESIDUAL_TOLERANCE_ANGSTROM
                and state.topology_preserved
                and state.stereochemistry_preserved
            )
            records.append(
                {
                    "case": name,
                    "pubchem_cid": cid,
                    "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                    "target": target_name,
                    "ring_index_one_based": ring_index + 1,
                    "ring_size": len(ring),
                    "ring_sizes": [len(item) for item in rings],
                    "ring_system_ring_count": state.ring_system_ring_count,
                    "ring_system_atom_count": len(state.ring_system_atoms),
                    "cp_displacement_norm_angstrom": (
                        CP_DISPLACEMENT_NORM_ANGSTROM
                    ),
                    "cp_residual_norm_angstrom": state.cp_residual_norm_angstrom,
                    "maximum_molecular_bond_error_angstrom": (
                        state.maximum_molecular_bond_error_angstrom
                    ),
                    "angle_rms_degrees": state.angle_rms_degrees,
                    "angle_max_degrees": state.angle_max_degrees,
                    "evaluations": state.evaluations,
                    "topology_preserved": state.topology_preserved,
                    "stereochemistry_preserved": state.stereochemistry_preserved,
                    "accepted": state.accepted,
                    "passed": passed,
                }
            )
    summary = {
        "schema": "matrix.smith.steroid_polycyclic_reconstruction.validation.v1",
        "input_geometry_policy": (
            "PubChem isomeric SMILES interpreted and seeded by MATRIX SWITCH "
            "in strict-switch mode, followed by the canonical GFN-FF relaxation; "
            "these are frozen geometry/topology tests, not electronic-structure minima"
        ),
        "target_policy": (
            "identify D5 and B6 from cycle adjacency and add the same "
            "deterministic complete-CP displacement of norm 0.04 angstrom"
        ),
        "acceptance": (
            "four-ring coupled convergence, CP and bond residuals at most "
            "2e-8 angstrom, complete topology preservation and stereochemical "
            "audit"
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
