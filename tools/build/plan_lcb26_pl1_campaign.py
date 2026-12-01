#!/usr/bin/env python3
"""Prepare the PL1 campaign for LCB26 amino-acid and capped models.

The capped one-residue model is deliberately formyl/amide terminated:
``HCO-NH-C(alpha)(R)-CO-NH2``.  The two seeds per residue differ only by a
side-chain (or terminal OH for glycine) rotamer selected against the shared
MATRIX hydrogen-bond perception kernel.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from matrix_chem import (
    build_topology_objects,
    perceive_hydrogen_bonds,
    read_xyz,
    write_xyz,
)
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import amino_acid_definitions, build_peptide
from matrix_qm import GDV_L1_BASIS, GDV_L1_METHOD, GDV_L1_ROUTE


SCHEMA = "matrix.oracle.lcb26.pl1_population_campaign.v1"
PL1_OPTIMIZATION = {
    "backend": "gdv",
    "method": GDV_L1_METHOD,
    "basis": GDV_L1_BASIS,
    "route": GDV_L1_ROUTE,
    "geometry_level": "PL1",
}
PL1_POPULATION = {
    "backend": "gdv",
    "method": "PBE0",
    "basis": "def2-TZVP",
    "backend_keyword": "PBE1PBE/def2TZVP",
    "calculation": "single_point_on_converged_PL1_geometry",
    "observables": ["CM5", "Mayer"],
}


def prepare_campaign(lcb26_root: Path | str, output: Path | str) -> dict[str, object]:
    root = Path(lcb26_root).expanduser().resolve()
    target = Path(output).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for definition in amino_acid_definitions(root):
        for family, n_terminus, c_terminus, terminal_model in (
            ("amino_acid", "amine", "carboxylic_acid", "NH2-C(alpha)(R)-COOH"),
            (
                "capped_dipeptide_analogue",
                "formyl",
                "amide",
                "HCO-NH-C(alpha)(R)-CO-NH2",
            ),
        ):
            model_dir = target / ("amino_acids" if family == "amino_acid" else "capped_dipeptide_analogues") / definition.three_letter.lower()
            prefix = definition.three_letter.lower() if family == "amino_acid" else f"formyl-{definition.three_letter.lower()}-nh2"
            base_seed = model_dir / f"{prefix}-base-seed.xyz"
            built = build_peptide(
                definition.one_letter,
                base_seed,
                lcb26_root=root,
                n_terminus=n_terminus,
                c_terminus=c_terminus,
                conformation="C5",
            )
            labels = ("I", "II") if family == "amino_acid" else ("C5",)
            variants = _write_rotamer_variants(built.output_xyz, model_dir, prefix, labels=labels)
            for variant, seed, rotamer in variants:
                records.append(
                    _record(
                        identifier=f"PL1:{'AA' if family == 'amino_acid' else 'DIPEPTIDE_ANALOGUE'}:{definition.three_letter}:{variant}",
                        family=family,
                        definition=definition,
                        seed=seed,
                        variant=variant,
                        n_terminus=n_terminus,
                        c_terminus=c_terminus,
                        terminal_model=terminal_model,
                        rotamer=rotamer,
                        backbone_conformation="I/II" if family == "amino_acid" else variant,
                    )
                )
    records.sort(key=lambda item: str(item["identifier"]))
    payload = {
        "schema": SCHEMA,
        "status": "SEEDS_READY_QM_OPTIMIZATION_REQUIRED",
        "library": "LCB26",
        "scope": {
            "amino_acids": 40,
            "capped_dipeptide_analogues": 20,
            "total_models": len(records),
            "amino_acid_conformations": ["I", "II"],
            "capped_dipeptide_analogue_conformations": ["C5"],
            "optional_capped_dipeptide_analogue_conformations": ["C7"],
            "backbone": "C5_ALL_TRANS",
        },
        "geometry_contract": {
            "seed_status": "INITIAL_STRUCTURE_ONLY",
            "promotion": "GDV_PL1_OPTIMIZATION_MUST_CONVERGE",
            "optimization": PL1_OPTIMIZATION,
            "sidechain_hbond_policy": "MINIMUM_INTRAMOLECULAR_HBOND",
        },
        "population_contract": {
            "promotion": "RUN_ONLY_ON_CONVERGED_PL1_GEOMETRY",
            "calculation": PL1_POPULATION,
            "raw_values_preserved": True,
        },
        "records": records,
    }
    manifest = target / "pl1-population-campaign.json"
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return payload


def _record(*, identifier, family, definition, seed, variant, n_terminus, c_terminus, terminal_model, rotamer, backbone_conformation):
    return {
        "identifier": identifier,
        "family": family,
        "one_letter": definition.one_letter,
        "three_letter": definition.three_letter,
        "name": definition.name,
        "seed_geometry": seed,
        "seed_geometry_level": "INITIAL_STRUCTURE",
        "conformation_variant": variant,
        "backbone_conformation": backbone_conformation,
        "n_terminus": n_terminus,
        "c_terminus": c_terminus,
        "terminal_model": terminal_model,
        "sidechain_hbond_policy": "MINIMUM_INTRAMOLECULAR_HBOND",
        "sidechain_rotamer": rotamer,
        "qm_geometry_output": None,
        "population_output": None,
        "promotion_status": "WAITING_FOR_GDV_PL1_OPTIMIZATION",
    }


def _write_rotamer_variants(source: str, model_dir: Path, prefix: str, *, labels):
    geometry = read_xyz(source)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _, graph, _, _, _ = build_topology_objects(geometry.coordinates_angstrom, numbers)
    bonds = tuple((int(bond[0]), int(bond[1])) for bond in graph.bonds)
    adjacency = {index: set() for index in range(len(numbers))}
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    movable = _choose_movable_component(adjacency, numbers)
    axis = _choose_axis(adjacency, numbers, movable)
    candidates = []
    for angle in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
        coords = np.asarray(geometry.coordinates_angstrom, dtype=float).copy()
        _rotate_component(coords, movable, axis, math.radians(angle))
        contacts = perceive_hydrogen_bonds(numbers, coords, bonds)
        intramolecular = tuple(item for item in contacts if item.intramolecular)
        candidates.append((len(intramolecular), -sum(item.coordination_weight for item in intramolecular), angle, coords, intramolecular))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = [candidates[0]]
    if len(labels) > 1:
        chosen.append(min(candidates[1:], key=lambda item: (abs(((item[2] - chosen[0][2] + 180.0) % 360.0) - 180.0), item[0], item[1])))
    result = []
    for variant, item in zip(labels, chosen, strict=True):
        _, _, angle, coords, contacts = item
        path = model_dir / f"{prefix}-{variant}-initial-seed.xyz"
        write_xyz(path, geometry.atoms, coords, comment=f"MATRIX LCB26 {variant}; sidechain rotamer {angle:g} degrees")
        result.append((variant, str(path), {"rotation_degrees": angle, "hbond_count": len(contacts), "hbond_strength": sum(item.coordination_weight for item in contacts), "movable_atom_count": len(movable), "axis": axis}))
    return result


def _choose_movable_component(adjacency, numbers):
    heavy = [i for i, z in enumerate(numbers) if z > 1]
    root = max(heavy, key=lambda i: len(adjacency[i]), default=0)
    neighbor = next((j for j in adjacency[root] if numbers[j] > 1), None)
    if neighbor is None:
        neighbor = next(iter(adjacency[root]), root)
    component = {neighbor}
    stack = [neighbor]
    while stack:
        current = stack.pop()
        for nxt in adjacency[current]:
            if nxt != root and nxt not in component:
                component.add(nxt)
                stack.append(nxt)
    return tuple(sorted(component))


def _choose_axis(adjacency, numbers, movable):
    moving = set(movable)
    anchor = next((i for i in range(len(numbers)) if any(j in moving for j in adjacency[i]) and i not in moving), 0)
    moving_anchor = next(j for j in adjacency[anchor] if j in moving)
    return (anchor, moving_anchor)


def _rotate_component(coords, component, axis, angle):
    origin = coords[axis[0]].copy()
    vector = coords[axis[1]] - origin
    norm = np.linalg.norm(vector)
    if norm < 1.0e-12:
        return
    unit = vector / norm
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for index in component:
        relative = coords[index] - origin
        coords[index] = (relative * cos_a + np.cross(unit, relative) * sin_a + unit * np.dot(unit, relative) * (1.0 - cos_a)) + origin


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lcb26-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = prepare_campaign(args.lcb26_root, args.output)
    print(json.dumps({"schema": payload["schema"], "scope": payload["scope"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
