#!/usr/bin/env python3
"""Validate ring domains and global reduction on general ring topologies."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import (  # noqa: E402
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_topology_automorphism_orbits,
    topology_snapshot_from_xyzin,
    write_validation_section,
    write_xyz,
)
from matrix_link.smiles import smiles_to_geometry  # noqa: E402
from matrix_smith import build_gic_b_matrix, write_gicforge_build_sections  # noqa: E402
from matrix_switch import STRICT_SWITCH  # noqa: E402


HERE = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures" / "test_molecules" / "molecules"
SYSTEMS = {
    "monocycle_5": {"kind": "smiles", "source": "C1CCCC1", "rings": 1, "class": "monocycle"},
    "monocycle_6": {"kind": "smiles", "source": "C1CCCCC1", "rings": 1, "class": "monocycle"},
    "azulene": {"kind": "fixture", "source": "azulene.inp", "rings": 2, "class": "fused"},
    "decalin": {"kind": "smiles", "source": "C1CCC2CCCCC2C1", "rings": 2, "class": "fused"},
    "spiro_4_5_decane": {
        "kind": "smiles",
        "source": "C1CCC2(C1)CCCCC2",
        "rings": 2,
        "class": "spiro",
    },
    "norbornane": {"kind": "fixture", "source": "norbornane.inp", "rings": 2, "class": "bridged"},
    "cubane": {"kind": "fixture", "source": "cubane.inp", "rings": 5, "class": "cage"},
}
MODELS = ("triangular_flap", "charm", "local_out_of_plane")


def _source(name: str, spec: dict[str, object], directory: Path) -> Path:
    if spec["kind"] == "fixture":
        return FIXTURES / str(spec["source"])
    geometry = smiles_to_geometry(
        str(spec["source"]),
        title=name,
        random_seed=20260722,
        fallback_policy=STRICT_SWITCH,
    )
    path = directory / f"{name}.xyz"
    return write_xyz(
        path,
        geometry.atoms,
        geometry.coordinates_angstrom,
        comment=f"{name}; MATRIX SWITCH strict seed; {spec['source']}",
    )


def _shared_incidence(rings) -> tuple[int, int, int]:
    intersections = [
        len(set(left["atoms"]).intersection(right["atoms"]))
        for left_index, left in enumerate(rings)
        for right in rings[left_index + 1 :]
    ]
    counts: dict[int, int] = {}
    for ring in rings:
        for atom in ring["atoms"]:
            counts[int(atom)] = counts.get(int(atom), 0) + 1
    return (
        max(intersections, default=0),
        sum(value > 1 for value in counts.values()),
        max(counts.values(), default=0),
    )


def _run_system(name: str, spec: dict[str, object], output: Path) -> list[dict[str, object]]:
    source = _source(name, spec, output / "sources")
    base = output / "contracts" / f"{name}.xyzin"
    base.parent.mkdir(parents=True, exist_ok=True)
    preprocess_to_enriched_xyz(source, base)
    write_validation_section(base)
    snapshot = topology_snapshot_from_xyzin(base)
    rings = tuple(snapshot["rings"])
    maximum_intersection, shared_atom_count, maximum_incidence = _shared_incidence(rings)
    automorphisms = read_topology_automorphism_orbits(base)
    ring_automorphism_domains = sum(orbit.kind == "RING" for orbit in automorphisms)
    system_automorphism_domains = sum(orbit.kind == "RING_SYSTEM" for orbit in automorphisms)
    records = []
    for model in MODELS:
        contract = output / "contracts" / f"{name}_{model}.xyzin"
        shutil.copyfile(base, contract)
        definition = write_gicforge_build_sections(
            contract,
            symmetrize=False,
            ring_puckering_model=model,
        )
        coordinates = read_enriched_xyz(contract).coordinates_angstrom
        ring_indices = [
            index
            for index, coordinate in enumerate(definition.gics)
            if coordinate.family == "RING_PUCKER_COMPONENT"
        ]
        full_b = np.asarray(
            build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
            dtype=float,
        )
        ring_b = full_b[ring_indices]
        ring_rank = int(np.linalg.matrix_rank(ring_b, tol=1.0e-9)) if len(ring_b) else 0
        normalized = (
            ring_b / np.linalg.norm(ring_b, axis=1)[:, None] if len(ring_b) else ring_b
        )
        gram = normalized @ normalized.T if len(ring_b) else np.zeros((0, 0))
        duplicate_pairs = int(
            np.sum(np.triu(np.abs(gram) > 1.0 - 1.0e-10, k=1))
        )
        passed = (
            len(rings) == int(spec["rings"])
            and definition.rank == definition.target_rank
            and ring_rank == len(ring_indices)
            and duplicate_pairs == 0
            and ring_automorphism_domains == len(rings)
            and system_automorphism_domains >= 1
        )
        records.append(
            {
                "system": name,
                "topology_class": spec["class"],
                "model": model,
                "atom_count": len(coordinates),
                "ring_count": len(rings),
                "ring_sizes": ",".join(str(ring["size"]) for ring in rings),
                "maximum_pair_intersection": maximum_intersection,
                "shared_atom_count": shared_atom_count,
                "maximum_ring_incidence": maximum_incidence,
                "ring_automorphism_domains": ring_automorphism_domains,
                "system_automorphism_domains": system_automorphism_domains,
                "definition_rank": definition.rank,
                "target_rank": definition.target_rank,
                "ring_row_count": len(ring_indices),
                "ring_row_rank": ring_rank,
                "duplicate_ring_row_pairs": duplicate_pairs,
                "passed": passed,
            }
        )
    return records


def main() -> int:
    output = HERE / "results" / "topology"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, spec in SYSTEMS.items():
        system_records = _run_system(name, spec, output)
        records.extend(system_records)
        print(
            f"{name}: "
            + ", ".join(
                f"{record['model']}={'PASS' if record['passed'] else 'FAIL'}"
                for record in system_records
            ),
            flush=True,
        )
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)
    failed = [record for record in records if not record["passed"]]
    summary = {
        "schema": "matrix.smith.ring_topology_validation.v1",
        "case_count": len(records),
        "passed_count": len(records) - len(failed),
        "failed": failed,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
