#!/usr/bin/env python3
"""Generate and validate deterministic SWITCH-primary LCB26 seeds."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from matrix_chem import read_xyz
from matrix_oracle.peptides import amino_acid_definitions, build_peptide
from matrix_switch import STRICT_SWITCH, parse_smiles, resolve_switch_backend_policy


SCHEMA = "matrix.lcb26.switch_seed_validation.v2"


@dataclass
class SeedResult:
    identifier: str
    family: str
    residue: str
    conformer: str
    smiles: str | None = None
    geometry: str | None = None
    status: str = "BLOCKED"
    checks: dict[str, Any] | None = None
    errors: list[str] | None = None


def validate_seed(
    *,
    root: Path,
    output: Path,
    family: str,
    residue: str,
    conformer: str,
    one_letter: str,
    n_terminus: str,
    c_terminus: str,
    seed_conformation: str,
    terminal_oh_conformation: str | None = None,
) -> SeedResult:
    """Build the same seed twice and enforce the strict SWITCH contract."""

    resolve_switch_backend_policy(STRICT_SWITCH)
    identifier = f"{family}:{residue}:{conformer}"
    result = SeedResult(identifier, family, residue, conformer, checks={}, errors=[])
    try:
        seed_path = output / family / residue / conformer / "switch-l0.xyz"
        first_build = build_peptide(
            one_letter,
            seed_path,
            lcb26_root=root,
            n_terminus=n_terminus,
            c_terminus=c_terminus,
            conformation=seed_conformation,
            terminal_oh_conformation=terminal_oh_conformation,
        )
        first = read_xyz(seed_path)
        with tempfile.TemporaryDirectory(prefix="matrix-lcb26-switch-repeat-") as scratch:
            repeat_path = Path(scratch) / "repeat.xyz"
            second_build = build_peptide(
                one_letter,
                repeat_path,
                lcb26_root=root,
                n_terminus=n_terminus,
                c_terminus=c_terminus,
                conformation=seed_conformation,
                terminal_oh_conformation=terminal_oh_conformation,
            )
            second = read_xyz(repeat_path)
        graph = parse_smiles(first_build.smiles)
        result.smiles = first_build.smiles
        result.geometry = str(seed_path)
        result.checks = _validate_reproducibility(
            graph,
            first,
            second,
            repeated_smiles=second_build.smiles,
        )
        if all(bool(value) for value in result.checks.values()):
            result.status = "PASS"
        else:
            result.errors.append("one or more strict SWITCH seed invariants failed")
    except Exception as exc:  # record every blocked scientific case, do not hide it
        result.errors.append(f"{type(exc).__name__}: {exc}")
    return result


def _validate_reproducibility(
    graph,
    first,
    second,
    *,
    repeated_smiles: str,
) -> dict[str, Any]:
    first_bonds = _bond_lengths(graph, first.coordinates_angstrom)
    valid_bond_lengths = bool(
        first_bonds and min(first_bonds) > 0.65 and max(first_bonds) < 3.0
    )
    return {
        "strict_switch_policy": resolve_switch_backend_policy(STRICT_SWITCH) == STRICT_SWITCH,
        "same_smiles": graph.source_smiles == repeated_smiles,
        "same_atom_order": tuple(first.atoms) == tuple(second.atoms),
        "bitwise_reproducible_coordinates": bool(
            np.array_equal(first.coordinates_angstrom, second.coordinates_angstrom)
        ),
        "finite_coordinates": bool(np.all(np.isfinite(first.coordinates_angstrom))),
        "valid_switch_bond_lengths": valid_bond_lengths,
        "geometry_covers_switch_graph": len(first.atoms) >= graph.natoms,
        "atom_count": len(first.atoms),
        "switch_graph_atom_count": graph.natoms,
        "switch_bond_rms_angstrom": _rms(first_bonds),
    }


def _bond_lengths(graph, coordinates) -> list[float]:
    return [
        float(np.linalg.norm(coordinates[bond.left] - coordinates[bond.right]))
        for bond in graph.bonds
    ]


def _rms(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lcb26-root", type=Path, default=Path("data/lcb26"))
    parser.add_argument("--output", type=Path, default=Path("data/lcb26/switch_seeds"))
    parser.add_argument("--include-c7", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results: list[SeedResult] = []
    for definition in amino_acid_definitions(args.lcb26_root):
        for conformer in ("I", "II"):
            results.append(validate_seed(
                root=args.lcb26_root, output=args.output, family="amino_acid",
                residue=definition.three_letter, conformer=conformer,
                one_letter=definition.one_letter, n_terminus="amine",
                c_terminus="carboxylic_acid", seed_conformation="C5",
                terminal_oh_conformation="syn" if conformer == "I" else "anti",
            ))
        for conformer in ("C5",) + (("C7",) if args.include_c7 else ()):
            results.append(validate_seed(
                root=args.lcb26_root, output=args.output, family="aminoacidic_residue",
                residue=definition.three_letter, conformer=conformer,
                one_letter=definition.one_letter, n_terminus="formyl",
                c_terminus="amide", seed_conformation=conformer,
            ))
    payload = {
        "schema": SCHEMA,
        "backend_policy": STRICT_SWITCH,
        "status": "PASS" if all(item.status == "PASS" for item in results) else "BLOCKED",
        "counts": {
            "total": len(results),
            "pass": sum(item.status == "PASS" for item in results),
            "blocked": sum(item.status != "PASS" for item in results),
        },
        "records": [asdict(item) for item in results],
    }
    target = args.output / "manifest.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(target), **payload["counts"], "status": payload["status"]}, indent=2))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
