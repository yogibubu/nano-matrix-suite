#!/usr/bin/env python3
"""Freeze black-box GFN2-xTB reference values for MATRIX-GFN2 development.

This generator is intentionally not imported by production code or tests.  It
uses the currently qualified TBLite runtime only as a disposable numerical
oracle and writes plain JSON fixtures.  The independent MATRIX implementation
must consume the fixtures, never this generator or the oracle package.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ReferenceCase:
    case_id: str
    purpose: tuple[str, ...]
    atoms: tuple[str, ...]
    coordinates_angstrom: tuple[tuple[float, float, float], ...]
    charge: int = 0
    multiplicity: int = 1


CASES = (
    ReferenceCase("h2_equilibrium", ("bond", "s-block"), ("H", "H"), ((0, 0, -0.37), (0, 0, 0.37))),
    ReferenceCase("h2_stretched", ("distorted", "scf"), ("H", "H"), ((0, 0, -1.25), (0, 0, 1.25))),
    ReferenceCase(
        "water_equilibrium",
        ("bent", "hydrogen-bond-donor", "oxygen"),
        ("O", "H", "H"),
        ((0, 0, 0), (0.758602, 0, 0.504284), (-0.758602, 0, 0.504284)),
    ),
    ReferenceCase(
        "water_distorted",
        ("distorted", "gradient"),
        ("O", "H", "H"),
        ((0.02, -0.03, 0.01), (0.91, 0.08, 0.42), (-0.69, -0.12, 0.62)),
    ),
    ReferenceCase(
        "ammonia",
        ("pyramidal", "nitrogen"),
        ("N", "H", "H", "H"),
        ((0, 0, 0.116), (0.94, 0, -0.271), (-0.47, 0.814, -0.271), (-0.47, -0.814, -0.271)),
    ),
    ReferenceCase(
        "methane",
        ("tetrahedral", "carbon"),
        ("C", "H", "H", "H", "H"),
        ((0, 0, 0), (0.629, 0.629, 0.629), (-0.629, -0.629, 0.629), (-0.629, 0.629, -0.629), (0.629, -0.629, -0.629)),
    ),
    ReferenceCase("carbon_monoxide", ("heteronuclear", "multiple-bond"), ("C", "O"), ((0, 0, -0.564), (0, 0, 0.564))),
    ReferenceCase("nitrogen", ("homonuclear", "multiple-bond"), ("N", "N"), ((0, 0, -0.549), (0, 0, 0.549))),
    ReferenceCase("hydrogen_fluoride", ("halogen", "polar"), ("H", "F"), ((0, 0, -0.4585), (0, 0, 0.4585))),
    ReferenceCase("lithium_hydride", ("ionic", "alkali"), ("Li", "H"), ((0, 0, -0.798), (0, 0, 0.798))),
    ReferenceCase("sodium_chloride", ("ionic", "third-row"), ("Na", "Cl"), ((0, 0, -1.18), (0, 0, 1.18))),
    ReferenceCase(
        "formaldehyde",
        ("carbonyl", "planar", "multipole"),
        ("C", "O", "H", "H"),
        ((0, 0, 0), (1.21, 0, 0), (-0.59, 0.935, 0), (-0.59, -0.935, 0)),
    ),
    ReferenceCase(
        "water_dimer",
        ("noncovalent", "hydrogen-bond", "dispersion"),
        ("O", "H", "H", "O", "H", "H"),
        ((-1.46, 0, 0), (-0.50, 0, 0), (-1.78, 0.90, 0), (1.46, 0, 0), (1.78, -0.90, 0), (1.78, 0.45, 0.78)),
    ),
    ReferenceCase(
        "ammonium",
        ("charged", "cation"),
        ("N", "H", "H", "H", "H"),
        ((0, 0, 0), (0.60, 0.60, 0.60), (-0.60, -0.60, 0.60), (-0.60, 0.60, -0.60), (0.60, -0.60, -0.60)),
        charge=1,
    ),
    ReferenceCase(
        "hydroxyl_radical",
        ("open-shell", "radical"),
        ("O", "H"),
        ((0, 0, -0.485), (0, 0, 0.485)),
        multiplicity=2,
    ),
    ReferenceCase(
        "silane",
        ("third-row", "hypervalence-basis"),
        ("Si", "H", "H", "H", "H"),
        ((0, 0, 0), (0.855, 0.855, 0.855), (-0.855, -0.855, 0.855), (-0.855, 0.855, -0.855), (0.855, -0.855, -0.855)),
    ),
    ReferenceCase("iodine", ("heavy-element", "dispersion"), ("I", "I"), ((0, 0, -1.333), (0, 0, 1.333))),
    ReferenceCase("iron_oxide", ("transition-metal", "open-shell"), ("Fe", "O"), ((0, 0, -0.81), (0, 0, 0.81)), multiplicity=5),
)


def _nested(values: np.ndarray) -> list:
    return np.asarray(values, dtype=float).tolist()


def generate(cases: Sequence[ReferenceCase]) -> dict[str, object]:
    import tblite
    from matrix_link.tblite_backend import TbliteSession

    records = []
    for case in cases:
        session = TbliteSession(
            case.atoms,
            charge=case.charge,
            multiplicity=case.multiplicity,
            population_analysis="initial",
        )
        result = session.evaluate(np.asarray(case.coordinates_angstrom, dtype=float))
        records.append(
            {
                **asdict(case),
                "energy_hartree": result.energy_hartree,
                "gradient_hartree_per_bohr": _nested(
                    result.gradient_hartree_per_bohr.reshape(-1, 3)
                ),
                "charges_electron": _nested(result.charges),
                "bond_orders": _nested(result.bond_orders),
            }
        )
    payload: dict[str, object] = {
        "schema": "matrix.gfn2.reference-corpus.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oracle": {
            "name": "qualified MATRIX TBLite build",
            "tblite_python_version": getattr(tblite, "__version__", "unknown"),
            "method": "GFN2-xTB",
            "solver": "dense",
            "runtime_only": True,
        },
        "units": {
            "coordinates": "angstrom",
            "energy": "hartree",
            "gradient": "hartree/bohr",
            "charges": "electron",
        },
        "acceptance": {
            "energy_absolute_hartree": 1.0e-10,
            "gradient_max_absolute_hartree_per_bohr": 1.0e-8,
            "charge_max_absolute_electron": 1.0e-8,
            "bond_order_max_absolute": 1.0e-7,
        },
        "cases": records,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = generate(CASES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
