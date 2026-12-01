#!/usr/bin/env python3
"""Create the frozen four-point canonical MP2/cc-pVTZ ORCA gradient gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import read_xyz  # noqa: E402
from matrix_orca import write_orca_point_input  # noqa: E402


HERE = Path(__file__).resolve().parent
LANDMARKS = ROOT / "benchmarks" / "smith" / "ring_paths" / "cyclohexane_frisch" / "landmarks"
NAMES = ("chair_d3d", "half_chair_c2", "twist_boat_d2", "boat_c2v")


def main() -> None:
    input_dir = HERE / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "schema": "matrix.smith.ring-qm-inputs.v1",
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "jobs": [],
    }
    jobs = manifest["jobs"]
    assert isinstance(jobs, list)
    for name in NAMES:
        source = LANDMARKS / f"{name}.xyz"
        geometry = read_xyz(source)
        target = input_dir / f"{name}.inp"
        write_orca_point_input(
            target,
            list(geometry.atoms),
            geometry.coordinates_angstrom,
            route="MP2 cc-pVTZ VeryTightSCF EnGrad\n%pal nprocs 8 end\n%maxcore 6000",
            charge=geometry.charge or 0,
            multiplicity=geometry.multiplicity or 1,
        )
        jobs.append(
            {
                "name": name,
                "matrix_input_adapter": "matrix_orca.write_orca_point_input",
                "source": str(source.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "input": str(target.relative_to(ROOT)),
                "input_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    (HERE / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
