#!/usr/bin/env python3
"""Prepare the four definitive MP2/cc-pVTZ stationary-point jobs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import read_xyz  # noqa: E402
from matrix_core import calculation_execution_directive  # noqa: E402
from matrix_gaussian import write_gaussian_point_input  # noqa: E402


HERE = Path(__file__).resolve().parent
LANDMARKS = ROOT / "benchmarks" / "smith" / "ring_paths" / "cyclohexane_frisch" / "landmarks"
INITIAL_HESSIAN = calculation_execution_directive(
    "gaussian.initial_hessian.owner_selected.v1"
).keyword


def main() -> None:
    protocol_path = HERE / "stationary_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output = HERE / "stationary_inputs"
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, specification in protocol["landmarks"].items():
        geometry_path = LANDMARKS / f"{name}.xyz"
        geometry = read_xyz(geometry_path)
        if specification["role"] == "minimum":
            optimization = "Opt=(MaxCycles=50)"
        else:
            optimization = f"Opt=(TS,{INITIAL_HESSIAN},MaxCycles=50)"
        symmetry = specification.get("symmetry", "Symmetry=Follow")
        route = (
            f"#p MP2/cc-pVTZ SCF=XQC {symmetry} "
            f"{optimization}"
        )
        job_dir = output / name
        target = job_dir / "gauin.gjf"
        write_gaussian_point_input(
            target,
            list(geometry.atoms),
            geometry.coordinates_angstrom,
            route=route,
            title=f"MATRIX ring stationary gate: {name}",
            charge=geometry.charge or 0,
            multiplicity=geometry.multiplicity or 1,
            link0=(f"%chk={name}.chk", "%mem=32GB", "%nprocshared=8"),
            ensure_force=False,
        )
        jobs.append(
            {
                "name": name,
                "role": specification["role"],
                "expected_imaginary_frequencies": specification[
                    "expected_imaginary_frequencies"
                ],
                "source": str(geometry_path.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                "input": str(target.relative_to(ROOT)),
                "input_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "matrix_input_adapter": "matrix_gaussian.write_gaussian_point_input",
            }
        )
    manifest = {
        "schema": "matrix.smith.ring-stationary-inputs.v1",
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "jobs": jobs,
    }
    (HERE / "stationary_input_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
