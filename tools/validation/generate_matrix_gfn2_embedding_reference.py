#!/usr/bin/env python3
"""Freeze an xTB hard-point-charge electrostatic-embedding reference."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


ATOMS = ("O", "H", "H")
COORDINATES_ANGSTROM = np.asarray(
    ((0.02, -0.03, 0.01), (0.91, 0.08, 0.42), (-0.69, -0.12, 0.62))
)
POINT_CHARGES = np.asarray((0.35, -0.25))
POINT_COORDINATES_ANGSTROM = np.asarray(((2.4, -0.7, 0.5), (-2.1, 0.8, -0.4)))
BOHR_TO_ANGSTROM = 0.529177210903


def generate() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="matrix-gfn2-embedding-") as temporary:
        directory = Path(temporary)
        lines = ["3", "point-charge embedding"]
        lines.extend(
            f"{atom} {xyz[0]:.16g} {xyz[1]:.16g} {xyz[2]:.16g}"
            for atom, xyz in zip(ATOMS, COORDINATES_ANGSTROM, strict=True)
        )
        (directory / "input.xyz").write_text("\n".join(lines) + "\n")
        point_coordinates_bohr = POINT_COORDINATES_ANGSTROM / BOHR_TO_ANGSTROM
        point_lines = [str(len(POINT_CHARGES))]
        point_lines.extend(
            f"{charge:.16g} {xyz[0]:.16g} {xyz[1]:.16g} {xyz[2]:.16g} 99"
            for charge, xyz in zip(
                POINT_CHARGES, point_coordinates_bohr, strict=True
            )
        )
        (directory / "charges.pc").write_text("\n".join(point_lines) + "\n")
        (directory / "xtb.inp").write_text(
            "$embedding\n input=charges.pc\n$end\n", encoding="utf-8"
        )
        environment = os.environ.copy()
        environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        completed = subprocess.run(
            [
                "xtb", "input.xyz", "--gfn", "2", "--grad", "--acc", "0.01",
                "--iterations", "250", "--etemp", "300.0", "--norestart",
                "--input", "xtb.inp",
            ],
            cwd=directory,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or "normal termination of xtb" not in completed.stdout:
            raise RuntimeError(completed.stdout[-4000:])
        lines = (directory / "input.engrad").read_text().splitlines()
        energy_marker = lines.index("# The current total energy in Eh")
        gradient_marker = lines.index("# The current gradient in Eh/bohr")
        energy = float(lines[energy_marker + 2])
        gradient = np.asarray(
            [float(value) for value in lines[gradient_marker + 2 : gradient_marker + 11]]
        ).reshape(3, 3)
        point_gradient = np.loadtxt(directory / "pcgrad", ndmin=2)
        version_match = re.search(r"\* xtb version ([^\n]+)", completed.stdout)
        version = "unknown" if version_match is None else version_match.group(1).strip()
    payload: dict[str, object] = {
        "schema": "matrix.gfn2.xtb-point-charge-reference.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oracle": {
            "name": "xTB executable",
            "version": version,
            "method": "GFN2-xTB",
            "point_charge_hardness": 99,
            "accuracy": 0.01,
            "electronic_temperature_kelvin": 300.0,
        },
        "case": {
            "atoms": ATOMS,
            "coordinates_angstrom": COORDINATES_ANGSTROM.tolist(),
            "point_charges_electron": POINT_CHARGES.tolist(),
            "point_charge_coordinates_angstrom": POINT_COORDINATES_ANGSTROM.tolist(),
            "energy_hartree": energy,
            "gradient_hartree_per_bohr": gradient.tolist(),
            "point_charge_gradient_hartree_per_bohr": point_gradient.tolist(),
        },
        "acceptance": {
            "energy_absolute_hartree": 2.0e-6,
            "qm_gradient_max_absolute_hartree_per_bohr": 2.0e-6,
            "point_gradient_max_absolute_hartree_per_bohr": 2.0e-6,
            "total_translation_gradient_hartree_per_bohr": 2.0e-9,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
