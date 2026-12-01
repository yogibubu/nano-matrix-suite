#!/usr/bin/env python3
"""Freeze xTB optimization trajectories and harmonic Hessians."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from generate_matrix_gfn2_reference import CASES, ReferenceCase


CASE_NAMES = ("h2_stretched", "water_distorted", "ammonia", "formaldehyde")
MASSES_AMU = {
    "H": 1.00794,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
}


def _write_xyz(path: Path, case: ReferenceCase) -> None:
    lines = [str(len(case.atoms)), case.case_id]
    lines.extend(
        f"{atom} {xyz[0]:.16g} {xyz[1]:.16g} {xyz[2]:.16g}"
        for atom, xyz in zip(case.atoms, case.coordinates_angstrom, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(command: list[str], directory: Path) -> str:
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    completed = subprocess.run(
        command,
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or "normal termination of xtb" not in completed.stdout:
        raise RuntimeError(f"xTB workflow failed:\n{completed.stdout[-4000:]}")
    return completed.stdout


def _xyz_frames(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    frames = []
    cursor = 0
    while cursor < len(lines):
        natoms = int(lines[cursor])
        comment = lines[cursor + 1]
        energy = re.search(r"energy:\s*([-+0-9.Ee]+)", comment)
        gradient = re.search(r"gnorm:\s*([-+0-9.Ee]+)", comment)
        coordinates = [
            [float(value) for value in line.split()[1:4]]
            for line in lines[cursor + 2 : cursor + 2 + natoms]
        ]
        frames.append(
            {
                "energy_hartree": float(energy.group(1)),
                "gradient_norm_hartree_per_bohr": float(gradient.group(1)),
                "coordinates_angstrom": coordinates,
            }
        )
        cursor += natoms + 2
    return frames


def _hessian(path: Path, dimension: int) -> list[list[float]]:
    tokens = path.read_text(encoding="utf-8").split()
    values = np.asarray([float(value) for value in tokens[1:]], dtype=float)
    return values.reshape(dimension, dimension).tolist()


def _frequencies(path: Path) -> list[float]:
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            try:
                values.append(float(fields[1]))
            except ValueError:
                values.append(float(fields[2]))
    return values


def generate() -> dict[str, object]:
    selected = {case.case_id: case for case in CASES if case.case_id in CASE_NAMES}
    records = []
    version = "unknown"
    for name in CASE_NAMES:
        case = selected[name]
        directory = Path(tempfile.mkdtemp(prefix="matrix-gfn2-workflow-"))
        try:
            _write_xyz(directory / "input.xyz", case)
            common = [
                "--gfn", "2", "--acc", "0.01", "--iterations", "250",
                "--etemp", "300.0", "--norestart", "--chrg", str(case.charge),
                "--uhf", str(case.multiplicity - 1),
            ]
            output = _run(["xtb", "input.xyz", "--opt", "tight", *common], directory)
            match = re.search(r"\* xtb version ([^\n]+)", output)
            if match is not None:
                version = match.group(1).strip()
            trajectory = _xyz_frames(directory / "xtbopt.log")
            _run(["xtb", "xtbopt.xyz", "--hess", *common], directory)
            dimension = 3 * len(case.atoms)
            records.append(
                {
                    "case_id": name,
                    "atoms": case.atoms,
                    "charge": case.charge,
                    "multiplicity": case.multiplicity,
                    "initial_coordinates_angstrom": case.coordinates_angstrom,
                    "optimization_trajectory": trajectory,
                    "optimized_coordinates_angstrom": trajectory[-1]["coordinates_angstrom"],
                    "optimized_energy_hartree": trajectory[-1]["energy_hartree"],
                    "masses_amu": [MASSES_AMU[atom] for atom in case.atoms],
                    "hessian_hartree_per_bohr2": _hessian(
                        directory / "hessian", dimension
                    ),
                    "frequencies_cm1": _frequencies(directory / "vibspectrum"),
                }
            )
        finally:
            shutil.rmtree(directory)
    payload: dict[str, object] = {
        "schema": "matrix.gfn2.xtb-workflow-reference.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oracle": {
            "name": "xTB executable",
            "version": version,
            "method": "GFN2-xTB",
            "optimizer": "ANCOPT tight",
            "accuracy": 0.01,
            "maximum_scf_iterations": 250,
            "electronic_temperature_kelvin": 300.0,
            "restart": False,
            "omp_threads": 1,
        },
        "acceptance": {
            "optimized_energy_absolute_hartree": 2.0e-6,
            "optimized_aligned_rmsd_angstrom": 2.0e-3,
            "optimized_gradient_max_hartree_per_bohr": 5.0e-4,
            "hessian_max_absolute_hartree_per_bohr2": 1.0e-4,
            "frequency_max_absolute_cm1": 1.0,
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
    payload = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
