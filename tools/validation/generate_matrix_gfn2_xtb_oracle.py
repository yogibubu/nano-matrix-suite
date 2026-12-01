#!/usr/bin/env python3
"""Generate a provenance-bearing GFN2 reference corpus with the xTB executable.

The xTB analytic gradient is retained as diagnostic evidence, but the reference
gradient is the central finite difference of xTB's own tightly converged energy.
This prevents a known legacy gradient inconsistency from being promoted to a
requirement for the independent MATRIX implementation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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


XTB_ACCURACY = 0.01
XTB_MAX_ITERATIONS = 250
TEMPERATURE_KELVIN = 300.0
FINITE_DIFFERENCE_STEP_BOHR = 2.0e-4
BOHR_TO_ANGSTROM = 0.529177210903


def _write_xyz(path: Path, case: ReferenceCase, coordinates: np.ndarray) -> None:
    lines = [str(len(case.atoms)), case.case_id]
    lines.extend(
        f"{atom} {xyz[0]:.16g} {xyz[1]:.16g} {xyz[2]:.16g}"
        for atom, xyz in zip(case.atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _command(case: ReferenceCase, *, gradient: bool) -> list[str]:
    return [
        "xtb",
        "input.xyz",
        "--gfn",
        "2",
        "--grad" if gradient else "--sp",
        "--pop",
        "--wbo",
        "--acc",
        str(XTB_ACCURACY),
        "--iterations",
        str(XTB_MAX_ITERATIONS),
        "--etemp",
        str(TEMPERATURE_KELVIN),
        "--norestart",
        "--chrg",
        str(case.charge),
        "--uhf",
        str(case.multiplicity - 1),
    ]


def _execute(
    case: ReferenceCase, coordinates: np.ndarray, *, gradient: bool
) -> tuple[Path, str]:
    directory = Path(tempfile.mkdtemp(prefix="matrix-gfn2-xtb-"))
    _write_xyz(directory / "input.xyz", case, coordinates)
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    completed = subprocess.run(
        _command(case, gradient=gradient),
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or "normal termination of xtb" not in completed.stdout:
        shutil.rmtree(directory)
        raise RuntimeError(
            f"xTB failed for {case.case_id}:\n{completed.stdout[-4000:]}"
        )
    return directory, completed.stdout


def _energy_from_output(output: str) -> float:
    match = re.search(r"TOTAL ENERGY\s+([-+0-9.Ee]+)\s+Eh", output)
    if match is None:
        raise RuntimeError("xTB output does not contain TOTAL ENERGY")
    return float(match.group(1))


def _analytic_result(
    case: ReferenceCase, coordinates: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    directory, output = _execute(case, coordinates, gradient=True)
    try:
        lines = (directory / "input.engrad").read_text(encoding="utf-8").splitlines()
        energy_marker = lines.index("# The current total energy in Eh")
        gradient_marker = lines.index("# The current gradient in Eh/bohr")
        energy = float(lines[energy_marker + 2])
        natoms = len(case.atoms)
        values = lines[gradient_marker + 2 : gradient_marker + 2 + 3 * natoms]
        gradient = np.asarray([float(value) for value in values]).reshape(natoms, 3)
        charges = np.loadtxt(directory / "charges", ndmin=1)
        bond_orders = np.zeros((natoms, natoms))
        bond_order_mask = np.zeros((natoms, natoms), dtype=bool)
        for line in (directory / "wbo").read_text(encoding="utf-8").splitlines():
            left, right, value = line.split()
            i, j = int(left) - 1, int(right) - 1
            bond_orders[i, j] = bond_orders[j, i] = float(value)
            bond_order_mask[i, j] = bond_order_mask[j, i] = True
        return energy, gradient, charges, bond_orders, bond_order_mask, output
    finally:
        shutil.rmtree(directory)


def _numerical_gradient(case: ReferenceCase, coordinates: np.ndarray) -> np.ndarray:
    gradient = np.zeros_like(coordinates)
    displacement = FINITE_DIFFERENCE_STEP_BOHR * BOHR_TO_ANGSTROM
    for atom in range(len(case.atoms)):
        for axis in range(3):
            positive = coordinates.copy()
            negative = coordinates.copy()
            positive[atom, axis] += displacement
            negative[atom, axis] -= displacement
            positive_directory, positive_output = _execute(case, positive, gradient=False)
            negative_directory, negative_output = _execute(case, negative, gradient=False)
            try:
                gradient[atom, axis] = (
                    _energy_from_output(positive_output)
                    - _energy_from_output(negative_output)
                ) / (2.0 * FINITE_DIFFERENCE_STEP_BOHR)
            finally:
                shutil.rmtree(positive_directory)
                shutil.rmtree(negative_directory)
    return gradient


def _xtb_version(output: str) -> str:
    match = re.search(r"\* xtb version ([^\n]+)", output)
    return "unknown" if match is None else match.group(1).strip()


def generate() -> dict[str, object]:
    records: list[dict[str, object]] = []
    version = "unknown"
    for case in CASES:
        coordinates = np.asarray(case.coordinates_angstrom, dtype=float)
        energy, analytic, charges, bond_orders, mask, output = _analytic_result(
            case, coordinates
        )
        numerical = _numerical_gradient(case, coordinates)
        version = _xtb_version(output)
        records.append(
            {
                **asdict(case),
                "energy_hartree": energy,
                "gradient_hartree_per_bohr": numerical.tolist(),
                "xtb_analytic_gradient_hartree_per_bohr": analytic.tolist(),
                "xtb_gradient_self_consistency_max_hartree_per_bohr": float(
                    np.max(np.abs(analytic - numerical))
                ),
                "charges_electron": charges.tolist(),
                "bond_orders": bond_orders.tolist(),
                "bond_order_reported_mask": mask.tolist(),
            }
        )
    payload: dict[str, object] = {
        "schema": "matrix.gfn2.xtb-oracle-corpus.v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oracle": {
            "name": "xTB executable",
            "version": version,
            "method": "GFN2-xTB",
            "runtime_only": True,
            "restart": False,
            "omp_threads": 1,
            "accuracy": XTB_ACCURACY,
            "maximum_scf_iterations": XTB_MAX_ITERATIONS,
            "electronic_temperature_kelvin": TEMPERATURE_KELVIN,
            "reported_scf_energy_convergence_hartree": 1.0e-8,
            "reported_wavefunction_convergence_electron": 1.0e-6,
        },
        "reference_policy": {
            "gradient": "central finite difference of the converged xTB total energy",
            "finite_difference_step_bohr": FINITE_DIFFERENCE_STEP_BOHR,
            "xtb_analytic_gradient": "diagnostic only",
            "bond_orders": "compare only atom pairs explicitly emitted by xTB wbo",
        },
        "units": {
            "coordinates": "angstrom",
            "energy": "hartree",
            "gradient": "hartree/bohr",
            "charges": "electron",
        },
        "acceptance": {
            "energy_absolute_hartree": 1.0e-7,
            "gradient_max_absolute_hartree_per_bohr": 2.0e-6,
            "charge_max_absolute_electron": 2.0e-5,
            "bond_order_max_absolute": 2.0e-4,
        },
        "acceptance_rationale": {
            "energy": "sub-microhartree model parity",
            "gradient": "approximately 1e-4 eV/angstrom force parity",
            "charges": "stable population-analysis parity without last-digit coupling",
            "bond_orders": "stable reported-pair parity without sparse-output ambiguity",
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
