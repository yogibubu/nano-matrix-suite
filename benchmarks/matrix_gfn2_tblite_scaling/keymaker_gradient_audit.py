#!/usr/bin/env python3
"""Independent analytic-versus-energy finite-difference gradient audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


BOHR_TO_ANGSTROM = 0.529177210903
BOHR_PER_ANGSTROM = 1.0 / BOHR_TO_ANGSTROM
ENERGY = re.compile(r"\bTOTAL\s+ENERGY\s+([-+0-9.EeDd]+)\s+Eh\b", re.I)


def water_chain(natoms: int) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    atoms: list[str] = []
    numbers: list[int] = []
    coordinates: list[np.ndarray] = []
    for index in range(natoms // 3):
        origin = np.asarray((4.0 * index, 0.0, 0.0))
        atoms.extend(("O", "H", "H"))
        numbers.extend((8, 1, 1))
        coordinates.extend(
            (origin, origin + (0.9572, 0.0, 0.0), origin + (-0.239987, 0.927297, 0.0))
        )
    return tuple(atoms), np.asarray(numbers, dtype=np.int32), np.asarray(coordinates)


def matrix_point(
    atoms: tuple[str, ...], coordinates: np.ndarray, *, python_gradients: bool = False
) -> tuple[float, np.ndarray]:
    if python_gradients:
        import matrix_gfn2.gradients as gradient_module

        gradient_module._gfn2_native = None
    from matrix_gfn2 import GFN2Calculator

    result = GFN2Calculator(
        atoms,
        scf_energy_tolerance_hartree=1.0e-8,
        scf_wavefunction_tolerance_electron=1.0e-6,
    ).evaluate(coordinates, compute_cm5=False, compute_bond_orders=False)
    return float(result.energy_hartree), np.asarray(result.gradient_hartree_per_bohr)


def tblite_point(numbers: np.ndarray, coordinates: np.ndarray) -> tuple[float, np.ndarray]:
    from tblite.interface import Calculator

    calculator = Calculator("GFN2-xTB", numbers, coordinates * BOHR_PER_ANGSTROM)
    calculator.set("verbosity", 0)
    calculator.set("accuracy", 0.01)
    result = calculator.singlepoint()
    return float(result.get("energy")), np.asarray(result.get("gradient"), dtype=float)


def write_xyz(path: Path, atoms: tuple[str, ...], coordinates: np.ndarray) -> None:
    lines = [str(len(atoms)), "KEYMAKER native-xTB gradient audit"]
    lines.extend(
        f"{atom} {xyz[0]:.15f} {xyz[1]:.15f} {xyz[2]:.15f}"
        for atom, xyz in zip(atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def native_xtb_point(
    executable: str, atoms: tuple[str, ...], coordinates: np.ndarray, *, gradient: bool
) -> tuple[float, np.ndarray | None]:
    with tempfile.TemporaryDirectory(prefix="keymaker-xtb-audit-") as raw:
        workdir = Path(raw)
        xyz = workdir / "point.xyz"
        write_xyz(xyz, atoms, coordinates)
        command = [executable, str(xyz), "--gfn", "2", "--acc", "0.01"]
        command.append("--grad" if gradient else "--sp")
        completed = subprocess.run(
            command,
            cwd=workdir,
            text=True,
            capture_output=True,
            check=False,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr[-2000:] or completed.stdout[-2000:])
        matches = ENERGY.findall(completed.stdout)
        if not matches:
            raise RuntimeError("native xTB output contains no total energy")
        energy = float(matches[-1].replace("D", "E").replace("d", "e"))
        if not gradient:
            return energy, None
        rows = []
        for line in (workdir / "gradient").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3:
                continue
            try:
                rows.append([float(value.replace("D", "E").replace("d", "e")) for value in fields])
            except ValueError:
                continue
        return energy, np.asarray(rows[-len(atoms) :], dtype=float)


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    options = dict(request["options"])
    engine = str(options["engine"]).strip().casefold()
    natoms = int(options.get("atoms", 24))
    step_bohr = float(options.get("step_bohr", 2.0e-4))
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("gradient audit requires one KEYMAKER-authorized thread")
    atoms, numbers, coordinates = water_chain(natoms)
    executable = str(options.get("xtb_executable", "/opt/miniconda3/envs/xtb/bin/xtb"))

    if engine == "matrix-gfn2":
        point = lambda xyz, analytic: matrix_point(atoms, xyz)
    elif engine == "matrix-python-gradients":
        point = lambda xyz, analytic: matrix_point(atoms, xyz, python_gradients=True)
    elif engine == "tblite":
        point = lambda xyz, analytic: tblite_point(numbers, xyz)
    elif engine == "native-xtb":
        point = lambda xyz, analytic: native_xtb_point(executable, atoms, xyz, gradient=analytic)
    else:
        raise ValueError(f"unsupported engine: {engine}")

    energy, analytic = point(coordinates, True)
    if analytic is None or analytic.shape != coordinates.shape:
        raise RuntimeError(f"{engine} returned no complete analytic gradient")
    numerical = np.zeros_like(coordinates)
    step_angstrom = step_bohr * BOHR_TO_ANGSTROM
    for atom in range(natoms):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step_angstrom
            minus[atom, axis] -= step_angstrom
            plus_energy = point(plus, False)[0]
            minus_energy = point(minus, False)[0]
            numerical[atom, axis] = (plus_energy - minus_energy) / (2.0 * step_bohr)
    error = analytic - numerical
    maximum_index = np.unravel_index(np.argmax(np.abs(error)), error.shape)
    payload = {
        "schema": "matrix.keymaker.gfn2_gradient_audit.v1",
        "status": "complete",
        "engine": engine,
        "atoms": natoms,
        "finite_difference_step_bohr": step_bohr,
        "energy_hartree": energy,
        "analytic_gradient_hartree_per_bohr": analytic.tolist(),
        "numerical_gradient_hartree_per_bohr": numerical.tolist(),
        "maximum_absolute_error_hartree_per_bohr": float(np.max(np.abs(error))),
        "rms_error_hartree_per_bohr": float(np.sqrt(np.mean(error * error))),
        "maximum_error_index": [int(value) for value in maximum_index],
        "maximum_error_signed_hartree_per_bohr": float(error[maximum_index]),
    }
    target = Path(str(request["expected_result"])).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_gradient_audit.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
