#!/usr/bin/env python3
"""Matched resident MATRIX-GFN2/TBLite benchmark owned by KEYMAKER."""

from __future__ import annotations

import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np


BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
XTB_ENERGY = re.compile(r"\bTOTAL\s+ENERGY\s+([-+0-9.EeDd]+)\s+Eh\b", re.I)


def water_chain(natoms: int) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    if natoms % 3:
        raise ValueError("water-chain sizes must be divisible by three")
    atoms: list[str] = []
    numbers: list[int] = []
    coordinates: list[np.ndarray] = []
    for index in range(natoms // 3):
        origin = np.asarray((4.0 * index, 0.0, 0.0))
        atoms.extend(("O", "H", "H"))
        numbers.extend((8, 1, 1))
        coordinates.extend(
            (
                origin,
                origin + (0.9572, 0.0, 0.0),
                origin + (-0.239987, 0.927297, 0.0),
            )
        )
    return tuple(atoms), np.asarray(numbers, dtype=np.int32), np.asarray(coordinates)


def displaced(coordinates: np.ndarray, sample: int) -> np.ndarray:
    result = coordinates.copy()
    result[:, 2] += (sample + 1) * 1.0e-5 * np.sin(np.arange(len(result)))
    return result


def matrix_records(
    sizes: tuple[int, ...], repeats: int, density_solver: str = "auto"
) -> list[dict[str, object]]:
    from matrix_gfn2.interface import Calculator

    records = []
    for natoms in sizes:
        _atoms, numbers, coordinates = water_chain(natoms)
        calculator = Calculator(
            "GFN2-xTB", numbers, coordinates * BOHR_PER_ANGSTROM,
            density_solver=density_solver,
        )
        calculator.set("verbosity", 0)
        calculator.set("accuracy", 1.0)
        calculator.set("bond-orders", False)
        result = calculator.singlepoint()
        timings = []
        phase_samples: dict[str, list[float]] = {
            "model_seconds": [],
            "initial_solver_seconds": [],
            "iscf_seconds": [],
            "post_scf_seconds": [],
            "gradient_seconds": [],
            "analysis_seconds": [],
        }
        iteration_samples: list[int] = []
        result = None
        for sample in range(repeats):
            point = displaced(coordinates, sample)
            started = perf_counter_ns()
            calculator.update(positions=point * BOHR_PER_ANGSTROM)
            result = calculator.singlepoint(result)
            energy = float(result.get("energy"))
            gradient = np.asarray(result.get("gradient"), dtype=float)
            timings.append((perf_counter_ns() - started) * 1.0e-9)
            native_result = result._result
            telemetry = native_result.telemetry
            if telemetry is not None:
                phase_samples["model_seconds"].append(telemetry.model_wall_seconds)
                phase_samples["initial_solver_seconds"].append(
                    telemetry.initial_solver_wall_seconds
                )
                phase_samples["iscf_seconds"].append(telemetry.iscf_wall_seconds)
                phase_samples["post_scf_seconds"].append(
                    telemetry.post_scf_wall_seconds
                )
                phase_samples["gradient_seconds"].append(
                    telemetry.gradient_wall_seconds
                )
                phase_samples["analysis_seconds"].append(
                    telemetry.analysis_wall_seconds
                )
            iteration_samples.append(int(native_result.iterations))
            if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
                raise RuntimeError("MATRIX-GFN2 returned an invalid analytic gradient")
        assert result is not None
        median = statistics.median(timings)
        records.append(
            {
                "atoms": natoms,
                "median_seconds": median,
                "mad_seconds": statistics.median(abs(value - median) for value in timings),
                "samples_seconds": timings,
                "energy_hartree": energy,
                "gradient_inf_hartree_per_bohr": float(np.max(np.abs(gradient))),
                "gradient_hartree_per_bohr": gradient.tolist(),
                "scf_iterations": int(native_result.iterations),
                "scf_iteration_samples": iteration_samples,
                "phase_medians_seconds": {
                    name: (statistics.median(values) if values else None)
                    for name, values in phase_samples.items()
                },
                "density_solver": native_result.density_solver,
                "routing": getattr(
                    calculator._calculator, "_last_sparse_routing", None
                ),
                "last_scf_trace": getattr(
                    calculator._calculator, "_last_scf_trace", None
                ),
            }
        )
    return records


def tblite_records(sizes: tuple[int, ...], repeats: int) -> list[dict[str, object]]:
    from tblite.interface import Calculator

    records = []
    for natoms in sizes:
        _atoms, numbers, coordinates = water_chain(natoms)
        calculator = Calculator(
            "GFN2-xTB", numbers, coordinates * BOHR_PER_ANGSTROM
        )
        calculator.set("verbosity", 0)
        calculator.set("accuracy", 1.0)
        result = calculator.singlepoint()
        timings = []
        for sample in range(repeats):
            point = displaced(coordinates, sample)
            calculator.update(positions=point * BOHR_PER_ANGSTROM)
            started = perf_counter_ns()
            result = calculator.singlepoint(result)
            energy = float(result.get("energy"))
            gradient = np.asarray(result.get("gradient"), dtype=float)
            timings.append((perf_counter_ns() - started) * 1.0e-9)
            if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
                raise RuntimeError("TBLite returned an invalid analytic gradient")
        median = statistics.median(timings)
        records.append(
            {
                "atoms": natoms,
                "median_seconds": median,
                "mad_seconds": statistics.median(abs(value - median) for value in timings),
                "samples_seconds": timings,
                "energy_hartree": energy,
                "gradient_inf_hartree_per_bohr": float(np.max(np.abs(gradient))),
                "gradient_hartree_per_bohr": gradient.tolist(),
            }
        )
    return records


def native_xtb_point(
    executable: str, atoms: tuple[str, ...], coordinates: np.ndarray
) -> tuple[float, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="keymaker-native-xtb-timing-") as raw:
        workdir = Path(raw)
        xyz = workdir / "point.xyz"
        xyz.write_text(
            f"{len(atoms)}\nKEYMAKER matched native-xTB timing\n"
            + "".join(
                f"{atom} {point[0]:.15f} {point[1]:.15f} {point[2]:.15f}\n"
                for atom, point in zip(atoms, coordinates, strict=True)
            ),
            encoding="utf-8",
        )
        completed = subprocess.run(
            (executable, str(xyz), "--gfn", "2", "--grad", "--acc", "0.01"),
            cwd=workdir,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr[-2000:] or completed.stdout[-2000:])
        energies = XTB_ENERGY.findall(completed.stdout)
        if not energies:
            raise RuntimeError("native xTB returned no total energy")
        rows = []
        for line in (workdir / "gradient").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3:
                continue
            try:
                rows.append(
                    [float(value.replace("D", "E").replace("d", "e")) for value in fields]
                )
            except ValueError:
                continue
        gradient = np.asarray(rows[-len(atoms) :], dtype=float)
        return float(energies[-1].replace("D", "E").replace("d", "e")), gradient


def native_xtb_records(
    sizes: tuple[int, ...], repeats: int, executable: str
) -> list[dict[str, object]]:
    records = []
    for natoms in sizes:
        atoms, _numbers, coordinates = water_chain(natoms)
        native_xtb_point(executable, coordinates=coordinates, atoms=atoms)
        timings = []
        energy = 0.0
        gradient = np.empty_like(coordinates)
        for sample in range(repeats):
            point = displaced(coordinates, sample)
            started = perf_counter_ns()
            energy, gradient = native_xtb_point(executable, atoms, point)
            timings.append((perf_counter_ns() - started) * 1.0e-9)
        median = statistics.median(timings)
        records.append(
            {
                "atoms": natoms,
                "median_seconds": median,
                "mad_seconds": statistics.median(abs(value - median) for value in timings),
                "samples_seconds": timings,
                "energy_hartree": energy,
                "gradient_inf_hartree_per_bohr": float(np.max(np.abs(gradient))),
                "gradient_hartree_per_bohr": gradient.tolist(),
            }
        )
    return records


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    options = dict(request["options"])
    backend = str(options["backend"]).strip().casefold()
    repeats = int(options.get("repeats", 9))
    sizes = tuple(int(value) for value in options.get("sizes", (24, 48, 96, 192)))
    if repeats < 3:
        raise ValueError("at least three repetitions are required")
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("the matched benchmark requires one KEYMAKER-authorized thread")
    commit = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=Path(__file__).resolve().parents[2], text=True
    ).strip()
    source_diff = subprocess.check_output(
        ("git", "diff", "--binary"), cwd=Path(__file__).resolve().parents[2]
    )
    source_diff_sha256 = hashlib.sha256(source_diff).hexdigest()
    expected_commit = str(options["expected_commit"])
    if commit != expected_commit:
        raise RuntimeError(f"code snapshot changed: expected {expected_commit}, found {commit}")

    if backend == "matrix-gfn2":
        records = matrix_records(
            sizes, repeats, str(options.get("density_solver", "auto"))
        )
        software = {
            "matrix_commit": commit,
            "working_tree_diff_sha256": source_diff_sha256,
        }
    elif backend == "tblite":
        records = tblite_records(sizes, repeats)
        software = {"tblite": importlib.metadata.version("tblite")}
    elif backend == "native-xtb":
        executable = str(
            options.get("xtb_executable", "/opt/miniconda3/envs/xtb/bin/xtb")
        )
        records = native_xtb_records(sizes, repeats, executable)
        version = subprocess.run(
            (executable, "--version"), capture_output=True, text=True, check=True
        ).stdout
        software = {"native_xtb": version.strip(), "executable": executable}
    else:
        raise ValueError(f"unsupported benchmark backend: {backend}")

    payload = {
        "schema": "matrix.keymaker.matched_resident_gfn2.v1",
        "status": "complete",
        "backend": backend,
        "protocol": {
            "system": "fixed-density separated water chain",
            "method": "GFN2-xTB",
            "property": "energy+analytic-gradient",
            "resident_calculator": backend != "native-xtb",
            "electronic_restart": backend != "native-xtb",
            "complete_process_per_sample": backend == "native-xtb",
            "setup_timed": False,
            "warmup_timed": False,
            "threads": 1,
            "repeats": repeats,
            "sizes": sizes,
            "matrix_cm5": False,
            "matrix_bond_orders": False,
            "matrix_density_solver": (
                str(options.get("density_solver", "auto"))
                if backend == "matrix-gfn2" else None
            ),
            "tblite_accuracy": 1.0,
        },
        "software": software,
        "python": sys.version.split()[0],
        "records": records,
    }
    target = Path(str(request["expected_result"])).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_matched_resident.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
