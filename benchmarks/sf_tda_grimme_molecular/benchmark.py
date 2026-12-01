#!/usr/bin/env python3
"""Molecular MATRIX closed-shell sTDA versus Grimme std2 on one wfn.xtb."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import numpy as np

from matrix_gfn2 import GFN2Calculator, grimme_xtb_stda, write_wfn_xtb


TDA_DATA = re.compile(r"^\s*([0-9]+)\s+([-+0-9.EDed]+)\s+")


def read_alkane(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + count]]
    atoms = [record[0] for record in records]
    coordinates = [tuple(float(value) for value in record[1:4]) for record in records]
    return tuple(atoms), np.asarray(coordinates)


def parse_tda_energies(path: Path) -> np.ndarray:
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = TDA_DATA.match(line)
        if match:
            values.append(
                float(match.group(2).replace("D", "E").replace("d", "e"))
                / 27.211386245988
            )
    if not values:
        raise RuntimeError("Grimme std2 tda.dat contains no excited states")
    return np.asarray(values)


def std2_sample(executable: str, directory: Path) -> tuple[float, np.ndarray, int]:
    started = time.perf_counter_ns()
    process = subprocess.run(
        (executable, "-xtb", "-e", "20"),
        cwd=directory,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    elapsed = (time.perf_counter_ns() - started) * 1.0e-9
    if process.returncode and "sTDA done." not in process.stdout:
        raise RuntimeError(process.stdout[-2000:] + process.stderr[-2000:])
    return elapsed, parse_tda_energies(directory / "tda.dat"), int(process.returncode)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--std2", default="stda")
    parser.add_argument("--std2-source", type=Path)
    parser.add_argument("--chains", default="1,2,4,6,8,10,12")
    parser.add_argument("--roots", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    root = Path(__file__).resolve().parents[2]
    records: list[dict[str, object]] = []
    for carbons in tuple(int(value) for value in options.chains.split(",")):
        geometry = root / (
            f"benchmarks/matrix_gfn2_xtb_scaling/geometries/c{carbons}.xyz"
        )
        atoms, coordinates = read_alkane(geometry)
        calculator = GFN2Calculator(atoms, temperature_kelvin=0.0)
        ground = calculator.evaluate(
            coordinates, retain_orbitals=True, compute_bond_orders=False
        )
        state = ground.orbital_state
        if state is None:
            raise RuntimeError("MATRIX-GFN2 did not retain the orbital state")
        with tempfile.TemporaryDirectory(prefix="matrix-std2-molecular-") as raw:
            directory = Path(raw)
            write_wfn_xtb(directory / "wfn.xtb", state)
            std2_sample(options.std2, directory)
            grimme_xtb_stda(state, roots=options.roots, spectral_range_ev=20.0)
            std2_times: list[float] = []
            matrix_times: list[float] = []
            grimme_energies = None
            std2_return_codes: list[int] = []
            matrix_result = None
            for _ in range(options.repeats):
                elapsed, grimme_energies, return_code = std2_sample(
                    options.std2, directory
                )
                std2_times.append(elapsed)
                std2_return_codes.append(return_code)
                started = time.perf_counter_ns()
                matrix_result = grimme_xtb_stda(
                    state, roots=options.roots, spectral_range_ev=20.0
                )
                matrix_times.append((time.perf_counter_ns() - started) * 1.0e-9)
        assert grimme_energies is not None and matrix_result is not None
        if not matrix_result.solver_backend.startswith("native-"):
            raise RuntimeError("molecular benchmark requires the compiled sTDA backend")
        compared = min(
            options.roots,
            len(grimme_energies),
            len(matrix_result.excitation_energies_hartree),
        )
        delta = (
            matrix_result.excitation_energies_hartree[:compared]
            - grimme_energies[:compared]
        )
        record = {
            "system": f"n-C{carbons}H{2 * carbons + 2}",
            "atoms": len(atoms),
            "orbitals": state.nmo,
            "matrix_seconds": matrix_times,
            "grimme_std2_seconds": std2_times,
            "grimme_std2_return_codes": std2_return_codes,
            "matrix_median_seconds": statistics.median(matrix_times),
            "matrix_solver_backend": matrix_result.solver_backend,
            "matrix_operator_batches": matrix_result.operator_batches,
            "grimme_std2_median_seconds": statistics.median(std2_times),
            "matrix_excitation_hartree": matrix_result.excitation_energies_hartree[
                :compared
            ].tolist(),
            "grimme_excitation_hartree": grimme_energies[:compared].tolist(),
            "maximum_absolute_difference_hartree": float(
                np.max(np.abs(delta), initial=0.0)
            ),
        }
        records.append(record)
        print(
            f"{record['system']:12s} {len(atoms):3d} atoms {state.nmo:4d} MOs  "
            f"MATRIX={record['matrix_median_seconds']:.6f}s "
            f"std2={record['grimme_std2_median_seconds']:.6f}s "
            f"max|dE|={record['maximum_absolute_difference_hartree']:.3e} Eh",
            flush=True,
        )
    revision = None
    if options.std2_source is not None:
        revision = subprocess.run(
            ("git", "-C", str(options.std2_source), "rev-parse", "HEAD"),
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip() or None
    payload = {
        "schema": "matrix.stda.grimme_closed_shell.v1",
        "host": os.uname().nodename,
        "threads": 1,
        "repeats": options.repeats,
        "std2_executable": options.std2,
        "std2_revision": revision,
        "protocol": "same MATRIX-GFN2 wfn.xtb; closed-shell sTDA-xTB; 20 eV window",
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
