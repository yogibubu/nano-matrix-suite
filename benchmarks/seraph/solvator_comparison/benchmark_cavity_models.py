"""Measure ALPB invocation cost and the resident analytic ZAFF-CPCM operator."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_seraph import resident_solvent_template  # noqa: E402
from matrix_zaff.cpcm import CPCMConfinement, CPCMReactionField  # noqa: E402


HERE = Path(__file__).resolve().parent
XTB = shutil.which("xtb") or "/opt/homebrew/bin/xtb"
ANGSTROM_TO_BOHR = 1.8897261254578281
XTB_REPEATS = 25
ZAFF_REPEATS = 100_000


def _xtb_sample(path: Path, *, alpb: bool) -> tuple[float, float]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="seraph-cavity-timing-") as temporary:
        work = Path(temporary)
        local = work / "structure.xyz"
        shutil.copy2(path, local)
        command = [XTB, local.name, "--gfn", "2"]
        if alpb:
            command.extend(("--alpb", "water"))
        command.append("--sp")
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=work,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - started
    energy = float(
        re.findall(
            r"TOTAL ENERGY\s+([-+0-9.Ee]+)\s+Eh",
            result.stdout,
        )[-1]
    )
    return elapsed, energy


def main() -> None:
    path = HERE / "imidazole_3w_solvator_quickdock.xyz"
    elements, coordinates, _comment = read_xyz_atoms_coords(path)
    coordinates = np.asarray(coordinates, dtype=float)
    solute_charges = np.asarray(
        json.loads(
            (
                ROOT
                / "benchmarks/seraph/microsolvation/imidazole_cm5_mayer.json"
            ).read_text(encoding="utf-8")
        )["cm5_charges_e"],
        dtype=float,
    )
    solvent = resident_solvent_template("water")
    charges = np.concatenate(
        (
            solute_charges,
            np.tile(np.asarray(solvent.charges_e, dtype=float), 3),
        )
    )
    if len(charges) != len(elements):
        raise RuntimeError("the fixed-charge CPCM benchmark composition is inconsistent")

    center = np.mean(coordinates, axis=0) * ANGSTROM_TO_BOHR
    compile_started = time.perf_counter()
    field = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=center,
            semiaxes_bohr=np.asarray((12.0, 11.0, 10.0)) * ANGSTROM_TO_BOHR,
            rotation=np.eye(3),
            dielectric=80.2,
            maximum_degree=6,
        )
    )
    compile_seconds = time.perf_counter() - compile_started
    coordinates_bohr = coordinates * ANGSTROM_TO_BOHR
    field.reaction_energy(coordinates_bohr, charges)
    started = time.perf_counter()
    cpcm_energy = 0.0
    for _ in range(ZAFF_REPEATS):
        cpcm_energy = field.reaction_energy(coordinates_bohr, charges)
    zaff_elapsed = time.perf_counter() - started

    vacuum = [_xtb_sample(path, alpb=False) for _ in range(XTB_REPEATS)]
    alpb = [_xtb_sample(path, alpb=True) for _ in range(XTB_REPEATS)]
    vacuum_seconds = np.asarray([item[0] for item in vacuum])
    alpb_seconds = np.asarray([item[0] for item in alpb])
    result = {
        "schema": "matrix.seraph.cavity_timing.v1",
        "platform": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "structure": str(path.relative_to(ROOT)),
        "atomic_sites": len(elements),
        "charge_contract": {
            "alpb": (
                "self-consistent GFN2-xTB partial charges; not externally frozen "
                "by the xTB command-line interface"
            ),
            "zaff_cpcm": (
                "frozen imidazole CM5 charges plus resident water-template charges"
            ),
        },
        "xtb": {
            "executable": XTB,
            "repeats": XTB_REPEATS,
            "vacuum_median_seconds": float(np.median(vacuum_seconds)),
            "alpb_water_median_seconds": float(np.median(alpb_seconds)),
            "observed_total_invocation_overhead_seconds": float(
                np.median(alpb_seconds) - np.median(vacuum_seconds)
            ),
            "vacuum_energy_hartree": float(vacuum[-1][1]),
            "alpb_energy_hartree": float(alpb[-1][1]),
            "note": (
                "The timing difference includes ALPB coupling to the SCC cycle "
                "and is not an isolated fixed-charge cavity kernel."
            ),
        },
        "zaff_cpcm": {
            "backend": field.modal_backend,
            "compile_seconds": compile_seconds,
            "maximum_degree": field.confinement.maximum_degree,
            "mode_count": len(field.modes),
            "repeats": ZAFF_REPEATS,
            "total_seconds": zaff_elapsed,
            "mean_seconds_per_energy": zaff_elapsed / ZAFF_REPEATS,
            "energy_hartree": cpcm_energy,
            "note": "Compiled fixed-charge analytic reaction-energy operator only.",
        },
    }
    output = HERE / "cavity_timing_results.json"
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
