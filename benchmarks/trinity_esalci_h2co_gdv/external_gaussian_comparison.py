"""Compare the H2CO Fermi PT2D roots and IR intensities with Gaussian."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from matrix_gaussian import read_gaussian_fchk


ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = ROOT / "reference_gaussian_h2co.log"
DEFAULT_FCHK = ROOT / "reference_gaussian_h2co.fchk"


def row(section: str, label: str, columns: int) -> list[float]:
    match = re.search(rf"^\s*{re.escape(label)}\s+((?:[-+]?\d+\.\d+\s+){{{columns}}})",
                      section, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Gaussian anharmonic table lacks {label}")
    return [float(value) for value in match.group(1).split()]


def run(gaussian_log: Path, gaussian_fchk: Path) -> dict:
    raw = gaussian_log.read_bytes()
    text = raw.decode(errors="replace")
    if "#B3LYP 6-31G* freq=anharm" not in text:
        raise ValueError("Gaussian reference uses the wrong electronic method")
    gaussian_scf = re.search(r"SCF Done:\s+E\(RB3LYP\)\s*=\s*([-+]?\d+\.\d+)", text)
    if gaussian_scf is None:
        raise ValueError("Gaussian reference energy is absent")
    gaussian_reference_energy = float(gaussian_scf.group(1))
    source_fchk = read_gaussian_fchk(gaussian_fchk)
    reference_energy_difference = (
        float(source_fchk.total_energy_hartree) - gaussian_reference_energy
    )
    if abs(reference_energy_difference) > 1e-8:
        raise ValueError("Gaussian log and TRINITY reference geometry are not the same surface")
    harmonic_lines = re.findall(r"^\s*Frequencies ---\s+([^\n]+)", text, flags=re.MULTILINE)
    gaussian_harmonic = np.array([
        float(value) for line in harmonic_lines[:2] for value in line.split()
    ])
    if gaussian_harmonic.size != 6:
        raise ValueError("Gaussian harmonic reference is incomplete")
    spectroscopy = text.split("Anharmonic Infrared Spectroscopy", 1)[1]
    fundamental = spectroscopy.split("Fundamental Bands", 1)[1].split("Overtones", 1)[0]
    combination = spectroscopy.split("Combination Bands", 1)[1].split("Units: Transition energies", 1)[0]
    gaussian_rows = [
        ("5(1)", row(fundamental, "5(1)", 4)),
        ("6(1)+3(1)", row(combination, "6(1)        3(1)", 3)),
        ("6(1)+2(1)", row(combination, "6(1)        2(1)", 3)),
    ]
    # The first row includes harmonic energy, anharmonic energy,
    # harmonic IR, and anharmonic IR; combinations have no harmonic IR.
    gaussian_energy = np.array([values[1] for _, values in gaussian_rows])
    gaussian_ir = np.array([values[-1] for _, values in gaussian_rows])
    benchmark = json.loads((ROOT / "comparison.json").read_text())
    polyad = benchmark["esalcc"]["sixth_mode_polyad"]
    if len(polyad) != 1 or polyad[0]["indices"] != [6, 14, 15]:
        raise ValueError("H2CO PT2D polyad membership has changed")
    matrix_energy = np.asarray(polyad[0]["eigenvalues_cm"])
    matrix_ir = np.asarray([
        float(value["real"]) if isinstance(value, dict) and
        abs(float(value["imag"])) < 1e-10 else float(value)
        for value in polyad[0]["root_ir_km_mol"]
    ])
    harmonic_difference = float(np.max(abs(
        np.sort(np.asarray(benchmark["esalcc"]["harmonic_cm"]))
        - np.sort(gaussian_harmonic)
    )))
    if harmonic_difference > 0.02:
        raise ValueError("Gaussian and TRINITY harmonic fields do not match")
    payload = {
        "schema": "matrix.trinity.h2co_external_gaussian_fermi.v1",
        "method": "B3LYP/6-31G(d)",
        "gaussian_log": str(gaussian_log),
        "gaussian_fchk": str(gaussian_fchk),
        "gaussian_log_sha256": hashlib.sha256(raw).hexdigest(),
        "gaussian_reference_energy_hartree": gaussian_reference_energy,
        "reference_energy_difference_hartree": reference_energy_difference,
        "harmonic_max_difference_cm": harmonic_difference,
        "mode_labels": [label for label, _ in gaussian_rows],
        "gaussian_energy_cm": gaussian_energy.tolist(),
        "trinity_esalcc_energy_cm": matrix_energy.tolist(),
        "energy_difference_cm": (matrix_energy - gaussian_energy).tolist(),
        "gaussian_ir_km_mol": gaussian_ir.tolist(),
        "trinity_esalcc_ir_km_mol": matrix_ir.tolist(),
        "ir_difference_km_mol": (matrix_ir - gaussian_ir).tolist(),
        "maximum_abs_energy_difference_cm": float(np.max(abs(matrix_energy - gaussian_energy))),
        "maximum_abs_ir_difference_km_mol": float(np.max(abs(matrix_ir - gaussian_ir))),
    }
    (ROOT / "external_gaussian_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n",
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaussian-log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--gaussian-fchk", type=Path, default=DEFAULT_FCHK)
    args = parser.parse_args()
    result = run(args.gaussian_log, args.gaussian_fchk)
    print(json.dumps({key: value for key, value in result.items()
                      if key.startswith("maximum_")}, indent=2))
