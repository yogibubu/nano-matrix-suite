"""Audit the Gaussian NH3 reference before using non-Abelian bands."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
LOG = ROOT / "nh3/reference/nh3_anharm.log"
ESALC = ROOT.parent / "trinity_esalci_nh3_b3lyp/comparison_superfinegrid_h0.160.json"


def run() -> dict:
    source = LOG.read_text(errors="replace")
    if "Normal termination of Gaussian" not in source:
        raise ValueError("Gaussian NH3 reference is incomplete")
    quadratic = source.split("QUADRATIC FORCE CONSTANTS IN NORMAL MODES", 1)[1]
    quadratic = quadratic.split("CUBIC FORCE CONSTANTS", 1)[0]
    frequencies = sorted(float(match.group(1)) for match in re.finditer(
        r"^\s*\d+\s+\d+\s+([\d.]+)\s+", quadratic, re.M,
    ))
    esalc = json.loads(ESALC.read_text())["projected_esalcc"]
    if len(frequencies) != len(esalc["harmonic_cm"]):
        raise ValueError("Gaussian and ESALC NH3 mode counts disagree")
    infrared = source.split("Anharmonic Infrared Spectroscopy", 1)[1]
    infrared = infrared.split("Vibrational States", 1)[1].split("Vibrational States", 1)[0]
    states = {int(n): (float(energy), float(intensity)) for n, energy, intensity
              in re.findall(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", infrared, re.M)}
    if not all(i in states for i in (1, 2, 3)):
        raise ValueError("Gaussian NH3 fundamentals are missing")
    warning = re.search(r"(\d+) WARNINGs in calculation of 3rd and 4th energy derivatives", source)
    if warning is None:
        raise ValueError("Gaussian NH3 derivative warning count is missing")
    report = {
        "schema": "matrix.trinity.nh3_gaussian_reliability.v1",
        "method": "B3LYP/6-31G(d)",
        "grid": "SuperFineGrid",
        "maximum_harmonic_difference_cm": float(np.max(abs(
            np.asarray(frequencies) - np.sort(esalc["harmonic_cm"])))),
        "gaussian_inversion_fundamental_cm": states[1][0],
        "esalcc_inversion_fundamental_cm": esalc["fundamentals_cm"][0],
        "gaussian_E_bend_fundamentals_cm": [states[2][0], states[3][0]],
        "gaussian_E_bend_split_cm": abs(states[3][0] - states[2][0]),
        "esalcc_E_bend_fundamental_cm": esalc["fundamentals_cm"][1],
        "gaussian_E_bend_ir_sum_km_mol": states[2][1] + states[3][1],
        "esalcc_E_bend_ir_sum_km_mol": sum(esalc["fundamental_ir_km_mol"][1:3]),
        "flagged_force_constants": int(warning.group(1)),
        "nonabelian_symmetry_warning":
            "Symmetry operations not available for non-Abelian groups" in source,
        "anharmonic_bands_accepted_as_independent_reference": False,
        "decision": "Use Gaussian for harmonic validation only; its anharmonic "
                    "derivatives and E-partner splitting fail the symmetry gate.",
    }
    (ROOT / "nh3/diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
