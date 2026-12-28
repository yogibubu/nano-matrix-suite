"""Match GDV Freq=Anharm polyad roots to ESALC-I/C PT2D fundamentals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent


def _real(value) -> float:
    if isinstance(value, dict):
        if abs(value["imag"]) > 1e-9:
            raise ValueError("transition intensity has a nonzero imaginary part")
        return float(value["real"])
    return float(value)


def parse_gdv(log: Path, *, required_route_token="EmpiricalDispersion=GD3BJ") -> list[dict]:
    raw = log.read_bytes()
    source = raw.decode(errors="replace")
    if ("Normal termination of Gaussian DV" if required_route_token is not None else "Normal termination of Gaussian") not in source:
        raise ValueError("incomplete GDV Freq=Anharm calculation")
    if (required_route_token is not None and required_route_token not in source) or "Anharmonic Infrared Spectroscopy" not in source:
        raise ValueError("GDV log has an unexpected calculation route")
    quadratic = source.split("QUADRATIC FORCE CONSTANTS IN NORMAL MODES", 1)[1]
    quadratic = quadratic.split("CUBIC FORCE CONSTANTS", 1)[0]
    frequencies = {
        int(match.group(1)): float(match.group(2))
        for match in re.finditer(
            r"^\s*(\d+)\s+\1\s+([+-]?\d+\.\d+)\s+", quadratic, re.M,
        )
    }
    if not frequencies:
        raise ValueError("GDV harmonic frequencies are missing")
    assignment = source.split("Definition of New States w.r.t. Deperturbed States", 1)[1]
    assignment = assignment.split("Ground State", 1)[0]
    components: dict[int, list[tuple[float, str]]] = {}
    state = None
    for line in assignment.splitlines():
        first = re.match(r"^\s*(\d+)\s*:\s*([+-]?\d+\.\d+)\s+x\s+\|([^>]+)>", line)
        if first:
            state = int(first.group(1))
            components.setdefault(state, []).append((float(first.group(2)), first.group(3).strip()))
            continue
        continuation = re.match(r"^\s*([+-]?\d+\.\d+)\s+x\s+\|([^>]+)>", line)
        if continuation and state is not None:
            components[state].append((float(continuation.group(1)), continuation.group(2).strip()))
    infrared = source.split("Anharmonic Infrared Spectroscopy", 1)[1]
    infrared = infrared.split("Vibrational States", 1)[1].split("Vibrational States", 1)[0]
    states = {
        int(match.group(1)): (float(match.group(2)), float(match.group(3)))
        for match in re.finditer(
            r"^\s*(\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s*$",
            infrared, re.M,
        )
    }
    state_ids = list(components)
    mode_ids = list(frequencies)
    weights = np.zeros((len(mode_ids), len(state_ids)))
    for row, mode in enumerate(mode_ids):
        for column, state_id in enumerate(state_ids):
            weights[row, column] = sum(
                coefficient**2 for coefficient, label in components[state_id]
                if label == f"{mode}(1)"
            )
    rows, columns = linear_sum_assignment(-weights)
    fundamentals = []
    for row, column in zip(rows, columns):
        mode = mode_ids[row]
        state_id = state_ids[column]
        if weights[row, column] < 0.01 or state_id not in states:
            raise ValueError(f"GDV fundamental root for mode {mode} is ambiguous")
        energy, intensity = states[state_id]
        fundamentals.append({
            "gdv_mode": mode,
            "harmonic_cm": frequencies[mode],
            "state": state_id,
            "fundamental_cm": energy,
            "ir_km_mol": intensity,
            "fundamental_character": float(weights[row, column]),
        })
    if len(fundamentals) != len(frequencies):
        raise ValueError("not all GDV fundamentals could be assigned")
    return sorted(fundamentals, key=lambda row: row["harmonic_cm"])


def compare(name: str) -> dict:
    folder = ROOT / name
    reference = folder / "reference/gdv_anharm.log"
    gdv = parse_gdv(reference)
    trinity = json.loads((folder / "comparison.json").read_text())
    modes = []
    for chart in ("esalci", "esalcc"):
        if len(trinity[chart]["harmonic_cm"]) != len(gdv):
            raise ValueError("GDV and TRINITY have different mode counts")
    harmonics = np.asarray([row["harmonic_cm"] for row in gdv])
    trinity_harmonics = np.asarray(trinity["esalcc"]["harmonic_cm"])
    costs = abs(harmonics[:, None] - trinity_harmonics[None, :])
    rows, columns = linear_sum_assignment(costs)
    if np.max(costs[rows, columns]) > 0.2:
        raise ValueError("GDV and TRINITY harmonic fields do not match")
    for row, column in sorted(zip(rows, columns)):
        record = dict(gdv[row])
        record["trinity_mode"] = int(column + 1)
        for chart in ("esalci", "esalcc"):
            data = trinity[chart]
            record[f"{chart}_harmonic_cm"] = data["harmonic_cm"][column]
            record[f"{chart}_fundamental_cm"] = data["fundamentals_cm"][column]
            record[f"{chart}_ir_km_mol"] = _real(data["fundamental_ir_km_mol"][column])
            record[f"{chart}_frequency_difference_cm"] = (
                data["fundamentals_cm"][column] - record["fundamental_cm"]
            )
            record[f"{chart}_ir_difference_km_mol"] = (
                record[f"{chart}_ir_km_mol"] - record["ir_km_mol"]
            )
        modes.append(record)
    report = {
        "schema": "matrix.trinity.esalci_gdv_anharm_comparison.v1",
        "molecule": name,
        "method": "B3LYP-D3BJ/6-31G*",
        "backend": "G16.C02-compatible GDV",
        "gdv_route": "Freq=Anharm",
        "trinity_stencil": "single-mode Hessian and dipole-gradient, h=0.16",
        "gdv_log_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "harmonic_max_difference_cm": float(np.max(costs[rows, columns])),
        "modes": modes,
    }
    for chart in ("esalci", "esalcc"):
        report[f"{chart}_max_abs_frequency_difference_cm"] = max(
            abs(row[f"{chart}_frequency_difference_cm"]) for row in modes
        )
        report[f"{chart}_max_abs_ir_difference_km_mol"] = max(
            abs(row[f"{chart}_ir_difference_km_mol"]) for row in modes
        )
    (folder / "external_gdv_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("acetic_acid", "uracil"))
    args = parser.parse_args()
    result = compare(args.name)
    print(json.dumps({key: value for key, value in result.items() if "max" in key}, indent=2))
