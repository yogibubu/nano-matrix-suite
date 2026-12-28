"""Extract a calculation summary from MRCC logs and ESALC scan tables."""

from __future__ import annotations

import csv
from io import StringIO
import math
import re

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[dDeE][+-]?\d+)?"
_STEP = re.compile(r"^GEOMETRY OPTIMIZATION STEP\s+(\d+)$", re.I)
_STEP_VALUE = re.compile(rf"^(energy change|energy|rms force|max force|rms step|max step)\s+({_NUMBER})$", re.I)
_ENERGY = re.compile(
    rf"^(?:ESALC GIC final energy|Optimal function value|(?:Final|Total)(?:\s+\S+){{0,7}}\s+energy"
    rf"(?:\s+\[au\])?)\s*[:=]?\s*({_NUMBER})(?:\s|$)", re.I,
)
_FREQUENCY = re.compile(rf"({_NUMBER})(i)?", re.I)
_CONSTRAINT = re.compile(rf"^ESALC GIC result\s+(\d+)\s+({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})$", re.I)
_PED = re.compile(rf"^(\d+)\s+({_NUMBER})(i)?\s+\d+\s+{_NUMBER}$", re.I)
_MODE_HEADER = re.compile(r"^mode\s+.*(?:frequency|cm\s*[-^]1)", re.I)
_COUNTS = re.compile(r"^Number of (iterations|function evaluations|gradient evaluations):\s*(\d+)$", re.I)


def analyze_mrcc_output(text: str) -> dict:
    header = text.lstrip("\ufeff\r\n").split("\n", 1)[0].strip()
    if header == "point,constraint,target,actual,residual,energy_hartree":
        return _scan_summary(text.lstrip("\ufeff\r\n"))

    steps, constraints, frequencies = [], [], []
    counts, gf = {}, {}
    energy = optimized_energy = None
    status = optimization = "unknown"
    native_block = gf_block = False
    for line in text.splitlines():
        stripped = line.strip()
        lower = stripped.casefold()
        if "normal termination of mrcc" in lower:
            status = "normal"
            native_block = gf_block = False
        elif "abnormal termination" in lower:
            status = "abnormal"
        if "geometry optimization has ended successfully" in lower:
            optimization = "converged"
        elif "geometry optimization has not converged" in lower or "geometry optimization failed" in lower:
            optimization = "failed"
        if match := _STEP.fullmatch(stripped):
            steps.append({"step": int(match[1])})
        if steps and (match := _STEP_VALUE.fullmatch(stripped)):
            steps[-1][match[1].casefold().replace(" ", "_")] = _number(match[2])
        if match := _COUNTS.fullmatch(stripped):
            counts[match[1].casefold().replace(" ", "_")] = int(match[2])
        if match := _ENERGY.match(stripped.lstrip("*").lstrip()):
            energy = _number(match[1])
            if lower.startswith(("esalc gic final energy", "optimal function value")):
                optimized_energy = energy
        if match := _CONSTRAINT.fullmatch(stripped):
            constraints.append({
                "constraint": int(match[1]), "target": _number(match[2]),
                "actual": _number(match[3]), "residual": _number(match[4]),
            })

        if "normal modes and harmonic frequencies after projection" in lower:
            frequencies = []
            native_block = True
        elif lower.startswith(("thermodynamic", "****")):
            native_block = False
        elif native_block and lower.startswith("frequency [cm-1]:"):
            for value, imaginary in _FREQUENCY.findall(stripped.partition(":")[2]):
                frequency = _number(value)
                frequencies.append(-abs(frequency) if imaginary else frequency)

        if "esalc wilson gf frequencies and potential energy distribution" in lower:
            gf.clear()
        if _MODE_HEADER.search(stripped):
            gf_block = True
        elif gf_block and (match := _PED.fullmatch(stripped)):
            frequency = _number(match[2])
            gf[int(match[1])] = -abs(frequency) if match[3] else frequency
        elif gf_block and stripped and not stripped.startswith("-"):
            gf_block = False

    if not any((status != "unknown", steps, constraints, frequencies, gf, energy is not None, "mrcc.hu" in text)):
        raise ValueError("No recognizable MRCC output section was found.")
    if optimized_energy is None and optimization == "converged":
        optimized_energy = next((step["energy"] for step in reversed(steps) if "energy" in step), None)
    if optimized_energy is not None:
        energy = optimized_energy
    return {
        "kind": "log", "termination": status, "optimization": optimization, "energy_hartree": energy,
        "energy_kind": "optimized" if optimized_energy is not None else "last_reported",
        "steps": steps, "counts": counts, "frequencies": frequencies, "gf_frequencies": list(gf.values()),
        "constraints": constraints,
    }


def _number(value: str) -> float:
    result = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("The output contains a nonfinite numeric value.")
    return result


def _scan_summary(text: str) -> dict:
    rows = []
    try:
        for record in csv.DictReader(StringIO(text)):
            rows.append({
                "point": int(record["point"]), "constraint": int(record["constraint"]),
                **{key: _number(record[key]) for key in ("target", "actual", "residual", "energy_hartree")},
            })
    except (AttributeError, TypeError, ValueError, KeyError) as exc:
        raise ValueError("points.csv contains an invalid scan row.") from exc
    return {"kind": "scan", "scan_points": len({row["point"] for row in rows}), "rows": rows}
