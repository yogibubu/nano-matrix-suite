"""Prepare symmetry-reduced constrained O-H/O-H surface on Oracle.

The two coordinates are s=(r_1+r_2)/2 and q=(r_2-r_1)/2 in angstrom.
Negative q points are related by proton-transfer permutation symmetry and
are generated from the positive half after electronic acquisition.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BOHR_TO_ANGSTROM = 0.529177210903
ATOMS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")
S_GRID = (1.22, 1.30, 1.38, 1.46, 1.54)
Q_GRID = (0.00, 0.12, 0.24, 0.36, 0.48)
ROUTE = (
    "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ "
    "Opt=(ModRedundant,MaxCycles=120) Int=UltraFine SCF=XQC Output=Pickett"
)


def geometry_from_fchk(path: Path) -> np.ndarray:
    content = path.read_text()
    match = re.search(
        r"^Current cartesian coordinates\s+R\s+N=\s*27\s*\n",
        content,
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"Cartesian coordinates missing from {path}")
    values: list[float] = []
    for line in content[match.end() :].splitlines():
        values.extend(float(value) for value in line.split())
        if len(values) >= 27:
            break
    return np.array(values[:27]).reshape(9, 3) * BOHR_TO_ANGSTROM


def proton_position(geometry: np.ndarray, r1: float, r2: float) -> np.ndarray:
    o1, o2, proton = geometry[7], geometry[8], geometry[6]
    axis = o2 - o1
    distance = np.linalg.norm(axis)
    unit = axis / distance
    a = (r1 * r1 - r2 * r2 + distance * distance) / (2 * distance)
    height_squared = r1 * r1 - a * a
    if height_squared <= 0:
        raise ValueError("the chosen O-H distances cannot form a triangle")
    transverse = proton - o1 - np.dot(proton - o1, unit) * unit
    transverse /= np.linalg.norm(transverse)
    return o1 + a * unit + np.sqrt(height_squared) * transverse


def main() -> None:
    reference = geometry_from_fchk(ROOT / "results" / "transfer_ts.fchk")
    outdir = ROOT / "scan_inputs"
    outdir.mkdir(exist_ok=True)
    points = []
    for s in S_GRID:
        for q in Q_GRID:
            r1, r2 = s - q, s + q
            if r1 < 0.93:
                continue
            geometry = reference.copy()
            geometry[6] = proton_position(geometry, r1, r2)
            label = f"s{s:.2f}_q{q:.2f}"
            lines = [
                f"%chk={label}.chk",
                "%nprocshared=4",
                "%mem=8GB",
                ROUTE,
                "",
                f"Malonaldehyde constrained O-H surface {label}",
                "",
                "0 1",
            ]
            lines.extend(
                f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
                for atom, xyz in zip(ATOMS, geometry, strict=True)
            )
            lines.extend(("", "B 7 8 F", "B 7 9 F", "", ""))
            (outdir / f"{label}.gjf").write_text("\n".join(lines))
            points.append({"label": label, "s_angstrom": s, "q_angstrom": q,
                           "r1_angstrom": r1, "r2_angstrom": r2})
    (outdir / "grid.json").write_text(
        json.dumps({"method": "B3LYP-D3BJ/6-31+G*", "points": points}, indent=2)
        + "\n"
    )
    print(f"prepared {len(points)} constrained optimizations")


if __name__ == "__main__":
    main()
