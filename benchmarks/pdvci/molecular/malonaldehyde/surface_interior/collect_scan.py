"""Extract high-precision energies and geometries from completed Oracle FCHK files."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np


WORK = Path(__file__).resolve().parent
FORMCHK = "/example/compute-workspace/gaussian_versions/gdv.j32/gdv/formchk"
BOHR_TO_ANGSTROM = 0.529177210903


def scalar(content: str, name: str) -> float:
    match = re.search(rf"^{re.escape(name)}\s+R\s+([\-\d.E+]+)", content, re.M)
    if match is None:
        raise ValueError(f"missing FCHK field: {name}")
    return float(match.group(1))


def coordinates(content: str) -> np.ndarray:
    match = re.search(
        r"^Current cartesian coordinates\s+R\s+N=\s*27\s*\n",
        content,
        re.M,
    )
    if match is None:
        raise ValueError("missing Cartesian coordinates")
    values = []
    for line in content[match.end() :].splitlines():
        values.extend(float(value) for value in line.split())
        if len(values) >= 27:
            break
    return np.array(values[:27]).reshape(9, 3) * BOHR_TO_ANGSTROM


def main() -> None:
    points = json.loads((WORK / "grid.json").read_text())["points"]
    records = []
    for point in points:
        label = point["label"]
        log = (WORK / f"{label}.log").read_text(errors="replace")
        if "Optimization completed" not in log or "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"constrained optimization incomplete: {label}")
        chk = WORK / f"{label}.chk"
        fchk = WORK / f"{label}.fchk"
        if not fchk.exists():
            if shutil.which(FORMCHK) is None:
                raise RuntimeError("formatted checkpoints must be created on Oracle")
            subprocess.run((FORMCHK, str(chk), str(fchk)), cwd=WORK, check=True,
                           stdout=subprocess.DEVNULL)
        content = fchk.read_text()
        xyz = coordinates(content)
        r1 = float(np.linalg.norm(xyz[6] - xyz[7]))
        r2 = float(np.linalg.norm(xyz[6] - xyz[8]))
        if abs(r1 - point["r1_angstrom"]) > 0.002 or abs(r2 - point["r2_angstrom"]) > 0.002:
            raise ValueError(f"constrained distances drifted: {label}: {r1}, {r2}")
        records.append({**point, "energy_hartree": scalar(content, "Total Energy"),
                        "xyz_angstrom": xyz.tolist(),
                        "optimized_r1_angstrom": r1,
                        "optimized_r2_angstrom": r2,
                        "optimized_oo_angstrom": float(np.linalg.norm(xyz[7] - xyz[8]))})
    (WORK / "surface.json").write_text(
        json.dumps({"method": "B3LYP-D3BJ/6-31+G*", "coordinate_definition":
                    "s=(r1+r2)/2; q=(r2-r1)/2; r1=distance(H7,O8); r2=distance(H7,O9)",
                    "records": records}, indent=2) + "\n"
    )
    print(f"collected {len(records)} constrained points")


if __name__ == "__main__":
    main()
