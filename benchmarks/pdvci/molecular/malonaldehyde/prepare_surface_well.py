"""Densify the low-energy 2D well with 0.02-A transverse spacing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prepare_scan import ATOMS, ROUTE
from prepare_transverse_refinement import seed_proton_position


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "surface_well"
Q_ANCHORS = np.asarray((0.00, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66))
S_ANCHORS = np.asarray((1.22, 1.22, 1.24, 1.25, 1.28, 1.31, 1.36, 1.40, 1.46, 1.52, 1.56, 1.62))


def main() -> None:
    old = []
    for name in ("surface.json", "path_refinement_surface.json", "transverse_refinement_surface.json",
                 "surface_bounds.json", "surface_interior.json"):
        path = RESULTS / name
        if path.exists():
            old.extend(json.loads(path.read_text())["records"])
    OUT.mkdir(exist_ok=True)
    points = []
    for q in (0.24, 0.27, 0.30, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48):
        s0 = float(np.interp(q, Q_ANCHORS, S_ANCHORS))
        for offset in (-0.04, -0.02, 0.0, 0.02, 0.04):
            s = round(s0 + offset, 3)
            if any(abs(x["q_angstrom"] - q) < 1e-6 and abs(x["s_angstrom"] - s) < 1e-6 for x in old):
                continue
            r1, r2 = s - q, s + q
            if r1 <= 0.75:
                continue
            prior = min(old, key=lambda x: ((x["q_angstrom"] - q) / 0.08) ** 2
                        + ((x["s_angstrom"] - s) / 0.10) ** 2)
            geometry = np.asarray(prior["xyz_angstrom"], dtype=float).copy()
            geometry[6] = seed_proton_position(geometry, r1, r2)
            label = f"q{q:04.2f}_s{s:04.2f}"
            lines = [f"%chk={label}.chk", "%nprocshared=4", "%mem=8GB", ROUTE,
                     "", f"Malonaldehyde 2D well point {label}", "", "0 1"]
            lines.extend(f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
                         for atom, xyz in zip(ATOMS, geometry, strict=True))
            (OUT / f"{label}.gjf").write_text("\n".join((*lines, "", "B 7 8 F", "B 7 9 F", "", "")))
            points.append({"label": label, "q_angstrom": q, "s_angstrom": s,
                           "r1_angstrom": r1, "r2_angstrom": r2})
    (OUT / "grid.json").write_text(json.dumps({"method": "B3LYP-D3BJ/6-31+G*", "points": points}, indent=2) + "\n")
    print(f"prepared {len(points)} well points")


if __name__ == "__main__":
    main()
