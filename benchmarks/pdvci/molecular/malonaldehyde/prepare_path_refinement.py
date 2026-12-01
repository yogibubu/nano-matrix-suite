"""Refine the relaxed transfer valley and extend both well-side tails."""

from __future__ import annotations

import json

import numpy as np

from prepare_scan import ATOMS, ROOT, ROUTE, proton_position


POINTS = (
    (1.22, 0.06), (1.24, 0.06),
    (1.24, 0.12), (1.26, 0.12),
    (1.25, 0.18), (1.27, 0.18), (1.29, 0.18),
    (1.26, 0.24), (1.28, 0.24),
    (1.31, 0.30), (1.33, 0.30), (1.35, 0.30),
    (1.34, 0.36), (1.36, 0.36), (1.40, 0.36),
    (1.40, 0.42), (1.42, 0.42), (1.44, 0.42),
    (1.44, 0.48), (1.48, 0.48),
    (1.50, 0.54), (1.52, 0.54), (1.54, 0.54),
    (1.56, 0.60), (1.58, 0.60), (1.60, 0.60),
    (1.62, 0.66), (1.64, 0.66), (1.66, 0.66),
)


def main() -> None:
    source = json.loads((ROOT / "results" / "surface.json").read_text())["records"]
    out = ROOT / "path_refinement"
    out.mkdir(exist_ok=True)
    points = []
    for s, q in POINTS:
        r1, r2 = s - q, s + q
        prior = min(
            source,
            key=lambda record: ((record["s_angstrom"] - s) / 0.08) ** 2
            + ((record["q_angstrom"] - q) / 0.12) ** 2,
        )
        geometry = np.array(prior["xyz_angstrom"], dtype=float)
        geometry[6] = proton_position(geometry, r1, r2)
        label = f"s{s:.2f}_q{q:.2f}"
        lines = [f"%chk={label}.chk", "%nprocshared=4", "%mem=8GB", ROUTE,
                 "", f"Malonaldehyde refined O-H surface {label}", "", "0 1"]
        lines.extend(
            f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
            for atom, xyz in zip(ATOMS, geometry, strict=True)
        )
        (out / f"{label}.gjf").write_text("\n".join((*lines, "", "B 7 8 F", "B 7 9 F", "", "")))
        points.append({"label": label, "s_angstrom": s, "q_angstrom": q,
                       "r1_angstrom": r1, "r2_angstrom": r2})
    (out / "grid.json").write_text(json.dumps({"method": "B3LYP-D3BJ/6-31+G*",
                                               "points": points}, indent=2) + "\n")
    print(f"prepared {len(points)} path-refinement points")


if __name__ == "__main__":
    main()
