"""Add short-distance transverse samples for the two-coordinate transfer PES."""

from __future__ import annotations

import json

import numpy as np

from prepare_scan import ATOMS, ROOT, ROUTE


POINTS = ((1.16, 0.), (1.16, .06), (1.18, .06), (1.18, .12),
          (1.18, .18), (1.20, .24), (1.24, .30), (1.29, .36),
          (1.35, .42), (1.50, .42), (1.42, .48), (1.56, .48),
          (1.48, .54), (1.60, .54), (1.56, .60), (1.66, .60),
          (1.60, .66), (1.72, .66))


def seed_proton_position(geometry: np.ndarray, r1: float, r2: float) -> np.ndarray:
    """Make a valid seed triangle by a small O-O relaxation when needed."""
    first, second = geometry[7], geometry[8]
    vector = second - first
    distance = float(np.linalg.norm(vector))
    lower, upper = abs(r2 - r1) + 0.02, r1 + r2 - 0.02
    if upper <= lower:
        raise ValueError("requested OH distances cannot form a nondegenerate triangle")
    target = min(upper, max(lower, distance))
    if abs(target - distance) > 1e-12:
        midpoint = (first + second) / 2
        unit = vector / distance
        geometry[7] = midpoint - 0.5 * target * unit
        geometry[8] = midpoint + 0.5 * target * unit
    axis = geometry[8] - geometry[7]
    distance = float(np.linalg.norm(axis))
    unit = axis / distance
    projection = (r1 * r1 - r2 * r2 + distance * distance) / (2 * distance)
    height_squared = r1 * r1 - projection * projection
    if height_squared <= 0:
        raise ValueError("failed to construct a valid O-H-O seed triangle")
    transverse = geometry[6] - geometry[7]
    transverse -= np.dot(transverse, unit) * unit
    transverse /= np.linalg.norm(transverse)
    return geometry[7] + projection * unit + np.sqrt(height_squared) * transverse


def main() -> None:
    records = []
    for name in ("surface.json", "path_refinement_surface.json"):
        records.extend(json.loads((ROOT / "results" / name).read_text())["records"])
    out = ROOT / "transverse_refinement"
    out.mkdir(exist_ok=True)
    points = []
    for s, q in POINTS:
        r1, r2 = s - q, s + q
        prior = min(records, key=lambda record:
                    ((record["s_angstrom"] - s) / .08)**2 +
                    ((record["q_angstrom"] - q) / .12)**2)
        geometry = np.array(prior["xyz_angstrom"], dtype=float)
        geometry[6] = seed_proton_position(geometry, r1, r2)
        label = f"s{s:.2f}_q{q:.2f}"
        lines = [f"%chk={label}.chk", "%nprocshared=4", "%mem=8GB", ROUTE,
                 "", f"Malonaldehyde transverse O-H surface {label}", "", "0 1"]
        lines.extend(
            f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
            for atom, xyz in zip(ATOMS, geometry, strict=True)
        )
        (out / f"{label}.gjf").write_text("\n".join((*lines, "", "B 7 8 F", "B 7 9 F", "", "")))
        points.append({"label": label, "s_angstrom": s, "q_angstrom": q,
                       "r1_angstrom": r1, "r2_angstrom": r2})
    (out / "grid.json").write_text(json.dumps({"method": "B3LYP-D3BJ/6-31+G*",
                                               "points": points}, indent=2) + "\n")
    print(f"prepared {len(points)} transverse-refinement points")


if __name__ == "__main__":
    main()
