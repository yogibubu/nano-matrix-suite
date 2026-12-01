"""Prepare transverse bath Hessians on the existing relaxed 2D surface."""

from __future__ import annotations

import json
from pathlib import Path

from prepare_scan import ATOMS


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "bath_2d"
ROUTE = "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Freq Int=UltraFine SCF=XQC Output=Pickett"
# Two transverse points around the already acquired q-dependent bath sample.
SAMPLES = ((0.00, 1.16), (0.00, 1.30),
           (0.12, 1.18), (0.12, 1.30),
           (0.24, 1.20), (0.24, 1.38),
           (0.36, 1.29), (0.36, 1.40),
           (0.48, 1.42), (0.48, 1.54))


def main() -> None:
    records = []
    for name in ("surface.json", "path_refinement_surface.json",
                 "transverse_refinement_surface.json", "surface_bounds.json",
                 "surface_interior.json", "surface_well.json"):
        path = RESULTS / name
        if path.exists():
            records.extend(json.loads(path.read_text())["records"])
    OUT.mkdir(exist_ok=True)
    for q, s in SAMPLES:
        matches = [record for record in records
                   if abs(record["q_angstrom"] - q) < 1e-8
                   and abs(record["s_angstrom"] - s) < 1e-8]
        if not matches:
            raise ValueError(f"missing optimized surface point q={q}, s={s}")
        record = min(matches, key=lambda item: item["energy_hartree"])
        label = f"bath_q{q:.2f}_s{s:.2f}"
        lines = [f"%chk={label}.chk", "%nprocshared=4", "%mem=8GB", ROUTE,
                 "", f"Malonaldehyde transverse bath Hessian q={q:.2f} s={s:.2f}", "", "0 1"]
        lines.extend(f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
                     for atom, xyz in zip(ATOMS, record["xyz_angstrom"], strict=True))
        (OUT / f"{label}.gjf").write_text("\n".join((*lines, "", "")))
    print(f"prepared {len(SAMPLES)} transverse Hessians")


if __name__ == "__main__":
    main()
