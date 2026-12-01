"""Prepare extra Oracle Hessians near the relaxed two-distance valley."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ATOMS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")
SAMPLES = ((1.22, .06), (1.25, .18), (1.31, .30),
           (1.40, .42), (1.52, .54), (1.62, .66))
ROUTE = "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Freq Int=UltraFine SCF=XQC Output=Pickett"


def main() -> None:
    records = json.loads((ROOT / "results/path_refinement_surface.json").read_text())["records"]
    out = ROOT / "bath_refinement"
    out.mkdir(exist_ok=True)
    for s, q in SAMPLES:
        record = next(r for r in records if r["s_angstrom"] == s and r["q_angstrom"] == q)
        label = record["label"]
        lines = [f"%chk={label}.chk", "%nprocshared=4", "%mem=8GB", ROUTE,
                 "", f"Malonaldehyde bath Hessian at {label}", "", "0 1"]
        lines.extend(
            f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
            for atom, xyz in zip(ATOMS, record["xyz_angstrom"], strict=True)
        )
        (out / f"{label}.gjf").write_text("\n".join((*lines, "", "")))
    print(f"prepared {len(SAMPLES)} Hessians")


if __name__ == "__main__":
    main()
