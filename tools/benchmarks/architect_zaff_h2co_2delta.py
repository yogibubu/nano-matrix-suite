"""Prepare and ingest the larger H2CO single-mode energy/gradient points."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-chem", "matrix-gaussian", "matrix-trinity"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))
sys.path.insert(0, str(ROOT))

from matrix_gaussian import read_gaussian_fchk_point_result  # noqa: E402
from benchmarks.trinity_esalci_h2co_gdv.compare import (  # noqa: E402
    BOHR_TO_ANGSTROM, h2co_chart,
)
from tools.benchmarks.architect_zaff_h2co_real_fit import DATA  # noqa: E402

POINTS = DATA / "architect_zaff_2delta"


def prepare() -> None:
    record = json.loads((DATA / "comparison.json").read_text())
    from matrix_gaussian import read_gaussian_fchk

    source = Path(record["source_geometry_fchk"])
    if not source.exists():
        source = DATA / "reference_gaussian_h2co.fchk"
    geometry, _ = h2co_chart(read_gaussian_fchk(source).cartesian_coordinates_bohr)
    sonic = np.asarray(record["esalci_acquisition"][
        "sonic_displacements_per_dimensionless_mode"])
    POINTS.mkdir(exist_ok=True)
    entries = []
    for mode in range(6):
        for sign in (-1, 1):
            q = np.zeros(6)
            q[mode] = sign * 0.32
            xyz = np.asarray(geometry(sonic @ q)) * BOHR_TO_ANGSTROM
            name = f"mode_{mode + 1}_{'plus' if sign > 0 else 'minus'}"
            folder = POINTS / name
            folder.mkdir(exist_ok=True)
            lines = ["%chk=point.chk", "%nprocshared=1", "%mem=2GB",
                     "#p B3LYP/6-31G(d) Force Int=UltraFine output=pickett",
                     "", f"H2CO ESALC-I mode {mode + 1} q={q[mode]:+.2f}", "", "0 1"]
            lines.extend(f"{atom} {x:.12f} {y:.12f} {z:.12f}"
                         for atom, (x, y, z) in zip(("O", "C", "H", "H"), xyz,
                                                      strict=True))
            (folder / "point.gjf").write_text("\n".join(lines) + "\n\n")
            entries.append({"id": name, "q": q.tolist(),
                            "geometry_angstrom": xyz.tolist()})
    (POINTS / "points.json").write_text(json.dumps({
        "schema": "matrix.architect.h2co_two_delta_points.v1",
        "method": "G16.C02 B3LYP/6-31G(d) Force Int=UltraFine",
        "step_dimensionless": 0.32,
        "points": entries,
    }, indent=2) + "\n")


def ingest() -> None:
    metadata = json.loads((POINTS / "points.json").read_text())
    for entry in metadata["points"]:
        folder = POINTS / entry["id"]
        saved = folder / "point.npz"
        if saved.exists():
            continue
        data = read_gaussian_fchk_point_result(folder / "point.fchk")
        if tuple(data.atomic_numbers) != (8, 6, 1, 1):
            raise ValueError("H2CO point atom order changed")
        source = np.asarray(entry["geometry_angstrom"])
        target = (np.asarray(data.cartesian_coordinates_bohr).reshape(4, 3)
                  * BOHR_TO_ANGSTROM)
        left, right = source - source.mean(axis=0), target - target.mean(axis=0)
        u, _, vt = np.linalg.svd(left.T @ right)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(np.abs(left @ rotation - right)) > 2.0e-7:
            raise ValueError(f"QM orientation differs from input: {entry['id']}")
        transform = np.kron(np.eye(4), rotation.T)
        gradient = transform.T @ np.asarray(
            data.cartesian_gradient_hartree_per_bohr)
        np.savez_compressed(saved, xyz=source, energy=float(data.total_energy_hartree),
                            gradient=gradient, q=np.asarray(entry["q"]))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("prepare", "ingest"):
        raise SystemExit("usage: architect_zaff_h2co_2delta.py prepare|ingest")
    (prepare if sys.argv[1] == "prepare" else ingest)()
