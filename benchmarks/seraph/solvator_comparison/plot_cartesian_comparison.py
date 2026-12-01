"""Plot the closest and lowest-energy GA minima against SOLVATOR."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402


HERE = Path(__file__).resolve().parent
CASE = os.environ.get("SERAPH_CARTESIAN_CASE", "imidazole").strip().lower()
CASE_SPECIFICATIONS = {
    "imidazole": {"solute_atoms": 9, "solvent_count": 3},
    "uracil": {"solute_atoms": 12, "solvent_count": 5},
}
if CASE not in CASE_SPECIFICATIONS:
    raise ValueError(
        "SERAPH_CARTESIAN_CASE must be one of "
        + ", ".join(sorted(CASE_SPECIFICATIONS))
    )
SOLUTE_ATOMS = CASE_SPECIFICATIONS[CASE]["solute_atoms"]
SOLVENT_COUNT = CASE_SPECIFICATIONS[CASE]["solvent_count"]
RESULTS = Path(
    os.environ.get(
        "SERAPH_CARTESIAN_RESULTS",
        HERE / "ga_v3_cartesian_common_ultratight_all" / "results.json",
    )
).expanduser().resolve()
OUTPUT = Path(
    os.environ.get(
        "SERAPH_CARTESIAN_PLOT",
        HERE / f"{CASE}_cartesian_geometry_overlay.png",
    )
).expanduser().resolve()


def _aligned_matched(reference: np.ndarray, mobile: np.ndarray) -> np.ndarray:
    reference_center = np.mean(reference[:SOLUTE_ATOMS], axis=0)
    mobile_center = np.mean(mobile[:SOLUTE_ATOMS], axis=0)
    left = mobile[:SOLUTE_ATOMS] - mobile_center
    right = reference[:SOLUTE_ATOMS] - reference_center
    u, _singular, vt = np.linalg.svd(left.T @ right)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    aligned = (mobile - mobile_center) @ rotation + reference_center
    reference_oxygen = reference[SOLUTE_ATOMS:].reshape(
        SOLVENT_COUNT, 3, 3
    )[:, 0]
    mobile_oxygen = aligned[SOLUTE_ATOMS:].reshape(SOLVENT_COUNT, 3, 3)[:, 0]
    cost = np.linalg.norm(
        reference_oxygen[:, None] - mobile_oxygen[None, :],
        axis=2,
    )
    rows, columns = linear_sum_assignment(cost)
    return mobile_oxygen[columns[np.argsort(rows)]]


def main() -> None:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    records = {
        str(record["method"]): record for record in payload["records"]
    }
    reference_record = records["solvator_quickdock"]
    _elements, reference, _comment = read_xyz_atoms_coords(
        ROOT / str(reference_record["xyz"])
    )
    reference_oxygen = reference[SOLUTE_ATOMS:].reshape(
        SOLVENT_COUNT, 3, 3
    )[:, 0]
    requested = (
        ("closest geometry", str(payload["best_ga_geometry_method"]), "#e76f51", "^"),
        ("lowest energy", str(payload["best_ga_energy_method"]), "#2a9d8f", "s"),
    )
    methods = []
    seen = set()
    for role, method, color, marker in requested:
        if method in seen:
            continue
        seen.add(method)
        methods.append((role, method, color, marker))

    figure, axis = plt.subplots(figsize=(7.2, 6.0))
    axis.scatter(
        reference_oxygen[:, 0],
        reference_oxygen[:, 1],
        s=75,
        color="#457b9d",
        label="SOLVATOR QUICKDOCK",
        zorder=3,
    )
    for role, method, color, marker in methods:
        record = records[method]
        _elements, coordinates, _comment = read_xyz_atoms_coords(
            ROOT / str(record["xyz"])
        )
        matched = _aligned_matched(reference, coordinates)
        for left, right in zip(reference_oxygen, matched, strict=True):
            axis.plot(
                (left[0], right[0]),
                (left[1], right[1]),
                color=color,
                alpha=0.55,
                linewidth=1.0,
                zorder=1,
            )
        label = (
            f"GA {role} ({method.rsplit('_', 1)[-1]}); "
            f"ΔE={float(record['relative_to_solvator_kcal_per_mol']):+.3f} kcal/mol, "
            f"O-RMSD={float(record['oxygen_rmsd_angstrom']):.3f} Å"
        )
        axis.scatter(
            matched[:, 0],
            matched[:, 1],
            s=68,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
    axis.set_xlabel(r"solute-aligned x ($\AA$)")
    axis.set_ylabel(r"solute-aligned y ($\AA$)")
    axis.set_title(
        f"{CASE.capitalize()} solvent oxygens after common Cartesian refinement"
    )
    axis.legend(frameon=False, fontsize=8)
    axis.set_aspect("equal", adjustable="datalim")
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=220)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
