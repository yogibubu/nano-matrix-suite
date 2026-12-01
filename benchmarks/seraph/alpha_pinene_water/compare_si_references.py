"""Compare blind GA candidates with the published anti/syn SI geometries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402


SOLUTE_ATOMS = 26


def _resolve(value: str, source: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    repo_path = (ROOT / path).resolve()
    return repo_path if repo_path.exists() else (source.parent / path).resolve()


def _align_on_solute(reference: np.ndarray, mobile: np.ndarray) -> np.ndarray:
    reference_center = np.mean(reference[:SOLUTE_ATOMS], axis=0)
    mobile_center = np.mean(mobile[:SOLUTE_ATOMS], axis=0)
    left = mobile[:SOLUTE_ATOMS] - mobile_center
    right = reference[:SOLUTE_ATOMS] - reference_center
    u, _singular, vt = np.linalg.svd(left.T @ right)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return (mobile - mobile_center) @ rotation + reference_center


def _metrics(reference: np.ndarray, mobile: np.ndarray) -> dict[str, float]:
    aligned = _align_on_solute(reference, mobile)
    solute_delta = aligned[:SOLUTE_ATOMS] - reference[:SOLUTE_ATOMS]
    reference_water = reference[SOLUTE_ATOMS:]
    mobile_water = aligned[SOLUTE_ATOMS:]
    direct = mobile_water
    swapped = mobile_water[[0, 2, 1]]
    matched = min(
        (direct, swapped),
        key=lambda water: float(np.sum((water - reference_water) ** 2)),
    )
    return {
        "solute_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum(solute_delta * solute_delta, axis=1)))
        ),
        "water_oxygen_distance_angstrom": float(
            np.linalg.norm(matched[0] - reference_water[0])
        ),
        "water_all_atom_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum((matched - reference_water) ** 2, axis=1)))
        ),
        "complex_all_atom_rmsd_angstrom": float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (
                            np.vstack((aligned[:SOLUTE_ATOMS], matched))
                            - reference
                        )
                        ** 2,
                        axis=1,
                    )
                )
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ga_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.ga_results.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    case = payload["cases"][0]
    reference_coordinates = {}
    for family in ("anti", "syn"):
        _atoms, coordinates, _comment = read_xyz_atoms_coords(
            Path(__file__).resolve().parent / f"reference_{family}.xyz"
        )
        reference_coordinates[family] = np.asarray(coordinates, dtype=float)

    records = []
    for candidate in case["retained_candidate_records"]:
        _atoms, coordinates, _comment = read_xyz_atoms_coords(
            _resolve(str(candidate["xyz"]), source)
        )
        comparisons = {
            family: _metrics(reference, np.asarray(coordinates, dtype=float))
            for family, reference in reference_coordinates.items()
        }
        family = min(
            comparisons,
            key=lambda name: comparisons[name]["water_all_atom_rmsd_angstrom"],
        )
        other = "syn" if family == "anti" else "anti"
        records.append(
            {
                "candidate": int(candidate["candidate"]),
                "ga_relative_energy_kcal_mol": float(
                    candidate["relative_energy_kcal_mol"]
                ),
                "pi_centred_hydrogen_bond_network_score": float(
                    candidate["pi_centred_hydrogen_bond_network_score"]
                ),
                "assigned_si_family": family,
                "family_rmsd_margin_angstrom": (
                    comparisons[other]["water_all_atom_rmsd_angstrom"]
                    - comparisons[family]["water_all_atom_rmsd_angstrom"]
                ),
                "comparisons": comparisons,
            }
        )
    family_counts = {
        family: sum(record["assigned_si_family"] == family for record in records)
        for family in ("anti", "syn")
    }
    result = {
        "schema": "matrix.seraph.alpha_pinene_water.si_geometry_comparison.v1",
        "method": (
            "Kabsch alignment on the 26 solute atoms followed by minimum "
            "direct/swapped water-hydrogen RMSD"
        ),
        "references_used_only_for_validation": True,
        "family_counts": family_counts,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
