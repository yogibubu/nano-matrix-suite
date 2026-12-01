"""Compare blind GA candidates with the five experimental r0 structures."""

from __future__ import annotations

import argparse
from itertools import permutations, product
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402


SOLUTE_ATOMS = 27
REFERENCES = {
    1: ("1w(I)", "1w(II)"),
    2: ("2w(I)", "2w(II)"),
    3: ("3w",),
}
REFERENCE_FILES = {
    "1w(I)": "reference_1w_I_r0.xyz",
    "1w(II)": "reference_1w_II_r0.xyz",
    "2w(I)": "reference_2w_I_r0.xyz",
    "2w(II)": "reference_2w_II_r0.xyz",
    "3w": "reference_3w_r0.xyz",
}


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
    return (mobile - mobile_center) @ rotation + reference_center


def _best_water_match(
    reference_water: np.ndarray, mobile_water: np.ndarray
) -> np.ndarray:
    water_count = len(reference_water) // 3
    fragments = mobile_water.reshape(water_count, 3, 3)
    best: np.ndarray | None = None
    best_squared = float("inf")
    for order in permutations(range(water_count)):
        ordered = fragments[list(order)].copy()
        for swaps in product((False, True), repeat=water_count):
            trial = ordered.copy()
            for index, swap in enumerate(swaps):
                if swap:
                    trial[index, [1, 2]] = trial[index, [2, 1]]
            flattened = trial.reshape(-1, 3)
            squared = float(np.sum((flattened - reference_water) ** 2))
            if squared < best_squared:
                best = flattened
                best_squared = squared
    if best is None:
        raise RuntimeError("no solvent permutation generated")
    return best


def _metrics(reference: np.ndarray, mobile: np.ndarray) -> dict[str, float]:
    aligned = _align_on_solute(reference, mobile)
    reference_water = reference[SOLUTE_ATOMS:]
    matched = _best_water_match(reference_water, aligned[SOLUTE_ATOMS:])
    solute_delta = aligned[:SOLUTE_ATOMS] - reference[:SOLUTE_ATOMS]
    water_delta = matched - reference_water
    oxygen_delta = water_delta[::3]
    matched_complex = np.vstack((aligned[:SOLUTE_ATOMS], matched))
    return {
        "solute_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum(solute_delta * solute_delta, axis=1)))
        ),
        "water_oxygen_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum(oxygen_delta * oxygen_delta, axis=1)))
        ),
        "water_all_atom_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum(water_delta * water_delta, axis=1)))
        ),
        "complex_all_atom_rmsd_angstrom": float(
            np.sqrt(np.mean(np.sum((matched_complex - reference) ** 2, axis=1)))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("composition_records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.composition_records.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    reference_coordinates = {}
    for family, filename in REFERENCE_FILES.items():
        _atoms, coordinates, _comment = read_xyz_atoms_coords(HERE / filename)
        reference_coordinates[family] = np.asarray(coordinates, dtype=float)

    records = []
    family_counts = {family: 0 for family in REFERENCE_FILES}
    for composition in payload["records"]:
        water_count = int(composition["water_count"])
        for candidate in composition["retained_candidate_records"]:
            _atoms, coordinates, _comment = read_xyz_atoms_coords(
                _resolve(str(candidate["xyz"]), source)
            )
            comparisons = {
                family: _metrics(
                    reference_coordinates[family],
                    np.asarray(coordinates, dtype=float),
                )
                for family in REFERENCES[water_count]
            }
            family = min(
                comparisons,
                key=lambda name: comparisons[name][
                    "water_all_atom_rmsd_angstrom"
                ],
            )
            family_counts[family] += 1
            records.append(
                {
                    "water_count": water_count,
                    "candidate": int(candidate["candidate"]),
                    "ga_relative_energy_kcal_mol": float(
                        candidate["relative_energy_kcal_mol"]
                    ),
                    "assigned_experimental_family": family,
                    "comparisons": comparisons,
                }
            )
    result = {
        "schema": "matrix.seraph.camphor_water.si_geometry_comparison.v1",
        "method": (
            "Orthogonal Procrustes alignment on 27 camphor atoms, allowing "
            "the arbitrary handedness of independent experimental principal-"
            "axis frames, followed by minimum RMSD over solvent-fragment "
            "permutations and water-hydrogen exchanges"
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
