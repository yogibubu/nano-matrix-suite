"""Re-select a saved GA archive with exchangeable-solvent CYPHER geometry."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_cypher import cluster_exploration_samples  # noqa: E402
from matrix_seraph import resident_solvent_template  # noqa: E402

import run_sentinel_ga as benchmark  # noqa: E402


CASE = os.environ.get("SERAPH_RESELECT_CASE", "uracil").strip().lower()
SOLVENT_COUNT = benchmark.CASES[CASE]
HERE = Path(__file__).resolve().parent
ARCHIVE = Path(
    os.environ.get(
        "SERAPH_RESELECT_ARCHIVE",
        HERE
        / "ga_v4_uracil_constrained"
        / f"{CASE}_{SOLVENT_COUNT}w_sentinel_ga_archive.npz",
    )
).expanduser().resolve()
OUTPUT = Path(
    os.environ.get(
        "SERAPH_RESELECT_OUTPUT",
        HERE / f"{CASE}_exchangeable_archive_selection",
    )
).expanduser().resolve()
MAXIMUM_REPRESENTATIVES = int(
    os.environ.get("SERAPH_RESELECT_MAXIMUM_REPRESENTATIVES", "24")
)
MODE = os.environ.get("SERAPH_RESELECT_MODE", "cypher").strip().lower()
REFERENCE = Path(
    os.environ.get(
        "SERAPH_RESELECT_REFERENCE",
        HERE / f"{CASE}_{SOLVENT_COUNT}w_solvator_quickdock.xyz",
    )
).expanduser().resolve()


def _reference_rmsd_order(
    population: np.ndarray,
    solvent_coordinates_angstrom: np.ndarray,
) -> np.ndarray:
    _elements, reference, _comment = read_xyz_atoms_coords(REFERENCE)
    reference_oxygen = np.asarray(reference, dtype=float)[
        len(reference) - 3 * SOLVENT_COUNT :
    ].reshape(SOLVENT_COUNT, 3, 3)[:, 0]
    rmsd = []
    for index, values in enumerate(population):
        oxygen = benchmark._realize(
            values,
            solvent_coordinates_angstrom,
            SOLVENT_COUNT,
        )[:, 0]
        cost = np.linalg.norm(
            reference_oxygen[:, None] - oxygen[None, :],
            axis=2,
        )
        rows, columns = linear_sum_assignment(cost)
        value = np.sqrt(
            np.mean(
                np.sum(
                    (reference_oxygen[rows] - oxygen[columns]) ** 2,
                    axis=1,
                )
            )
        )
        rmsd.append(float(value))
    return np.argsort(np.asarray(rmsd), kind="stable")


def main() -> None:
    archive = np.load(ARCHIVE)
    population = np.asarray(archive["population"], dtype=float)
    objective_values = np.asarray(archive["objective_values"], dtype=float)
    solute_elements, solute, _comment = read_xyz_atoms_coords(
        benchmark._solute_path(CASE)
    )
    solute_elements = tuple(solute_elements)
    center = np.mean(solute, axis=0)
    solvent = resident_solvent_template("water")
    bounds = np.tile(
        np.asarray(
            (
                (-6.0, 6.0),
                (-6.0, 6.0),
                (-4.5, 4.5),
                (-np.pi, np.pi),
                (-np.pi, np.pi),
                (-np.pi, np.pi),
            )
        ),
        (SOLVENT_COUNT, 1),
    )
    for molecule in range(SOLVENT_COUNT):
        bounds[6 * molecule : 6 * molecule + 3] += center[:, None]
    rotations = tuple(
        (6 * molecule + 3, 6 * molecule + 4, 6 * molecule + 5)
        for molecule in range(SOLVENT_COUNT)
    )
    poses = tuple(
        tuple(range(6 * molecule, 6 * molecule + 6))
        for molecule in range(SOLVENT_COUNT)
    )
    minimized_objectives = objective_values.copy()
    minimized_objectives[:, 1:] *= -1.0
    if MODE == "cypher":
        selected_indices = cluster_exploration_samples(
            population,
            bounds,
            objective_values[:, 0],
            sampler="GENETIC_ALGORITHM",
            objectives=minimized_objectives,
            rotation_blocks=rotations,
            exchangeable_pose_groups=(poses,),
            maximum_representatives=MAXIMUM_REPRESENTATIVES,
        ).selected_sample_indices
    elif MODE == "reference-rmsd-audit":
        selected_indices = _reference_rmsd_order(
            population,
            solvent.coordinates_angstrom,
        )[:MAXIMUM_REPRESENTATIVES]
    else:
        raise ValueError("SERAPH_RESELECT_MODE must be cypher or reference-rmsd-audit")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for number, index in enumerate(selected_indices, start=1):
        waters = benchmark._realize(
            population[index],
            solvent.coordinates_angstrom,
            SOLVENT_COUNT,
        )
        target = (
            OUTPUT
            / f"{CASE}_{SOLVENT_COUNT}w_sentinel_ga_candidate{number:02d}.xyz"
        )
        benchmark._write_xyz(
            target,
            solute_elements,
            solute,
            tuple(solvent.elements),
            waters,
            (
                "CYPHER exchangeable-solvent archive representative; "
                f"archive_index={int(index)}"
            ),
        )
        records.append(
            {
                "candidate": number,
                "archive_index": int(index),
                "objective_values": objective_values[index].tolist(),
                "xyz": str(target.relative_to(ROOT)),
            }
        )
    payload = {
        "schema": "matrix.seraph.exchangeable_archive_selection.v1",
        "case": CASE,
        "archive": str(ARCHIVE),
        "archive_size": len(population),
        "selection_mode": MODE,
        "reference": str(REFERENCE) if MODE == "reference-rmsd-audit" else None,
        "maximum_representatives": MAXIMUM_REPRESENTATIVES,
        "selected": records,
    }
    path = OUTPUT / "selection.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
