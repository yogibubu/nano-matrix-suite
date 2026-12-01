"""SERAPH ensemble placement for imidazole and uracil microsolvates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_seraph import (  # noqa: E402
    SeraphBuilder,
    SeraphRequest,
    resident_solvent_template,
)


CASES = {"imidazole": 3, "uracil": 5}
SEEDS = tuple(range(73001, 73065))
FAMILIES_PER_COUNT = 3


def _solute_path(name: str) -> Path:
    return (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
        / f"{name}.xyz"
    )


def _observables_path(name: str) -> Path:
    return (
        ROOT
        / "benchmarks/seraph/microsolvation"
        / f"{name}_cm5_mayer.json"
    )


def _bonded_hydrogens(
    elements: tuple[str, ...], coordinates: np.ndarray
) -> tuple[tuple[int, int], ...]:
    pairs = []
    for hydrogen, symbol in enumerate(elements):
        if symbol != "H":
            continue
        distances = np.linalg.norm(coordinates - coordinates[hydrogen], axis=1)
        candidates = [
            atom
            for atom, other in enumerate(elements)
            if other in {"N", "O"}
            and atom != hydrogen
            and distances[atom] < 1.35
        ]
        if candidates:
            pairs.append((min(candidates, key=lambda atom: distances[atom]), hydrogen))
    return tuple(pairs)


def _hydration_signature(
    elements: tuple[str, ...],
    solute: np.ndarray,
    waters: np.ndarray,
) -> tuple[str, ...]:
    donors = _bonded_hydrogens(elements, solute)
    acceptors = tuple(
        index
        for index, symbol in enumerate(elements)
        if symbol in {"N", "O"}
        and all(heavy != index for heavy, _hydrogen in donors)
    )
    labels = []
    for water in waters:
        candidates: list[tuple[float, str]] = []
        for heavy, hydrogen in donors:
            distance = float(np.linalg.norm(water[0] - solute[hydrogen]))
            angle = _angle_degrees(
                solute[heavy] - solute[hydrogen],
                water[0] - solute[hydrogen],
            )
            if distance <= 2.50 and angle >= 120.0:
                candidates.append(
                    (
                        distance,
                        f"donor:{elements[heavy]}{heavy + 1}-H{hydrogen + 1}",
                    )
                )
        for acceptor in acceptors:
            for hydrogen in (1, 2):
                distance = float(np.linalg.norm(water[hydrogen] - solute[acceptor]))
                angle = _angle_degrees(
                    water[0] - water[hydrogen],
                    solute[acceptor] - water[hydrogen],
                )
                if distance <= 2.50 and angle >= 120.0:
                    candidates.append(
                        (distance, f"acceptor:{elements[acceptor]}{acceptor + 1}")
                    )
        labels.append(min(candidates)[1] if candidates else "water-network")
    return tuple(sorted(labels))


def _angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1.0e-14:
        return 0.0
    cosine = float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _oxygen_rmsd(left: np.ndarray, right: np.ndarray) -> float:
    left_oxygen = left[:, 0]
    right_oxygen = right[:, 0]
    cost = (
        np.linalg.norm(
            left_oxygen[:, None, :] - right_oxygen[None, :, :], axis=2
        )
        ** 2
    )
    rows, columns = linear_sum_assignment(cost)
    return float(np.sqrt(np.mean(cost[rows, columns])))


def _write_xyz(
    path: Path,
    elements: tuple[str, ...],
    solute: np.ndarray,
    waters: np.ndarray,
    comment: str,
) -> None:
    all_elements = elements + ("O", "H", "H") * len(waters)
    coordinates = np.vstack((solute, waters.reshape(-1, 3)))
    lines = [str(len(all_elements)), comment]
    lines.extend(
        f"{symbol:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for symbol, xyz in zip(all_elements, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bonds(elements: tuple[str, ...], coordinates: np.ndarray):
    for left in range(len(elements)):
        left_radius = covalent_radius(atomic_number(elements[left]) or 0) or 0.75
        for right in range(left):
            right_radius = (
                covalent_radius(atomic_number(elements[right]) or 0) or 0.75
            )
            if np.linalg.norm(coordinates[left] - coordinates[right]) <= 1.22 * (
                left_radius + right_radius
            ):
                yield left, right


def _draw_sequences(
    records: dict[str, list[dict[str, object]]],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(15, 6.8))
    panel = 1
    colors = {"C": "#444444", "N": "#3156a4", "O": "#c9362b", "H": "#dddddd"}
    sizes = {"C": 55, "N": 65, "O": 70, "H": 22}
    for name in ("imidazole", "uracil"):
        elements, solute, _comment = read_xyz_atoms_coords(_solute_path(name))
        for item in records[name]:
            waters = np.asarray(item["waters_angstrom"], dtype=float)
            all_elements = tuple(elements) + ("O", "H", "H") * len(waters)
            coordinates = np.vstack((solute, waters.reshape(-1, 3)))
            axis = figure.add_subplot(2, 5, panel, projection="3d")
            for left, right in _bonds(all_elements, coordinates):
                segment = coordinates[[left, right]]
                axis.plot(
                    segment[:, 0],
                    segment[:, 1],
                    segment[:, 2],
                    color="#777777",
                    linewidth=1.2,
                    zorder=1,
                )
            for symbol in ("C", "N", "O", "H"):
                indices = [
                    index for index, value in enumerate(all_elements) if value == symbol
                ]
                axis.scatter(
                    coordinates[indices, 0],
                    coordinates[indices, 1],
                    coordinates[indices, 2],
                    s=sizes[symbol],
                    c=colors[symbol],
                    edgecolors="#222222",
                    linewidths=0.25,
                    depthshade=True,
                    zorder=2,
                )
            for water_index, oxygen in enumerate(waters[:, 0], start=1):
                axis.text(*oxygen, f"W{water_index}", fontsize=7)
            axis.set_title(f"{name}·(H$_2$O)$_{{{len(waters)}}}$", fontsize=10)
            axis.view_init(elev=24, azim=-58)
            axis.set_axis_off()
            axis.set_box_aspect((1.0, 1.0, 0.75))
            panel += 1
        if name == "imidazole":
            panel = 6
    figure.suptitle(
        "SERAPH conserved-lineage hydration structures (64-seed ensemble)",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run(output_directory: Path) -> dict[str, object]:
    output_directory.mkdir(parents=True, exist_ok=True)
    solvent = resident_solvent_template("water")
    result: dict[str, object] = {
        "schema": "matrix.seraph.microsolvation_ensemble.v1",
        "protocol": {
            "seeds": [SEEDS[0], SEEDS[-1]],
            "seed_count": len(SEEDS),
            "quality": "complete",
            "candidates_per_step": 1536,
            "placement_policy": "charge-guided",
            "guided_candidate_fraction": 0.75,
            "boundary": "vacuum NPBC",
            "families_per_water_count": FAMILIES_PER_COUNT,
            "family_separation": "hydration-site signature then 0.75 A permutation-invariant oxygen RMSD",
        },
        "cases": {},
    }
    figure_records: dict[str, list[dict[str, object]]] = {}
    for name, maximum_count in CASES.items():
        solute_elements, solute_coordinates, _comment = read_xyz_atoms_coords(
            _solute_path(name)
        )
        observables = json.loads(
            _observables_path(name).read_text(encoding="utf-8")
        )
        charges = np.asarray(observables["cm5_charges_e"], dtype=float)
        candidates: dict[int, list[dict[str, object]]] = {
            count: [] for count in range(1, maximum_count + 1)
        }
        for seed in SEEDS:
            build = SeraphBuilder(
                SeraphRequest(
                    solute_elements=tuple(solute_elements),
                    solute_coordinates_angstrom=solute_coordinates,
                    solute_charges_e=charges,
                    solvent=solvent,
                    target_count=maximum_count,
                    quality="complete",
                    candidates_per_step=1536,
                    placement_policy="charge-guided",
                    guided_candidate_fraction=0.75,
                    vacuum_search=True,
                    seed=seed,
                    compute_backend="cpu",
                    print_level="low",
                )
            ).build()
            waters = np.asarray(build.solvent_coordinates_angstrom, dtype=float)
            for count in candidates:
                steps = build.steps[:count]
                candidates[count].append(
                    {
                        "seed": seed,
                        "physical_interaction_kcal_per_mol": float(
                            sum(step.interaction_kcal_per_mol for step in steps)
                        ),
                        "overlap_penalty_kcal_per_mol": float(
                            sum(
                                step.accepted_score - step.interaction_kcal_per_mol
                                for step in steps
                            )
                        ),
                        "waters_angstrom": waters[:count].copy(),
                        "signature": _hydration_signature(
                            tuple(solute_elements),
                            solute_coordinates,
                            waters[:count],
                        ),
                    }
                )
        case_directory = output_directory / name
        case_directory.mkdir(parents=True, exist_ok=True)
        count_records = []
        selected_by_count: dict[int, list[dict[str, object]]] = {}
        for count, pool in candidates.items():
            pool.sort(
                key=lambda item: (
                    float(item["physical_interaction_kcal_per_mol"])
                    + float(item["overlap_penalty_kcal_per_mol"])
                )
            )
            signature_winners: list[dict[str, object]] = []
            seen_signatures: set[tuple[str, ...]] = set()
            for item in pool:
                signature = tuple(item["signature"])
                if signature not in seen_signatures:
                    signature_winners.append(item)
                    seen_signatures.add(signature)
            winner_ids = {id(item) for item in signature_winners}
            ordered = signature_winners + [
                item for item in pool if id(item) not in winner_ids
            ]
            selected: list[dict[str, object]] = []
            for item in ordered:
                waters = np.asarray(item["waters_angstrom"], dtype=float)
                if all(
                    _oxygen_rmsd(
                        waters, np.asarray(other["waters_angstrom"], dtype=float)
                    )
                    >= 0.75
                    for other in selected
                ):
                    selected.append(item)
                if len(selected) == FAMILIES_PER_COUNT:
                    break
            selected_by_count[count] = selected
            families = []
            for rank, item in enumerate(selected, start=1):
                waters = np.asarray(item["waters_angstrom"], dtype=float)
                xyz_name = f"{name}_{count}w_family_{rank}.xyz"
                _write_xyz(
                    case_directory / xyz_name,
                    tuple(solute_elements),
                    solute_coordinates,
                    waters,
                    (
                        f"SERAPH {name} + {count} waters; family {rank}; "
                        f"seed {item['seed']}; signature {','.join(item['signature'])}"
                    ),
                )
                coordinate_hash = hashlib.sha256(
                    np.asarray(waters, dtype="<f8").tobytes()
                ).hexdigest()
                families.append(
                    {
                        "rank": rank,
                        "seed": int(item["seed"]),
                        "signature": list(item["signature"]),
                        "physical_interaction_kcal_per_mol": float(
                            item["physical_interaction_kcal_per_mol"]
                        ),
                        "overlap_penalty_kcal_per_mol": float(
                            item["overlap_penalty_kcal_per_mol"]
                        ),
                        "water_oxygen_positions_angstrom": waters[:, 0].tolist(),
                        "coordinate_sha256": coordinate_hash,
                        "xyz": str(Path(name) / xyz_name),
                    }
                )
            count_records.append({"water_count": count, "families": families})
        lineage_seed = int(selected_by_count[maximum_count][0]["seed"])
        lineage_records = []
        for count in range(1, maximum_count + 1):
            lineage = next(
                item
                for item in candidates[count]
                if int(item["seed"]) == lineage_seed
            )
            lineage_records.append(
                {
                    "water_count": count,
                    "seed": lineage_seed,
                    "physical_interaction_kcal_per_mol": float(
                        lineage["physical_interaction_kcal_per_mol"]
                    ),
                    "overlap_penalty_kcal_per_mol": float(
                        lineage["overlap_penalty_kcal_per_mol"]
                    ),
                    "waters_angstrom": np.asarray(
                        lineage["waters_angstrom"], dtype=float
                    ).tolist(),
                }
            )
        result["cases"][name] = {
            "maximum_water_count": maximum_count,
            "solute_geometry": str(_solute_path(name).relative_to(ROOT)),
            "observables": str(_observables_path(name).relative_to(ROOT)),
            "water_counts": count_records,
            "displayed_lineage": {
                "seed": lineage_seed,
                "selection": (
                    "prefixes of the rank-1 maximum-count trajectory; "
                    "earlier waters are exactly conserved"
                ),
                "water_counts": lineage_records,
            },
        }
        figure_records[name] = lineage_records
    figure_path = output_directory / "microsolvation_sequences.png"
    _draw_sequences(figure_records, figure_path)
    result["figure"] = str(figure_path.relative_to(ROOT))
    return result


def main() -> None:
    output = ROOT / "benchmarks/seraph/microsolvation"
    result = run(output)
    path = output / "results.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(path)


if __name__ == "__main__":
    main()
