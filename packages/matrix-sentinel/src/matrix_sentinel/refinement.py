from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Mapping

import numpy as np
from matrix_cypher import (
    FastClusteringConfig,
    cluster_exploration_samples,
    conformer_rmsd,
    reduce_molecular_structural_ensemble,
    reduce_optimized_structure_records,
)
from matrix_core import atomic_json_write

from .features import KCAL_MOL_PER_HARTREE


def refine_conformer_archive_xtb(
    archive_path: Path | str,
    output_dir: Path | str,
    *,
    executable: str = "xtb",
    workers: int = 1,
    max_candidates: int = 32,
    energy_window_kcal_mol: float = 15.0,
    gfn: int = 2,
    charge: int = 0,
    multiplicity: int = 1,
    timeout: float | None = None,
    rmsd_threshold_angstrom: float = 0.25,
    rmsd_atom_indices: list[int] | None = None,
    equivalent_atom_groups: list[list[int]] | None = None,
    equivalent_fragment_groups: list[list[list[int]]] | None = None,
    molecules: list[Mapping[str, object]] | None = None,
    post_energy_window_kcal_mol: float | None = None,
    optimization_energy_window_kcal_mol: float | None = None,
    index_base: int = 1,
) -> Path:
    """Optimize selected archive members with xTB and cluster the resulting minima."""

    if workers <= 0 or max_candidates <= 0:
        raise ValueError("refinement workers and max_candidates must be positive")
    if (
        not np.isfinite(energy_window_kcal_mol)
        or energy_window_kcal_mol <= 0.0
        or not np.isfinite(rmsd_threshold_angstrom)
        or rmsd_threshold_angstrom <= 0.0
    ):
        raise ValueError("refinement energy and RMSD thresholds must be positive")
    archive_file = Path(archive_path).expanduser().resolve()
    payload = json.loads(archive_file.read_text(encoding="utf-8"))
    conformers = list(payload.get("conformers", []))
    if not conformers:
        raise ValueError("conformer archive is empty")
    conformers.sort(key=lambda item: float(item["physical_energy_hartree"]))
    minimum = float(conformers[0]["physical_energy_hartree"])
    ordered_pool = [
        item
        for item in conformers
        if (float(item["physical_energy_hartree"]) - minimum) * KCAL_MOL_PER_HARTREE
        <= energy_window_kcal_mol
    ]
    preoptimization_mapping: list[dict[str, object]] = []
    if molecules and ordered_pool:
        pre_reduction = reduce_optimized_structure_records(
            ordered_pool,
            molecules,
            rmsd_threshold_angstrom=rmsd_threshold_angstrom,
        )
        structurally_unique_pool = [dict(item) for item in pre_reduction.records]
        for raw_index, family in enumerate(pre_reduction.assignment):
            representative_index = pre_reduction.representative_indices[family]
            preoptimization_mapping.append(
                {
                    "raw_point_id": str(
                        ordered_pool[raw_index].get(
                            "point_id", f"candidate-{raw_index:06d}"
                        )
                    ),
                    "representative_point_id": str(
                        ordered_pool[representative_index].get(
                            "point_id", f"candidate-{representative_index:06d}"
                        )
                    ),
                    "family": int(family),
                }
            )
    else:
        structurally_unique_pool = [dict(item) for item in ordered_pool]
        preoptimization_mapping = [
            {
                "raw_point_id": str(
                    item.get("point_id", f"candidate-{index:06d}")
                ),
                "representative_point_id": str(
                    item.get("point_id", f"candidate-{index:06d}")
                ),
                "family": index,
            }
            for index, item in enumerate(ordered_pool)
        ]
    # The limit is applied after structural reduction, so a discarded label
    # permutation is backfilled by the next physically distinct candidate.
    selected = structurally_unique_pool[:max_candidates]
    # External-engine adapters resolve their working directory before
    # validating an explicitly supplied input path.  Resolve both here so a
    # caller may safely use either relative or absolute paths without the
    # relative path being joined to the work directory a second time.
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    def refine(index_and_record: tuple[int, Mapping[str, object]]) -> dict[str, object]:
        index, record = index_and_record
        return _refine_one_xtb(
            index,
            record,
            root=root,
            executable=executable,
            gfn=gfn,
            charge=charge,
            multiplicity=multiplicity,
            timeout=timeout,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(refine, enumerate(selected)))
    completed = [item for item in results if item["status"] == "completed"]
    completed.sort(key=lambda item: float(item["physical_energy_hartree"]))
    if molecules:
        reduction = reduce_optimized_structure_records(
            completed,
            molecules,
            rmsd_threshold_angstrom=rmsd_threshold_angstrom,
        )
        unique = [dict(item) for item in reduction.records]
        postoptimization_mapping = [
            {
                "raw_point_id": str(
                    completed[raw_index].get(
                        "point_id", f"optimized-{raw_index:06d}"
                    )
                ),
                "representative_point_id": str(
                    completed[reduction.representative_indices[family]].get(
                        "point_id",
                        f"optimized-{reduction.representative_indices[family]:06d}",
                    )
                ),
                "family": int(family),
            }
            for raw_index, family in enumerate(reduction.assignment)
        ]
    else:
        unique = []
        postoptimization_assignment: list[int] = []
        for candidate in completed:
            family = next(
                (
                    index
                    for index, existing in enumerate(unique)
                    if conformer_rmsd(
                        existing,
                        candidate,
                        atom_indices=rmsd_atom_indices,
                        equivalent_atom_groups=equivalent_atom_groups or (),
                        equivalent_fragment_groups=equivalent_fragment_groups or (),
                        index_base=index_base,
                    )
                    <= rmsd_threshold_angstrom
                ),
                None,
            )
            if family is None:
                family = len(unique)
                unique.append(candidate)
            postoptimization_assignment.append(family)
        postoptimization_mapping = []
        for raw_index, family in enumerate(postoptimization_assignment):
            representative = unique[family]
            postoptimization_mapping.append(
                {
                    "raw_point_id": str(
                        completed[raw_index].get(
                            "point_id", f"optimized-{raw_index:06d}"
                        )
                    ),
                    "representative_point_id": str(
                        representative.get(
                            "point_id", f"optimized-representative-{family:06d}"
                        )
                    ),
                    "family": family,
                }
            )
    post_window = (
        None
        if post_energy_window_kcal_mol is None
        else float(post_energy_window_kcal_mol)
    )
    if unique and post_window is not None:
        if not np.isfinite(post_window) or post_window <= 0.0:
            raise ValueError("postoptimization energy window must be positive")
        post_minimum = min(
            float(item["physical_energy_hartree"]) for item in unique
        )
        unique = [
            item
            for item in unique
            if (
                float(item["physical_energy_hartree"]) - post_minimum
            )
            * KCAL_MOL_PER_HARTREE
            <= post_window
        ]
    unique.sort(key=lambda item: float(item["physical_energy_hartree"]))
    for rank, candidate in enumerate(unique, start=1):
        candidate["rank"] = rank
    optimization_window = (
        None
        if optimization_energy_window_kcal_mol is None
        else float(optimization_energy_window_kcal_mol)
    )
    if optimization_window is not None and (
        not np.isfinite(optimization_window) or optimization_window <= 0.0
    ):
        raise ValueError("downstream optimization energy window must be positive")
    optimization_candidates = [dict(item) for item in unique]
    if unique and optimization_window is not None:
        post_minimum = float(unique[0]["physical_energy_hartree"])
        optimization_candidates = [
            dict(item)
            for item in unique
            if (
                float(item["physical_energy_hartree"]) - post_minimum
            )
            * KCAL_MOL_PER_HARTREE
            <= optimization_window
        ]
        for rank, candidate in enumerate(optimization_candidates, start=1):
            candidate["optimization_rank"] = rank
    output = root / "refined_archive.json"
    _write_json_atomic(
        output,
        {
            "schema": "matrix.sentinel.refined_conformer_archive.v1",
            "source_archive": str(archive_file.resolve()),
            "selection": {
                "requested": len(selected),
                "completed": len(completed),
                "unique": len(unique),
                "ordered_preoptimization_pool": len(ordered_pool),
                "permutation_unique_preoptimization_pool": len(
                    structurally_unique_pool
                ),
                "energy_window_kcal_mol": energy_window_kcal_mol,
                "post_energy_window_kcal_mol": post_window,
                "rmsd_threshold_angstrom": rmsd_threshold_angstrom,
                "permutation_aware": bool(molecules),
                "optimization_energy_window_kcal_mol": optimization_window,
                "optimization_eligible": len(optimization_candidates),
            },
            "preoptimization_raw_to_representative": preoptimization_mapping,
            "postoptimization_raw_to_representative": postoptimization_mapping,
            "conformers": unique,
            "optimization_candidates": optimization_candidates,
            "failed": [item for item in results if item["status"] != "completed"],
        },
    )
    return output


def select_exploration_candidates(
    ensemble_path: Path | str,
    request_path: Path | str,
    output_dir: Path | str,
    *,
    workers: int = 1,
) -> Path:
    """Select a pose-hybrid pool from a complete integrated exploration archive."""

    ensemble_file = Path(ensemble_path).expanduser().resolve()
    request_file = Path(request_path).expanduser().resolve()
    request = json.loads(request_file.read_text(encoding="utf-8"))
    selection = dict(
        dict(request.get("analysis", {})).get("candidate_selection", {})
    )
    maximum = int(selection.get("maximum_candidates", 32))
    energy_window = float(selection.get("energy_window_kcal_mol", 10.0))
    if maximum <= 0 or not np.isfinite(energy_window) or energy_window <= 0.0:
        raise ValueError("candidate-selection size and energy window must be positive")
    with np.load(ensemble_file, allow_pickle=False) as archive:
        values = np.asarray(archive["active_variable_values"], dtype=float)
        bounds = np.asarray(archive["bounds"], dtype=float)
        energy_kcal = np.asarray(archive["energy_kcal_per_mol"], dtype=float)
        structures = np.asarray(archive["coordinates_angstrom"], dtype=float)
        elements = tuple(str(item) for item in archive["elements"])
        violations = (
            np.asarray(archive["constraint_violation"], dtype=float)
            if "constraint_violation" in archive.files
            else np.zeros(len(values), dtype=float)
        )
        objective_key = (
            "objective_loss_values"
            if "objective_loss_values" in archive.files
            else "objective_values"
            if "objective_values" in archive.files
            else None
        )
        objectives = (
            np.asarray(archive[objective_key], dtype=float)
            if objective_key is not None
            else None
        )
        periodic = (
            tuple(int(item) for item in archive["periodic_indices"].reshape(-1))
            if "periodic_indices" in archive.files
            else ()
        )
        rotations = (
            tuple(
                tuple(int(item) for item in row)
                for row in np.asarray(
                    archive["rotation_blocks"], dtype=int
                ).reshape(-1, 3)
            )
            if "rotation_blocks" in archive.files
            else ()
        )
    feasible = violations <= 0.0
    if not np.any(feasible):
        raise ValueError("exploration archive contains no feasible structure")
    minimum = float(np.min(energy_kcal[feasible]))
    eligible = feasible & (energy_kcal - minimum <= energy_window)
    source_indices = np.flatnonzero(eligible)
    molecules = [
        dict(item)
        for item in request.get("molecules", [])
        if isinstance(item, Mapping)
    ]
    rmsd_threshold = float(
        selection.get("rmsd_threshold_angstrom", 0.35)
    )
    if not np.isfinite(rmsd_threshold) or rmsd_threshold <= 0.0:
        raise ValueError("candidate-selection RMSD threshold must be positive")
    if molecules:
        structural = reduce_molecular_structural_ensemble(
            elements,
            structures,
            energy_kcal,
            molecules,
            eligible_mask=eligible,
            rmsd_threshold_angstrom=rmsd_threshold,
        )
        unique_source_indices = structural.representative_indices
        assignment = structural.assignment
    else:
        unique_source_indices = source_indices
        assignment = np.full(len(values), -1, dtype=int)
        assignment[source_indices] = np.arange(len(source_indices), dtype=int)
    analysis = cluster_exploration_samples(
        values[unique_source_indices],
        bounds,
        energy_kcal[unique_source_indices],
        sampler=str(request.get("sampler", "GENETIC_ALGORITHM")),
        objectives=(
            objectives[unique_source_indices] if objectives is not None else None
        ),
        periodic_indices=periodic,
        rotation_blocks=rotations,
        maximum_representatives=maximum,
        config=FastClusteringConfig(workers=int(workers)),
    )
    chosen = unique_source_indices[analysis.selected_sample_indices]
    records = []
    for rank, index in enumerate(chosen, start=1):
        records.append(
            {
                "rank": rank,
                "point_id": f"sample-{int(index):06d}",
                "sample_index": int(index),
                "atoms": list(elements),
                "coordinates_angstrom": structures[index].tolist(),
                "physical_energy_hartree": float(
                    energy_kcal[index] / KCAL_MOL_PER_HARTREE
                ),
                "active_variables": values[index].tolist(),
                "objective_losses": (
                    objectives[index].tolist() if objectives is not None else []
                ),
            }
        )
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = root / "candidate_archive.json"
    selected_rank = {
        int(sample_index): rank
        for rank, sample_index in enumerate(chosen, start=1)
    }
    ordered_rank_by_index = np.full(len(values), -1, dtype=int)
    ordered_indices = source_indices[
        np.argsort(energy_kcal[source_indices], kind="stable")
    ]
    ordered_rank_by_index[ordered_indices] = np.arange(
        1, len(ordered_indices) + 1
    )
    raw_pool = []
    for index in range(len(values)):
        family = int(assignment[index])
        representative = (
            int(unique_source_indices[family])
            if family >= 0 and family < len(unique_source_indices)
            else None
        )
        raw_pool.append(
            {
                "point_id": f"sample-{index:06d}",
                "sample_index": index,
                "ordered_rank": (
                    int(ordered_rank_by_index[index])
                    if eligible[index]
                    else None
                ),
                "feasible": bool(feasible[index]),
                "within_energy_window": bool(eligible[index]),
                "permutation_family": family if family >= 0 else None,
                "representative_sample_index": representative,
                "representative_point_id": (
                    f"sample-{representative:06d}"
                    if representative is not None
                    else None
                ),
                "selected_rank": (
                    selected_rank.get(representative)
                    if representative is not None
                    else None
                ),
            }
        )
    _write_json_atomic(
        output,
        {
            "schema": "matrix.sentinel.pose_hybrid_candidate_archive.v1",
            "source_ensemble": str(ensemble_file),
            "source_request": str(request_file),
            "selection": {
                "method": "pose_hybrid",
                "archive_size": int(len(values)),
                "feasible_size": int(np.count_nonzero(feasible)),
                "energy_window_size": int(len(source_indices)),
                "ordered_count": int(len(source_indices)),
                "permutation_unique_count": int(len(unique_source_indices)),
                "energy_window_kcal_mol": energy_window,
                "maximum_candidates": maximum,
                "selected_candidates": len(records),
                "prelimit_permutation_aware": bool(molecules),
                "rmsd_threshold_angstrom": rmsd_threshold,
                "pareto_size_in_window": int(
                    len(analysis.pareto_sample_indices)
                ),
            },
            "raw_pool": raw_pool,
            "conformers": records,
        },
    )
    return output


def refine_exploration_archive_xtb(
    ensemble_path: Path | str,
    request_path: Path | str,
    output_dir: Path | str,
    *,
    executable: str = "xtb",
    workers: int = 1,
    timeout: float | None = None,
) -> Path:
    """Run the general SENTINEL pose-hybrid → GFN2-xTB refinement protocol."""

    request_file = Path(request_path).expanduser().resolve()
    request = json.loads(request_file.read_text(encoding="utf-8"))
    analysis = dict(request.get("analysis", {}))
    refinement = dict(analysis.get("gfn2_refinement", {}))
    selection = dict(analysis.get("candidate_selection", {}))
    optimization_selection = dict(
        analysis.get("l0_candidate_selection", {})
    )
    candidate_archive = select_exploration_candidates(
        ensemble_path,
        request_file,
        Path(output_dir) / "selected_candidates",
        workers=workers,
    )
    molecules = [
        dict(item)
        for item in request.get("molecules", [])
        if isinstance(item, Mapping)
    ]
    total_charge = sum(
        int(item.get("count", 1)) * int(item.get("charge", 0))
        for item in molecules
    )
    nonsinglets = [
        int(item.get("multiplicity", 1))
        for item in molecules
        for _copy in range(int(item.get("count", 1)))
        if int(item.get("multiplicity", 1)) != 1
    ]
    if len(nonsinglets) > 1:
        raise ValueError(
            "multiple open-shell fragments require an explicit total multiplicity"
        )
    multiplicity = nonsinglets[0] if nonsinglets else 1
    return refine_conformer_archive_xtb(
        candidate_archive,
        Path(output_dir) / "postoptimization",
        executable=executable,
        workers=workers,
        max_candidates=int(refinement.get("maximum_candidates", 32)),
        energy_window_kcal_mol=float(
            selection.get("energy_window_kcal_mol", 10.0)
        ),
        gfn=2,
        charge=total_charge,
        multiplicity=multiplicity,
        timeout=timeout,
        rmsd_threshold_angstrom=float(
            refinement.get(
                "postoptimization_rmsd_threshold_angstrom", 0.30
            )
        ),
        molecules=molecules,
        post_energy_window_kcal_mol=float(
            refinement["energy_window_kcal_mol"]
        )
        if bool(refinement.get("apply_postoptimization_energy_window", False))
        and "energy_window_kcal_mol" in refinement
        else None,
        optimization_energy_window_kcal_mol=float(
            optimization_selection["energy_window_kcal_mol"]
        )
        if bool(
            optimization_selection.get("apply_gfn2_energy_window", False)
        )
        and "energy_window_kcal_mol" in optimization_selection
        else None,
    )


def _refine_one_xtb(
    index: int,
    record: Mapping[str, object],
    *,
    root: Path,
    executable: str,
    gfn: int,
    charge: int,
    multiplicity: int,
    timeout: float | None,
) -> dict[str, object]:
    from matrix_xtb import (
        read_xtb_output_geometry,
        run_xtb_job,
        summarize_xtb_output,
        write_xtb_point_input,
    )

    point_id = str(record.get("point_id", f"candidate-{index}"))
    workdir = root / f"candidate_{index:04d}"
    workdir.mkdir(parents=True, exist_ok=True)
    input_path = write_xtb_point_input(
        workdir / "xtb.xyz",
        tuple(str(atom) for atom in record["atoms"]),
        record["coordinates_angstrom"],
        charge=charge,
        multiplicity=multiplicity,
    )
    options = ["--gfn", str(int(gfn)), "--opt"]
    if charge:
        options.extend(("--chrg", str(charge)))
    if multiplicity > 1:
        options.extend(("--uhf", str(multiplicity - 1)))
    run = run_xtb_job(
        workdir,
        executable=executable,
        input_path=input_path,
        timeout=timeout,
        env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        extra_args=options,
    )
    if run.success is not True:
        return {
            "point_id": point_id,
            "status": "failed",
            "message": run.message,
        }
    optimized_path = workdir / "xtbopt.xyz"
    if not optimized_path.is_file():
        return {
            "point_id": point_id,
            "status": "failed",
            "message": "xTB optimization produced no xtbopt.xyz",
        }
    summary = summarize_xtb_output(run.output_path, geometry=optimized_path)
    geometry = read_xtb_output_geometry(run.output_path, geometry=optimized_path)
    if summary.final_energy_hartree is None:
        return {
            "point_id": point_id,
            "status": "failed",
            "message": "xTB optimization output contains no final energy",
        }
    return {
        "point_id": point_id,
        "source_point_id": point_id,
        "status": "completed",
        "atoms": list(geometry.atoms),
        "coordinates_angstrom": geometry.coordinates_angstrom.tolist(),
        "physical_energy_hartree": float(summary.final_energy_hartree),
        "source_energy_hartree": record.get("physical_energy_hartree"),
        "workdir": str(workdir),
        "backend": f"GFN{gfn}-xTB --opt",
    }


def _write_json_atomic(path: Path, payload: object) -> None:
    atomic_json_write(path, payload, allow_nan=False)
