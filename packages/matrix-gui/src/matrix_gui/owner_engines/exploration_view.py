"""KEYMAKER adapter for sampler-neutral SENTINEL/CYPHER exploration views."""

from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import sys
from typing import Mapping

import numpy as np
from matrix_cypher import (
    FastClusteringConfig,
    cluster_exploration_samples,
)
from matrix_sentinel import (
    GeneticCoordinateSpec,
    recommend_genetic_search,
)


def exploration_preview(payload: Mapping[str, object]) -> dict[str, object]:
    """Validate a proposed GA/MC/MD setup and return a compact cost preview."""

    sampler = _sampler(payload.get("sampler", "GENETIC_ALGORITHM"))
    if sampler != "GENETIC_ALGORITHM":
        steps = int(payload.get("steps", 10000))
        walkers = int(payload.get("walkers", 1))
        variable_count = int(payload.get("collective_variable_count", 0))
        enhanced_sampling = (
            str(payload.get("enhanced_sampling", "none"))
            .strip()
            .lower()
            .replace("_", "-")
        )
        allowed = (
            {"none", "umbrella"}
            if sampler == "MONTE_CARLO"
            else {"none", "umbrella", "well-tempered-metadynamics"}
        )
        if steps < 1 or walkers < 1 or variable_count < 0:
            raise ValueError("steps, walkers, or collective-variable count are invalid")
        if enhanced_sampling not in allowed:
            raise ValueError("enhanced-sampling method is incompatible with this sampler")
        if enhanced_sampling != "none" and variable_count < 1:
            raise ValueError("enhanced sampling needs at least one collective variable")
        return {
            "sampler": sampler,
            "profile": "trajectory",
            "maximum_evaluations": steps * walkers,
            "population_size": walkers,
            "generations": steps,
            "islands": 1,
            "analysis_backend": "CYPHER",
            "collective_variable_contract": "shared",
            "collective_variable_count": variable_count,
            "enhanced_sampling": enhanced_sampling,
        }
    torsions = int(payload.get("torsions", 0))
    rings = int(payload.get("rings", 0))
    pose_blocks = int(payload.get("pose_blocks", 0))
    objective_count = int(payload.get("objective_count", 2))
    if min(torsions, rings, pose_blocks) < 0 or objective_count < 1:
        raise ValueError("coordinate counts must be non-negative and objectives positive")
    specs = [
        GeneticCoordinateSpec(f"torsion-{index}", family="torsion", periodic=True)
        for index in range(torsions)
    ]
    specs.extend(
        GeneticCoordinateSpec(f"ring-{index}", family="ring")
        for index in range(rings)
    )
    for block in range(pose_blocks):
        specs.extend(
            GeneticCoordinateSpec(
                f"pose-{block}-{axis}",
                family="fragment-translation" if axis < 3 else "fragment-rotation",
                block=f"pose-{block}",
            )
            for axis in range(6)
        )
    preset = recommend_genetic_search(specs, objective_count=objective_count)
    return {
        "sampler": sampler,
        "profile": preset.profile,
        "family": preset.family,
        "maximum_evaluations": preset.maximum_evaluations,
        "population_size": preset.population_size,
        "offspring_size": preset.offspring_size,
        "generations": preset.generations,
        "islands": preset.islands,
        "migration_interval": preset.migration_interval,
        "migration_size": preset.migration_size,
        "analysis_backend": "CYPHER",
        "collective_variable_contract": "shared",
        "collective_variable_count": objective_count,
        "enhanced_sampling": "pareto",
        "decision_path": list(preset.decision_path),
    }


def analyze_exploration_archive(
    path: str | Path,
    *,
    maximum_representatives: int = 32,
    workers: int = 1,
) -> dict[str, object]:
    """Load a compact sampler archive and prepare one common visual summary."""

    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".npz":
        raise ValueError("exploration archive must be an existing .npz file")
    with np.load(source, allow_pickle=False) as archive:
        values = _required_array(
            archive, ("active_variable_values", "variable_values"), ndim=2
        )
        bounds = _required_array(archive, ("bounds", "variable_bounds"), ndim=2)
        energy = _required_array(
            archive,
            (
                "energy_kcal_per_mol",
                "generation_energy_kcal_per_mol",
                "sample_energy_kcal_per_mol",
            ),
            ndim=1,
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
            tuple(int(value) for value in archive["periodic_indices"].reshape(-1))
            if "periodic_indices" in archive.files
            else ()
        )
        rotations = (
            tuple(
                tuple(int(value) for value in row)
                for row in np.asarray(archive["rotation_blocks"], dtype=int).reshape(-1, 3)
            )
            if "rotation_blocks" in archive.files
            else ()
        )
        signatures = (
            np.asarray(archive["partition_signatures"])
            if "partition_signatures" in archive.files
            else None
        )
        sampler = (
            str(archive["sampler"].item())
            if "sampler" in archive.files
            else "GENETIC_ALGORITHM"
        )
        structure_key = next(
            (
                key
                for key in (
                    "coordinates_angstrom",
                    "cartesian_coordinates_angstrom",
                    "solute_coordinates_angstrom",
                )
                if key in archive.files
            ),
            None,
        )
        structures = (
            np.asarray(archive[structure_key], dtype=float)
            if structure_key is not None
            else None
        )
        element_key = next(
            (key for key in ("elements", "solute_elements") if key in archive.files),
            None,
        )
        elements = (
            tuple(str(value) for value in archive[element_key])
            if element_key is not None
            else ()
        )
        constraint_violation = (
            np.asarray(archive["constraint_violation"], dtype=float).reshape(-1)
            if "constraint_violation" in archive.files
            else np.zeros(len(values), dtype=float)
        )
        structural_archive = (
            {
                "representative_indices": np.asarray(
                    archive["structural_representative_indices"], dtype=int
                ).reshape(-1),
                "populations": np.asarray(
                    archive["structural_populations"], dtype=int
                ).reshape(-1),
                "partition_signatures": np.asarray(
                    archive["structural_partition_signatures"], dtype=int
                ),
                "threshold": float(
                    archive["structural_rmsd_threshold_angstrom"].item()
                ),
            }
            if {
                "structural_representative_indices",
                "structural_populations",
                "structural_partition_signatures",
                "structural_rmsd_threshold_angstrom",
            }.issubset(archive.files)
            else None
        )
    original_sample_count = len(values)
    if (
        len(constraint_violation) != original_sample_count
        or np.any(~np.isfinite(constraint_violation))
        or np.any(constraint_violation < 0.0)
    ):
        raise ValueError("exploration constraint violations are inconsistent")
    feasible = constraint_violation <= 0.0
    if not np.any(feasible):
        raise ValueError("exploration archive contains no NPBC-feasible samples")
    source_indices = np.flatnonzero(feasible)
    values = values[feasible]
    energy = energy[feasible]
    if objectives is not None:
        objectives = objectives[feasible]
    if signatures is not None:
        signatures = signatures[feasible]
    if structures is not None:
        structures = structures[feasible]
    if structures is not None:
        if structures.ndim != 3 or structures.shape[0] != len(values) or structures.shape[2] != 3:
            raise ValueError("exploration Cartesian structures must be sample-by-atom-by-3")
        if structures.shape[1] != len(elements) or np.any(~np.isfinite(structures)):
            raise ValueError("exploration Cartesian structures and elements are inconsistent")
    feasible_sample_count = len(values)
    structural_reduction = _sentinel_structural_reduction(
        structural_archive,
        source_indices,
        original_sample_count,
    )
    structural_populations = np.ones(len(values), dtype=int)
    if structural_reduction is not None:
        representatives = structural_reduction["representative_indices"]
        structural_populations = structural_reduction["populations"]
        values = values[representatives]
        energy = energy[representatives]
        source_indices = source_indices[representatives]
        if objectives is not None:
            objectives = objectives[representatives]
        if signatures is not None:
            signatures = signatures[representatives]
        topology_signatures = structural_reduction["topology_signatures"][
            representatives
        ]
        signatures = (
            topology_signatures
            if signatures is None
            else np.column_stack((signatures, topology_signatures))
        )
        if structures is not None:
            structures = structures[representatives]
    result = cluster_exploration_samples(
        values,
        bounds,
        energy,
        sampler=_sampler(sampler),
        objectives=objectives,
        partition_signatures=signatures,
        periodic_indices=periodic,
        rotation_blocks=rotations,
        maximum_representatives=int(maximum_representatives),
        config=FastClusteringConfig(workers=int(workers)),
    )
    projection = _two_dimensional_projection(result.descriptor_matrix)
    maximum_points = 2500
    display_indices = np.linspace(
        0,
        len(values) - 1,
        min(len(values), maximum_points),
        dtype=int,
    )
    selected = {
        int(source_indices[int(value)]) for value in result.selected_sample_indices
    }
    pareto = {
        int(source_indices[int(value)]) for value in result.pareto_sample_indices
    }
    cluster_populations = np.bincount(
        result.clustering.frame_labels,
        weights=structural_populations,
        minlength=len(result.clustering.populations),
    ).astype(int)
    return {
        "source": str(source),
        "sampler": result.sampler,
        "sample_count": original_sample_count,
        "feasible_sample_count": feasible_sample_count,
        "constraint_rejected_sample_count": int(np.count_nonzero(~feasible)),
        "structurally_unique_count": len(values),
        "structural_duplicate_count": feasible_sample_count - len(values),
        "structural_reduction": (
            {
                "method": "permutation-aware-heavy-atom-rmsd",
                "preserves_hydrogen_bond_topology": True,
                "rmsd_threshold_angstrom": structural_reduction["threshold"],
                "owner": "CYPHER-preclustering-stage",
            }
            if structural_reduction is not None
            else {"method": "disabled-no-sentinel-structural-archive"}
        ),
        "cluster_count": len(result.clustering.populations),
        "pareto_count": len(result.pareto_sample_indices),
        "selected_count": len(result.selected_sample_indices),
        "selected_sample_indices": source_indices[
            result.selected_sample_indices
        ].tolist(),
        "medoid_sample_indices": (
            source_indices[result.clustering.representative_frame_indices].tolist()
        ),
        "cluster_populations": cluster_populations.tolist(),
        "medoids": [
            {
                "cluster": int(cluster),
                "sample_index": int(source_indices[int(sample)]),
                "population": int(cluster_populations[cluster]),
                "energy": float(energy[sample]),
                "depiction_svg": (
                    _structure_svg(elements, structures[sample])
                    if structures is not None
                    else ""
                ),
                "elements": list(elements) if structures is not None else [],
                "coordinates_angstrom": (
                    structures[sample].tolist() if structures is not None else []
                ),
            }
            for cluster, sample in enumerate(
                result.clustering.representative_frame_indices
            )
        ],
        "points": [
            {
                "index": int(source_indices[int(index)]),
                "x": float(projection[index, 0]),
                "y": float(projection[index, 1]),
                "cluster": int(result.clustering.frame_labels[index]),
                "energy": float(energy[index]),
                "selected": int(source_indices[int(index)]) in selected,
                "pareto": int(source_indices[int(index)]) in pareto,
            }
            for index in display_indices
        ],
        "analysis_backend": "CYPHER",
    }


def _sentinel_structural_reduction(
    archive: dict[str, object] | None,
    feasible_source_indices: np.ndarray,
    sample_count: int,
) -> dict[str, object] | None:
    """Validate and map SENTINEL's final archive stage into feasible-local indices."""

    if archive is None:
        return None
    source_representatives = np.asarray(
        archive["representative_indices"], dtype=int
    ).reshape(-1)
    populations = np.asarray(archive["populations"], dtype=int).reshape(-1)
    all_signatures = np.asarray(archive["partition_signatures"], dtype=int)
    if (
        len(source_representatives) == 0
        or len(populations) != len(source_representatives)
        or np.any(source_representatives < 0)
        or np.any(source_representatives >= sample_count)
        or all_signatures.ndim != 2
        or len(all_signatures) != sample_count
        or np.any(populations < 1)
    ):
        raise ValueError("SENTINEL structural-reduction archive is inconsistent")
    lookup = {
        int(source_index): local_index
        for local_index, source_index in enumerate(feasible_source_indices)
    }
    if any(int(index) not in lookup for index in source_representatives):
        raise ValueError("SENTINEL selected an infeasible structural representative")
    representatives = np.asarray(
        [lookup[int(index)] for index in source_representatives],
        dtype=int,
    )
    return {
        "representative_indices": representatives,
        "populations": populations,
        "topology_signatures": all_signatures[feasible_source_indices],
        "threshold": float(archive["threshold"]),
    }


def launch_dynamics_exploration(payload: Mapping[str, object]) -> dict[str, object]:
    """Launch the executable MIFUNE runner from the KEYMAKER window."""

    if _sampler(payload.get("sampler", "")) != "MOLECULAR_DYNAMICS":
        raise ValueError("the direct launcher currently owns molecular dynamics only")
    initial = _existing_path(payload.get("initial_state"), label="initial-state NPZ")
    config = _existing_path(payload.get("config"), label="dynamics JSON config")
    output = Path(str(payload.get("output", ""))).expanduser().resolve()
    factory = str(payload.get("evaluator_factory", "")).strip()
    resume = bool(payload.get("resume", False))
    overwrite = bool(payload.get("overwrite", False))
    if not factory or ":" not in factory:
        raise ValueError("evaluator_factory must have the form module:callable")
    if not output.name or output.suffix.lower() != ".npz":
        raise ValueError("dynamics output must be an .npz path")
    if output.exists() and not (overwrite or resume):
        raise FileExistsError(f"refusing to overwrite existing trajectory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(output.suffix + ".log")
    checkpoint = output.with_suffix(output.suffix + ".checkpoint.json")
    status = output.with_suffix(output.suffix + ".job.json")
    command = [
        sys.executable,
        "-m",
        "matrix_mifune.cli",
        "run",
        str(initial),
        str(output),
        "--config",
        str(config),
        "--evaluator-factory",
        factory,
        "--checkpoint",
        str(checkpoint),
    ]
    if resume:
        command.append("--resume")
    with log.open("ab") as stream:
        process = subprocess.Popen(
            command,
            cwd=output.parent,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    record = {
        "schema": "matrix.keymaker.dynamics_job.v1",
        "pid": process.pid,
        "sampler": "MOLECULAR_DYNAMICS",
        "command": command,
        "initial_state": str(initial),
        "config": str(config),
        "output": str(output),
        "checkpoint": str(checkpoint),
        "log": str(log),
        "status": "running",
    }
    status.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record


def _sampler(value: object) -> str:
    normalized = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "GA": "GENETIC_ALGORITHM",
        "GENETIC": "GENETIC_ALGORITHM",
        "MC": "MONTE_CARLO",
        "MD": "MOLECULAR_DYNAMICS",
        "DYNAMICS": "MOLECULAR_DYNAMICS",
    }
    sampler = aliases.get(normalized, normalized)
    if sampler not in {"GENETIC_ALGORITHM", "MONTE_CARLO", "MOLECULAR_DYNAMICS"}:
        raise ValueError("sampler must be genetic algorithm, Monte Carlo, or dynamics")
    return sampler


def _required_array(
    archive: np.lib.npyio.NpzFile,
    keys: tuple[str, ...],
    *,
    ndim: int,
) -> np.ndarray:
    key = next((candidate for candidate in keys if candidate in archive.files), None)
    if key is None:
        raise ValueError(f"exploration archive lacks one of: {', '.join(keys)}")
    value = np.asarray(archive[key], dtype=float)
    if value.ndim != ndim or len(value) == 0 or np.any(~np.isfinite(value)):
        raise ValueError(f"exploration archive field {key} is invalid")
    return value


def _existing_path(value: object, *, label: str) -> Path:
    path = Path(str(value or "")).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} is not an existing file")
    return path


def _two_dimensional_projection(descriptor: np.ndarray) -> np.ndarray:
    centered = descriptor - np.mean(descriptor, axis=0)
    if descriptor.shape[1] == 1:
        return np.column_stack((centered[:, 0], np.zeros(len(descriptor))))
    _u, _singular, vh = np.linalg.svd(centered, full_matrices=False)
    return centered @ vh[:2].T


def _structure_svg(elements: tuple[str, ...], coordinates: np.ndarray) -> str:
    """Render one deterministic projected medoid without external viewers."""

    if not elements:
        return ""
    xyz = np.asarray(coordinates, dtype=float)
    centered = xyz - np.mean(xyz, axis=0)
    if len(xyz) > 1:
        _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
        projection = centered @ vh[:2].T
    else:
        projection = np.zeros((1, 2), dtype=float)
    span = np.ptp(projection, axis=0)
    scale = 150.0 / max(float(np.max(span)), 1.0)
    points = projection * scale + np.asarray((180.0, 120.0))
    colors = {
        "H": "#f5f5f5",
        "C": "#343a40",
        "N": "#4169e1",
        "O": "#dc3545",
        "F": "#5cb85c",
        "P": "#ff8c00",
        "S": "#e0c341",
        "CL": "#2e8b57",
        "BR": "#8b4513",
        "I": "#6f42c1",
    }
    radii = {
        "H": 0.31,
        "C": 0.76,
        "N": 0.71,
        "O": 0.66,
        "F": 0.57,
        "P": 1.07,
        "S": 1.05,
        "CL": 1.02,
        "BR": 1.20,
        "I": 1.39,
    }
    bonds = []
    for left in range(len(xyz)):
        for right in range(left + 1, len(xyz)):
            cutoff = 1.25 * (
                radii.get(elements[left].upper(), 0.8)
                + radii.get(elements[right].upper(), 0.8)
            )
            if np.linalg.norm(xyz[left] - xyz[right]) <= cutoff:
                bonds.append(
                    f'<line x1="{points[left, 0]:.2f}" y1="{points[left, 1]:.2f}" '
                    f'x2="{points[right, 0]:.2f}" y2="{points[right, 1]:.2f}" '
                    'stroke="#788896" stroke-width="4"/>'
                )
    atoms = []
    for index in np.argsort(centered[:, 2]):
        symbol = elements[int(index)].upper()
        atoms.append(
            f'<circle cx="{points[index, 0]:.2f}" cy="{points[index, 1]:.2f}" r="9" '
            f'fill="{colors.get(symbol, "#9aa4ad")}" stroke="#17202a" stroke-width="1.5"/>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 240" '
        'role="img" aria-label="Medoid structure">'
        '<rect width="360" height="240" fill="#f5f7f4"/>'
        + "".join(bonds)
        + "".join(atoms)
        + "</svg>"
    )
