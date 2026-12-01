"""Authorized Tier-1 orthogonally relaxed SONIC scan for TS exploration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

from .ts_guess_protocol import ts_exploration_protocol_path

from matrix_chem import read_molecular_symmetry, read_xyz, write_xyz
from matrix_chem.geometry_alignment import kabsch_align
from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_link import (
    OptimizerCoordinateModel,
    OptimizerSettings,
    QMScanBackend,
    endpoint_path_block_constraint_matrix,
    coordinate_model_from_xyzin,
    endpoint_path_constraint_orthogonal_basis,
    endpoint_path_coordinate_frame,
    endpoint_path_orthogonal_basis,
    optimize_geometry,
    realize_sonic_endpoint_block_progress_from_seed,
    realize_sonic_endpoint_progress_from_seed,
    realize_sonic_endpoint_scalar_progress_from_seed,
    sonic_endpoint_displacement,
)
from matrix_oracle import (
    analyze_structure,
    write_exploration_coordinate_atlas_contract,
    write_oracle_sonic_contract_from_xyzin,
)
from matrix_smith import (
    evaluate_gic_values,
    gic_definition_from_dict,
    recenter_sonic_definition_from_xyzin,
)

from .ts_tier_contract import TIER1_COMPLETE_STATUS, TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA


TS_GUESS_RELAXED_SCAN_REQUEST_SCHEMA = "matrix.keymaker.ts_guess_relaxed_scan_request.v1"
TS_GUESS_RELAXED_SCAN_BRANCH_AUDIT_SCHEMA = (
    "matrix.keymaker.ts_guess_relaxed_scan_branch_audit.v1"
)
TIER1_PROJECTION_CONTRACT = (
    "GLOBAL_REFERENCE_FROZEN_SONIC_EXACT_PROGRESS_DIMENSIONLESS_C1_V5"
)
# The primary branch comparison above deliberately tests numerical identity.
# Independently converged constrained images need a separate, chemically
# conservative equivalence contract: agreement to 0.01 A under one endpoint
# symmetry operation, energy agreement within the frozen geometry-seed
# stopping tolerance, and the same discrete extrema along the path.  The
# looser 0.075-A IRC endpoint-assignment threshold is intentionally unrelated.
TIER1_BRANCH_AUDIT_MAXIMUM_RMS_ANGSTROM = 1.0e-2
TIER1_BRANCH_AUDIT_MAXIMUM_ENERGY_DIFFERENCE_HARTREE = 5.0e-6
_ANGSTROM_TO_BOHR = 1.8897261254578281


@dataclass(frozen=True)
class PreparedTransitionStateRelaxedScan:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def _tier1_optimizer_settings(max_steps: int) -> OptimizerSettings:
    """Return the invariant constrained-relaxation policy for every Tier-1 path."""

    return OptimizerSettings(
        max_steps=int(max_steps),
        trust_radius=0.15,
        max_trust_radius=0.25,
        convergence_profile="geometry_seed",
        stationary_point="minimum",
        compute_final_hessian=False,
        verify_irc=False,
        coordinate_parallel_workers=1,
        # Tier-1 freezes the reaction-path tangent by construction.  Its
        # stationary test must therefore use the relaxed orthogonal tangent,
        # not the nonzero full gradient component along the frozen path.
        freeze_inactive_sonic=True,
        resume=True,
    )


def _uses_local_scaffold_tangent(manifest: Mapping[str, object]) -> bool:
    """Return whether Tier-1 must advance on its validated local scaffold."""

    return manifest.get("selection_status") == "REQUIRES_TIER1_ORTHOGONAL_RELAXATION"


def prepare_transition_state_relaxed_scan(
    exploration_manifest: Path | str,
    *,
    executable: str = "xtb",
    max_steps_per_image: int = 20,
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateRelaxedScan:
    """Freeze a bidirectional Tier-1 request without launching calculations."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    manifest = _read_object(manifest_path)
    if manifest.get("scientific_path") != "transition_state_search":
        raise ValueError("Tier-1 relaxation requires a TS-search manifest")
    if manifest.get("selection_status") not in {
        "PENDING_ENERGY_SCAN",
        "REQUIRES_TIER1_ORTHOGONAL_RELAXATION",
    }:
        raise ValueError("Tier-1 relaxation requires an unresolved exploration path")
    if len(manifest.get("image_paths", ())) != 7:
        raise ValueError("Tier-1 relaxation requires the complete seven-image path")
    charge = int(manifest.get("charge", 0))
    multiplicity = int(manifest.get("multiplicity", 1))
    if int(max_steps_per_image) <= 0:
        raise ValueError("Tier-1 maximum steps per image must be positive")
    root = manifest_path.parent / "orthogonal-relaxation"
    if root.exists():
        raise FileExistsError(f"Tier-1 scan directory already exists: {root}")
    root.mkdir()
    scientific_inputs = (
        manifest_path,
        Path(str(manifest["combined_sonic_definition"])).expanduser().resolve(),
        *(Path(str(value)).expanduser().resolve() for value in manifest["canonical_endpoint_geometries"]),
        *(Path(str(value)).expanduser().resolve() for value in manifest["image_paths"]),
    )
    for path in scientific_inputs:
        if not path.is_file() or not path.is_relative_to(manifest_path.parent):
            raise ValueError(f"invalid Tier-1 protected input: {path}")
    protocol = ts_exploration_protocol_path()
    implementations = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (
            run_transition_state_relaxed_scan,
            build_exploration_orthogonal_model,
            analyze_structure,
            write_oracle_sonic_contract_from_xyzin,
            write_exploration_coordinate_atlas_contract,
            recenter_sonic_definition_from_xyzin,
            coordinate_model_from_xyzin,
            endpoint_path_coordinate_frame,
            endpoint_path_orthogonal_basis,
            endpoint_path_block_constraint_matrix,
            realize_sonic_endpoint_block_progress_from_seed,
            realize_sonic_endpoint_progress_from_seed,
            realize_sonic_endpoint_scalar_progress_from_seed,
            optimize_geometry,
        )
    )
    protected_paths = tuple(
        dict.fromkeys((*scientific_inputs[1:], protocol, *implementations))
    )
    for path in protected_paths:
        if not path.is_file():
            raise ValueError(f"invalid Tier-1 protected input: {path}")
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=2,
    )
    request_path = root / "relaxed-scan-request.json"
    request = {
        "schema": TS_GUESS_RELAXED_SCAN_REQUEST_SCHEMA,
        "exploration_manifest": str(manifest_path),
        "exploration_manifest_sha256": _sha256(manifest_path),
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected_paths
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "charge": charge,
        "multiplicity": multiplicity,
        "executable": str(executable),
        "max_steps_per_image": int(max_steps_per_image),
        "timeout_seconds": float(timeout_seconds),
        "branch_concurrency": 2,
        "branch_tolerance_angstrom": 1.0e-6,
        "projection_contract": TIER1_PROJECTION_CONTRACT,
        "resources": resources.to_dict(),
    }
    request_path.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_relaxed_scan",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.relaxed_scan.v1/xtb",
        host="local",
        workdir=root,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    plan_path = root / "calculation-launch-plan.json"
    plan_path.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return PreparedTransitionStateRelaxedScan(
        request_path=str(request_path),
        launch_plan_path=str(plan_path),
        launch_plan=plan,
    )


def run_transition_state_relaxed_scan(request_path: Path | str) -> dict[str, object]:
    """Run forward and backward fixed-progress relaxations and compare branches."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    _validate_request(request, source)
    manifest_path = Path(str(request["exploration_manifest"])).expanduser().resolve()
    manifest = _read_object(manifest_path)
    root = source.parent
    definition = gic_definition_from_dict(
        json.loads(
            Path(str(manifest["combined_sonic_definition"])).read_text(encoding="utf-8")
        )
    )
    endpoint_paths = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["canonical_endpoint_geometries"]
    )
    start = read_xyz(endpoint_paths[0])
    end = read_xyz(endpoint_paths[1])
    fractions = tuple(float(value) for value in manifest["path_fractions"])
    settings = _tier1_optimizer_settings(int(request["max_steps_per_image"]))
    resources = CalculationResources.from_dict(request["resources"])
    directions = {
        "forward": tuple(range(1, len(fractions) - 1)),
        "backward": tuple(range(len(fractions) - 2, 0, -1)),
    }
    scaffold = tuple(
        np.asarray(
            read_xyz(Path(str(path)).expanduser().resolve()).coordinates_angstrom,
            dtype=float,
        )
        for path in manifest["image_paths"]
    )
    reaction_kernel_path = manifest.get("path_builder") == "REACTION_KERNEL_CHART"
    common_coordinate_count = int(manifest.get("common_definition_count", 0))
    endpoint_start_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=start.coordinates_angstrom,
    )
    endpoint_end_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=end.coordinates_angstrom,
    )
    path_constraints = (
        endpoint_path_block_constraint_matrix(
            definition,
            endpoint_start_values,
            endpoint_end_values,
            common_coordinate_count,
        )
        if reaction_kernel_path and common_coordinate_count
        else None
    )
    mixed_pose_path = (
        manifest.get("path_builder") == "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH"
    )
    cartesian_scaffold_path = _uses_local_scaffold_tangent(manifest)

    def run_direction(
        name: str,
        indices: tuple[int, ...],
    ) -> tuple[dict[int, dict[str, object]], int | None]:
        backend = QMScanBackend(
            "xtb",
            route="--gfn 2",
            charge=int(request.get("charge", 0)),
            multiplicity=int(request.get("multiplicity", 1)),
            executable=str(request["executable"]),
            timeout=float(request["timeout_seconds"]),
            properties=("energy", "gradient"),
            processors=resources.threads_per_job,
            memory_gb=max(1, int(np.ceil(resources.memory_per_job_gb))),
            env={
                "OMP_NUM_THREADS": str(resources.threads_per_job),
                "MKL_NUM_THREADS": str(resources.threads_per_job),
                "OPENBLAS_NUM_THREADS": str(resources.threads_per_job),
                **(
                    {
                        "MATRIX_CALCULATION_AUTHORIZATION_BUNDLE": os.environ[
                            "MATRIX_CALCULATION_AUTHORIZATION_BUNDLE"
                        ]
                    }
                    if os.environ.get("MATRIX_CALCULATION_AUTHORIZATION_BUNDLE")
                    else {}
                ),
            },
        )
        current = (
            np.asarray(start.coordinates_angstrom, dtype=float)
            if name == "forward"
            else np.asarray(end.coordinates_angstrom, dtype=float)
        )
        previous_index = 0 if name == "forward" else len(fractions) - 1
        direction_records: dict[int, dict[str, object]] = {}
        for index in indices:
            image_root = root / name / f"image-{index:03d}"
            image_result_path = image_root / "image-result.json"
            if image_result_path.is_file():
                prior = _read_object(image_result_path)
                if (
                    prior.get("direction") != name
                    or int(prior.get("index", -1)) != index
                    or abs(float(prior.get("fraction", -1.0)) - fractions[index]) > 1.0e-14
                ):
                    raise RuntimeError(f"invalid Tier-1 image checkpoint: {image_result_path}")
                prior_geometry = Path(str(prior["geometry"])).expanduser().resolve()
                if not prior_geometry.is_file():
                    raise RuntimeError(
                        f"Tier-1 image checkpoint lacks geometry: {prior_geometry}"
                    )
                current = np.asarray(
                    read_xyz(prior_geometry).coordinates_angstrom,
                    dtype=float,
                )
                previous_index = index
                direction_records[index] = prior
                if not bool(prior.get("converged")):
                    return direction_records, index
                continue
            path_tangent_sonic = None
            continued_residual = 0.0
            if reaction_kernel_path or mixed_pose_path or cartesian_scaffold_path:
                aligned_current = kabsch_align(current, scaffold[previous_index])
                trial = scaffold[index] + aligned_current - scaffold[previous_index]
                if reaction_kernel_path:
                    if common_coordinate_count:
                        continued = realize_sonic_endpoint_block_progress_from_seed(
                            definition,
                            start.atoms,
                            start.coordinates_angstrom,
                            end.coordinates_angstrom,
                            trial,
                            fractions[index],
                            common_coordinate_count=common_coordinate_count,
                        )
                    else:
                        continued = realize_sonic_endpoint_scalar_progress_from_seed(
                            definition,
                            start.atoms,
                            start.coordinates_angstrom,
                            end.coordinates_angstrom,
                            trial,
                            fractions[index],
                        )
                    seed_coordinates = np.asarray(
                        continued.coordinates_angstrom,
                        dtype=float,
                    )
                    continued_residual = float(continued.residual_norm)
                else:
                    # The rigid-body part of a mixed path lives on SE(3), not
                    # on an affine global FROT/FTRANS chart.  Likewise, a
                    # Tier-1 Cartesian scaffold is selected precisely when an
                    # endpoint-wide fragment orientation cannot be continued
                    # safely.  In both cases advance with the already
                    # validated scaffold and freeze its local SONIC tangent;
                    # the optimization then relaxes only the orthogonal
                    # complement.
                    seed_coordinates = trial
                    path_tangent_sonic = _local_path_tangent(
                        definition,
                        scaffold,
                        index,
                    )
            else:
                continued = realize_sonic_endpoint_progress_from_seed(
                    definition,
                    start.atoms,
                    start.coordinates_angstrom,
                    end.coordinates_angstrom,
                    current,
                    fractions[index],
                )
                seed_coordinates = np.asarray(
                    continued.coordinates_angstrom,
                    dtype=float,
                )
                continued_residual = float(continued.residual_norm)
            image_root.mkdir(parents=True, exist_ok=True)
            seed_xyz = image_root / "seed.xyz"
            write_xyz(
                seed_xyz,
                start.atoms,
                seed_coordinates,
                comment=f"Tier-1 {name} seed s={fractions[index]:.16g}",
                precision=16,
            )
            xyzin = image_root / "seed.xyzin"
            local_definition, model = build_exploration_orthogonal_model(
                seed_xyz,
                xyzin,
                definition,
                start.coordinates_angstrom,
                end.coordinates_angstrom,
                path_tangent_sonic=path_tangent_sonic,
                path_constraint_sonic=path_constraints,
            )
            result = optimize_geometry(
                xyzin,
                run_dir=image_root / "link",
                coordinate_model=model,
                backend=backend,
                settings=settings,
                timeout=float(request["timeout_seconds"]),
            )
            current = np.asarray(result.final_coordinates_angstrom, dtype=float)
            previous_index = index
            final_xyz = image_root / "relaxed.xyz"
            write_xyz(
                final_xyz,
                start.atoms,
                current,
                comment=f"Tier-1 {name} relaxed s={fractions[index]:.16g}",
                precision=16,
            )
            local_start = evaluate_gic_values(
                local_definition,
                coordinates_angstrom=start.coordinates_angstrom,
            )
            local_end = evaluate_gic_values(
                local_definition,
                coordinates_angstrom=end.coordinates_angstrom,
            )
            local_final = evaluate_gic_values(
                local_definition,
                coordinates_angstrom=current,
            )
            global_frame = endpoint_path_coordinate_frame(
                local_definition,
                local_start,
                local_end,
            )
            raw_geometry_progress = float(
                np.asarray(global_frame.reaction_direction)
                @ (local_final - local_start)
                / global_frame.displacement_norm
            )
            progress_frame = (
                endpoint_path_coordinate_frame(
                    local_definition,
                    np.zeros_like(path_tangent_sonic),
                    path_tangent_sonic,
                )
                if path_tangent_sonic is not None
                else global_frame
            )
            continuous_delta = np.asarray(model.sonic_from_coordinates, dtype=float) @ np.asarray(
                result.final_q,
                dtype=float,
            )
            progress = float(
                fractions[index]
                + np.asarray(progress_frame.reaction_direction) @ continuous_delta
                / progress_frame.displacement_norm
            )
            record = {
                "direction": name,
                "index": index,
                "fraction": fractions[index],
                "converged": bool(result.converged),
                "iterations": len(result.iterations),
                "qm_evaluations": int(result.qm_evaluations),
                "energy_evaluations": int(result.energy_evaluations),
                "gradient_evaluations": int(result.gradient_evaluations),
                "energy_hartree": float(result.final_energy_hartree),
                "progress": progress,
                "progress_constraint_residual": progress - fractions[index],
                "progress_gauge": (
                    "LOCAL_CARTESIAN_SCAFFOLD_SONIC_TANGENT"
                    if cartesian_scaffold_path
                    else "LOCAL_MIXED_SONIC_QUATERNION_TANGENT"
                    if mixed_pose_path
                    else "COMMON_AFFINE_REACTIVE_SCALAR_BLOCK"
                    if path_constraints is not None
                    else "CONTINUOUS_FRAGMENT_ROTATION_ATLAS"
                ),
                "raw_identity_gauge_geometry_progress": raw_geometry_progress,
                "continued_residual": continued_residual,
                "geometry": str(final_xyz),
                "summary": str(result.summary_path),
            }
            image_result_path.write_text(
                json.dumps(record, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            direction_records[index] = record
            if not result.converged:
                return direction_records, index
        return direction_records, None

    def run_direction_safe(
        name: str,
        indices: tuple[int, ...],
    ) -> tuple[dict[int, dict[str, object]], int | None]:
        """Turn a rejected transient exploration geometry into Tier-1 evidence."""

        try:
            return run_direction(name, indices)
        except Exception as exc:  # noqa: BLE001 - preserve fail-fast diagnostics
            recovered: dict[int, dict[str, object]] = {}
            failed_index = indices[-1]
            for index in indices:
                image_root = root / name / f"image-{index:03d}"
                result_path = image_root / "image-result.json"
                if result_path.is_file():
                    recovered[index] = _read_object(result_path)
                    continue
                failed_index = index
                seed = image_root / "seed.xyz"
                failure_record: dict[str, object] = {
                    "direction": name,
                    "index": index,
                    "fraction": fractions[index],
                    "converged": False,
                    "iterations": 0,
                    "qm_evaluations": 0,
                    "energy_evaluations": 0,
                    "gradient_evaluations": 0,
                    "failure_stage": "TRANSIENT_EXPLORATION_GEOMETRY_PREFLIGHT",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
                if seed.is_file():
                    failure_record["geometry"] = str(seed)
                image_root.mkdir(parents=True, exist_ok=True)
                result_path.write_text(
                    json.dumps(failure_record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                recovered[index] = failure_record
                break
            return recovered, failed_index

    with ThreadPoolExecutor(max_workers=int(request["branch_concurrency"])) as pool:
        futures = {
            name: pool.submit(run_direction_safe, name, indices)
            for name, indices in directions.items()
        }
        branch_results = {
            name: futures[name].result()
            for name in directions
        }
    records = {name: branch_results[name][0] for name in directions}
    for name in directions:
        failed_index = branch_results[name][1]
        if failed_index is not None:
            return _write_incomplete_result(
                root,
                source,
                records,
                direction=name,
                index=failed_index,
            )
    branch_tolerance = float(request["branch_tolerance_angstrom"])
    endpoint_sonic = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["endpoint_sonic_definitions"]
    )
    symmetry = read_molecular_symmetry(endpoint_sonic[0])
    comparisons, branch_equivalence = _compare_complete_branches(
        records,
        fractions,
        symmetry,
        branch_tolerance,
    )
    all_converged = all(
        bool(record["converged"])
        for direction in records.values()
        for record in direction.values()
    )
    same_branch = all(bool(item["same_branch"]) for item in comparisons)
    result_payload = {
        "schema": TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA,
        "status": (
            TIER1_COMPLETE_STATUS
            if all_converged and same_branch
            else "TIER2_REQUIRED_BRANCH_DISAGREEMENT"
            if all_converged
            else "TIER1_OPTIMIZATION_INCOMPLETE"
        ),
        "request_path": str(source),
        "directions": records,
        "branch_comparisons": comparisons,
        "branch_equivalence": branch_equivalence,
        "all_images_converged": all_converged,
        "same_branch": same_branch,
        "energy_evaluations": sum(
            int(record["energy_evaluations"])
            for direction in records.values()
            for record in direction.values()
        ),
        "gradient_evaluations": sum(
            int(record["gradient_evaluations"])
            for direction in records.values()
            for record in direction.values()
        ),
    }
    result_path = root / "relaxed-scan-results.json"
    result_path.write_text(
        json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result_payload


def _compare_complete_branches(
    records: Mapping[str, Mapping[int, Mapping[str, object]]],
    fractions: Sequence[float],
    symmetry,
    tolerance: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Compare two unoriented paths under one endpoint symmetry operation."""

    indices = tuple(range(1, len(fractions) - 1))
    forward = {
        index: np.asarray(
            read_xyz(Path(str(records["forward"][index]["geometry"]))).coordinates_angstrom,
            dtype=float,
        )
        for index in indices
    }
    backward = {
        index: np.asarray(
            read_xyz(Path(str(records["backward"][index]["geometry"]))).coordinates_angstrom,
            dtype=float,
        )
        for index in indices
    }
    candidates: list[tuple[float, float, str, str, tuple[float, ...]]] = []
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation, dtype=int) - 1
        for orientation in ("SAME_PROGRESS", "REVERSED_PROGRESS"):
            rms_values = []
            for index in indices:
                partner = index if orientation == "SAME_PROGRESS" else len(fractions) - 1 - index
                permuted = backward[partner][permutation]
                aligned = kabsch_align(permuted, forward[index])
                rms_values.append(
                    float(
                        np.sqrt(
                            np.mean(np.sum((aligned - forward[index]) ** 2, axis=1))
                        )
                    )
                )
            candidates.append(
                (
                    max(rms_values, default=0.0),
                    float(np.sqrt(np.mean(np.square(rms_values)))) if rms_values else 0.0,
                    str(operation.label),
                    orientation,
                    tuple(rms_values),
                )
            )
    maximum, path_rms, label, orientation, rms_values = min(
        candidates,
        key=lambda item: (item[0], item[1], item[3], item[2]),
    )
    comparisons = [
        {
            "index": index,
            "partner_index": (
                index if orientation == "SAME_PROGRESS" else len(fractions) - 1 - index
            ),
            "fraction": float(fractions[index]),
            "branch_rms_angstrom": float(rms),
            "same_branch": float(rms) <= tolerance,
        }
        for index, rms in zip(indices, rms_values, strict=True)
    ]
    equivalence = {
        "orientation": orientation,
        "symmetry_operation": label,
        "maximum_rms_angstrom": float(maximum),
        "path_rms_angstrom": float(path_rms),
        "same_unoriented_path": bool(maximum <= tolerance),
    }
    return comparisons, equivalence


def _write_incomplete_result(
    root: Path,
    source: Path,
    records: Mapping[str, Mapping[int, Mapping[str, object]]],
    *,
    direction: str,
    index: int,
) -> dict[str, object]:
    """Persist a scientific fail-fast result at the first unconverged image."""

    flattened = [record for branch in records.values() for record in branch.values()]
    payload: dict[str, object] = {
        "schema": TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA,
        "status": "TIER1_OPTIMIZATION_INCOMPLETE",
        "completion": "FAIL_FAST_NONCONVERGED_IMAGE",
        "request_path": str(source),
        "directions": records,
        "branch_comparisons": [],
        "all_images_converged": False,
        "same_branch": None,
        "stopped_direction": direction,
        "stopped_index": int(index),
        "energy_evaluations": sum(
            int(record["energy_evaluations"]) for record in flattened
        ),
        "gradient_evaluations": sum(
            int(record["gradient_evaluations"]) for record in flattened
        ),
    }
    (root / "relaxed-scan-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def audit_transition_state_relaxed_scan_branches(
    relaxed_scan_result: Path | str,
) -> dict[str, object]:
    """Audit independently converged branches without further QM calls."""

    result_path = Path(relaxed_scan_result).expanduser().resolve()
    result = _read_object(result_path)
    if result.get("schema") != TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA:
        raise ValueError("unsupported Tier-1 relaxed-scan result")
    if result.get("all_images_converged") is not True:
        raise ValueError("branch equivalence requires two completed Tier-1 branches")
    request = _read_object(Path(str(result["request_path"])).expanduser().resolve())
    manifest = _read_object(Path(str(request["exploration_manifest"])).expanduser().resolve())
    fractions = tuple(float(value) for value in manifest["path_fractions"])
    raw_directions = result.get("directions")
    if not isinstance(raw_directions, Mapping):
        raise ValueError("Tier-1 result lacks branch records")
    records: dict[str, dict[int, Mapping[str, object]]] = {}
    for name in ("forward", "backward"):
        raw = raw_directions.get(name)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Tier-1 result lacks the {name} branch")
        records[name] = {
            int(index): value
            for index, value in raw.items()
            if isinstance(value, Mapping)
        }
    endpoint_sonic = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["endpoint_sonic_definitions"]
    )
    symmetry = read_molecular_symmetry(endpoint_sonic[0])
    identity_tolerance = float(request["branch_tolerance_angstrom"])
    comparisons, equivalence = _compare_complete_branches(
        records,
        fractions,
        symmetry,
        TIER1_BRANCH_AUDIT_MAXIMUM_RMS_ANGSTROM,
    )
    orientation = str(equivalence["orientation"])
    indices = tuple(range(1, len(fractions) - 1))
    partner_indices = (
        indices
        if orientation == "SAME_PROGRESS"
        else tuple(reversed(indices))
    )
    forward_energies = tuple(
        float(records["forward"][index]["energy_hartree"])
        for index in indices
    )
    backward_energies = tuple(
        float(records["backward"][index]["energy_hartree"])
        for index in partner_indices
    )
    energy_differences = tuple(
        abs(forward - backward)
        for forward, backward in zip(
            forward_energies,
            backward_energies,
            strict=True,
        )
    )
    maximum_energy_difference = max(energy_differences, default=0.0)
    forward_extrema = _discrete_profile_extrema(forward_energies)
    backward_extrema = _discrete_profile_extrema(backward_energies)
    extrema_match = forward_extrema == backward_extrema
    geometry_equivalent = bool(equivalence["same_unoriented_path"])
    energy_equivalent = bool(
        maximum_energy_difference
        <= TIER1_BRANCH_AUDIT_MAXIMUM_ENERGY_DIFFERENCE_HARTREE
    )
    equivalent = geometry_equivalent and energy_equivalent and extrema_match
    payload = {
        "schema": TS_GUESS_RELAXED_SCAN_BRANCH_AUDIT_SCHEMA,
        "status": (
            "TIER1_BRANCHES_EQUIVALENT"
            if equivalent
            else "TIER2_REQUIRED_BRANCH_DISAGREEMENT"
        ),
        "relaxed_scan_result": str(result_path),
        "identity_tolerance_angstrom": identity_tolerance,
        "audit_contract": {
            "geometry_comparison": "ONE_GLOBAL_ENDPOINT_SYMMETRY_OPERATION",
            "maximum_rms_tolerance_angstrom": (
                TIER1_BRANCH_AUDIT_MAXIMUM_RMS_ANGSTROM
            ),
            "maximum_energy_difference_tolerance_hartree": (
                TIER1_BRANCH_AUDIT_MAXIMUM_ENERGY_DIFFERENCE_HARTREE
            ),
            "energy_profile_requirement": "IDENTICAL_DISCRETE_EXTREMA",
        },
        "branch_comparisons": comparisons,
        "branch_equivalence": equivalence,
        "energy_comparison": {
            "paired_absolute_differences_hartree": list(energy_differences),
            "maximum_absolute_difference_hartree": maximum_energy_difference,
            "within_tolerance": energy_equivalent,
        },
        "energy_profile_comparison": {
            "forward_extrema": forward_extrema,
            "backward_extrema": backward_extrema,
            "identical_discrete_extrema": extrema_match,
        },
        "checks": {
            "geometry_equivalent": geometry_equivalent,
            "energy_equivalent": energy_equivalent,
            "energy_profile_extrema_match": extrema_match,
        },
    }
    audit_path = result_path.with_name("branch-equivalence-audit.json")
    audit_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _discrete_profile_extrema(
    energies: Sequence[float],
) -> dict[str, list[int]]:
    """Return strict extrema positions for one ordered internal-image profile."""

    values = tuple(float(value) for value in energies)
    maxima = [
        index
        for index in range(1, len(values) - 1)
        if values[index] > values[index - 1] and values[index] > values[index + 1]
    ]
    minima = [
        index
        for index in range(1, len(values) - 1)
        if values[index] < values[index - 1] and values[index] < values[index + 1]
    ]
    return {"maxima": maxima, "minima": minima}


def _local_path_tangent(
    definition,
    path_coordinates_angstrom: Sequence[np.ndarray],
    index: int,
) -> np.ndarray:
    """Return the periodicity-aware SONIC tangent of an interior path image."""

    if index <= 0 or index >= len(path_coordinates_angstrom) - 1:
        raise ValueError("local exploration tangent requires an interior image")
    before = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(path_coordinates_angstrom[index - 1], dtype=float),
    )
    after = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(path_coordinates_angstrom[index + 1], dtype=float),
    )
    tangent = sonic_endpoint_displacement(definition, before, after)
    if float(np.linalg.norm(tangent)) <= 1.0e-12:
        raise RuntimeError("local exploration SONIC tangent has zero rank")
    return tangent


def build_exploration_orthogonal_model(
    source_xyz: Path,
    xyzin: Path,
    frozen_definition,
    start_coordinates_angstrom: np.ndarray,
    end_coordinates_angstrom: np.ndarray,
    *,
    path_tangent_sonic: np.ndarray | None = None,
    path_constraint_sonic: np.ndarray | None = None,
):
    analysis = analyze_structure(
        source_xyz,
        xyzin,
        source_kind="xyz",
        cartesian_symmetrization="retain",
    )
    if analysis.status != "PASS":
        raise RuntimeError(f"Tier-1 ORACLE image analysis failed: {analysis.status}")
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_exploration_coordinate_atlas_contract(xyzin)
    contact_policy = (
        "SPECIAL_COORDINATES"
        if str(frozen_definition.fragment_mode).upper() == "SPECIAL_COORDINATES"
        else None
    )
    definition = recenter_sonic_definition_from_xyzin(
        xyzin,
        frozen_definition,
        retained_group="C1",
        closed_contact_policy=contact_policy,
    )
    full = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        task_regime="EXPLORATION",
        coordinates=tuple(gic.name or gic.identifier for gic in definition.gics),
        sonic_definition=definition,
    )
    if len(full.labels) != len(definition.gics):
        raise RuntimeError("Tier-1 image SONIC chart is not exact rank")
    start_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=start_coordinates_angstrom,
    )
    end_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=end_coordinates_angstrom,
    )
    if path_tangent_sonic is not None and path_constraint_sonic is not None:
        raise ValueError("use either a path tangent or a path-constraint matrix")
    if path_constraint_sonic is not None:
        constraints = np.asarray(path_constraint_sonic, dtype=float)
        if (
            constraints.ndim != 2
            or constraints.shape[1] != start_values.size
            or not np.all(np.isfinite(constraints))
        ):
            raise ValueError("exploration path constraints contradict the SONIC chart")
        transform = endpoint_path_constraint_orthogonal_basis(constraints)
    elif path_tangent_sonic is None:
        frame = endpoint_path_coordinate_frame(definition, start_values, end_values)
        transform = endpoint_path_orthogonal_basis(frame)
    else:
        tangent = np.asarray(path_tangent_sonic, dtype=float).reshape(-1)
        if tangent.shape != start_values.shape or not np.all(np.isfinite(tangent)):
            raise ValueError("explicit exploration path tangent contradicts the SONIC chart")
        frame = endpoint_path_coordinate_frame(
            definition,
            np.zeros_like(tangent),
            tangent,
        )
        transform = endpoint_path_orthogonal_basis(frame)
    directions = transform.T @ np.asarray(full.directions_angstrom, dtype=float)
    if np.linalg.matrix_rank(directions, tol=1.0e-10) != directions.shape[0]:
        raise RuntimeError("Tier-1 orthogonal SONIC tangent is rank deficient")
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=tuple(f"QPERP{index + 1:03d}" for index in range(directions.shape[0])),
        directions_angstrom=directions,
        metric_diagonal=np.maximum(
            np.sum((directions * _ANGSTROM_TO_BOHR) ** 2, axis=1),
            1.0e-12,
        ),
        sonic_labels=tuple(full.labels),
        sonic_from_coordinates=transform,
        projected_unit_scales=np.ones(directions.shape[0], dtype=float),
        exact_projected_targets=True,
        sonic_definition=definition,
        pes_exploration=True,
        retained_group="C1",
    )
    return definition, model


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_GUESS_RELAXED_SCAN_REQUEST_SCHEMA:
        raise ValueError("unsupported Tier-1 relaxed-scan request")
    if request.get("projection_contract") != TIER1_PROJECTION_CONTRACT:
        raise ValueError("unsupported Tier-1 projection contract")
    resources = CalculationResources.from_dict(request["resources"])
    if int(request.get("branch_concurrency", 0)) != 2:
        raise ValueError("Tier-1 relaxed scan requires two concurrent branches")
    if resources.concurrent_jobs != 2:
        raise ValueError("Tier-1 resources contradict the branch concurrency")
    manifest = Path(str(request["exploration_manifest"])).expanduser().resolve()
    if _sha256(manifest) != str(request["exploration_manifest_sha256"]):
        raise ValueError("Tier-1 exploration manifest changed after preflight")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid Tier-1 protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"Tier-1 protected input changed after preflight: {path}")
    if source.parent != manifest.parent / "orthogonal-relaxation":
        raise ValueError("Tier-1 request directory contradicts its exploration manifest")


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run an authorized Tier-1 TS scan")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_transition_state_relaxed_scan(args.request)
    except Exception as exc:
        failure = {
            "schema": "matrix.keymaker.ts_guess_relaxed_scan_failure.v1",
            "request_path": str(args.request.expanduser().resolve()),
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        args.request.expanduser().resolve().parent.joinpath(
            "relaxed-scan-failure.json"
        ).write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparedTransitionStateRelaxedScan",
    "TS_GUESS_RELAXED_SCAN_REQUEST_SCHEMA",
    "TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA",
    "TS_GUESS_RELAXED_SCAN_BRANCH_AUDIT_SCHEMA",
    "TIER1_BRANCH_AUDIT_MAXIMUM_ENERGY_DIFFERENCE_HARTREE",
    "TIER1_BRANCH_AUDIT_MAXIMUM_RMS_ANGSTROM",
    "audit_transition_state_relaxed_scan_branches",
    "TIER1_PROJECTION_CONTRACT",
    "build_exploration_orthogonal_model",
    "prepare_transition_state_relaxed_scan",
    "run_transition_state_relaxed_scan",
]
