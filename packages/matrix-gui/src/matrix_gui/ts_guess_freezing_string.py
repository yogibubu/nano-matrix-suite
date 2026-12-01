"""Authorized Tier-2 SONIC freezing string for transition-state exploration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

import numpy as np

from matrix_chem import read_xyz, write_xyz
from matrix_chem.geometry_alignment import kabsch_align
from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_link import (
    OptimizerSettings,
    QMScanBackend,
    endpoint_path_block_constraint_matrix,
    fit_sonic_path_energy_maximum,
    optimize_geometry,
    realize_mixed_sonic_rigid_pose_endpoint_fraction,
    realize_mixed_sonic_rigid_pose_endpoint_path,
    realize_rigid_pose_endpoint_fraction,
    realize_rigid_pose_endpoint_path,
    realize_sonic_endpoint_block_progress_from_seed,
    realize_sonic_endpoint_progress_from_seed,
    realize_sonic_endpoint_scalar_progress_from_seed,
    sonic_endpoint_displacement,
)
from matrix_smith import evaluate_gic_values, gic_definition_from_dict

from .ts_guess_relaxed_scan import build_exploration_orthogonal_model
from .ts_guess_protocol import ts_exploration_protocol_path
from .ts_tier_contract import (
    TIER2_COMPLETE_STATUS,
    TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
)


TS_GUESS_FREEZING_STRING_REQUEST_SCHEMA = (
    "matrix.keymaker.ts_guess_freezing_string_request.v1"
)
TIER2_STRING_CONTRACT = "BIDIRECTIONAL_INTERNAL_COORDINATE_FREEZING_STRING_C1_V2"

_MIXED_POSE_PATH = "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH"
_RIGID_POSE_PATH = "QUATERNION_RIGID_POSE_PATH"
_SCALAR_PROGRESS_PATHS = frozenset({"REACTION_KERNEL_CHART"})
_FULL_SONIC_PATHS = frozenset(
    {
        "COMMON_PERIODIC_SONIC_PATH",
        "COUPLED_INCOMING_LEAVING_CHART",
        "DIATOMIC_POSE_AND_INTERNAL_CHART",
        "DUAL_ATTACHMENT_CHART",
        "DUAL_FRAGMENT_POSE_CHART",
        "RING_EDGE_AND_PUCKERING_CHART",
    }
)
_SUPPORTED_PATH_BUILDERS = frozenset(
    {*_FULL_SONIC_PATHS, *_SCALAR_PROGRESS_PATHS, _MIXED_POSE_PATH, _RIGID_POSE_PATH}
)


@dataclass(frozen=True)
class PreparedTransitionStateFreezingString:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


@dataclass(frozen=True)
class FreezingStringFrontierSelection:
    reactant_index: int
    product_index: int | None
    remaining_arc_angstrom: float
    reactant_step_angstrom: float
    product_step_angstrom: float | None


@dataclass(frozen=True)
class FreezingStringFrontierProposal:
    reactant_seed: np.ndarray
    product_seed: np.ndarray | None
    reactant_tangent_sonic: np.ndarray
    product_tangent_sonic: np.ndarray | None
    remaining_arc_angstrom: float
    reactant_step_angstrom: float
    product_step_angstrom: float | None


def select_freezing_string_frontiers(
    path_coordinates_angstrom: Sequence[np.ndarray],
    step_size_angstrom: float,
) -> FreezingStringFrontierSelection:
    """Select the next frozen nodes by Cartesian arc length from both fronts."""

    path = tuple(np.asarray(value, dtype=float) for value in path_coordinates_angstrom)
    if len(path) < 3 or any(value.shape != path[0].shape for value in path):
        raise ValueError("freezing-string interpolation requires compatible path images")
    step = float(step_size_angstrom)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("freezing-string step size must be finite and positive")
    arc = _cartesian_arc(path)
    total = float(arc[-1])
    if total < step:
        raise ValueError("freezing-string frontiers are already closer than one step")
    reactant = int(np.argmin(np.abs(arc - step)))
    reactant = min(max(reactant, 1), len(path) - 2)
    if total <= 2.0 * step:
        return FreezingStringFrontierSelection(
            reactant_index=reactant,
            product_index=None,
            remaining_arc_angstrom=total,
            reactant_step_angstrom=float(arc[reactant]),
            product_step_angstrom=None,
        )
    product = int(np.argmin(np.abs(arc - (total - step))))
    product = min(max(product, reactant + 1), len(path) - 2)
    return FreezingStringFrontierSelection(
        reactant_index=reactant,
        product_index=product,
        remaining_arc_angstrom=total,
        reactant_step_angstrom=float(arc[reactant]),
        product_step_angstrom=float(total - arc[product]),
    )


def _path_realization_contract(path_builder: str) -> str:
    if path_builder == _MIXED_POSE_PATH:
        return "SHARED_MIXED_SONIC_QUATERNION_CONTINUATION"
    if path_builder == _RIGID_POSE_PATH:
        return "SHARED_QUATERNION_RIGID_POSE_CONTINUATION"
    if path_builder in _SCALAR_PROGRESS_PATHS:
        return "INDEPENDENT_ONE_SIDED_ABSOLUTE_ENDPOINT_SCALAR_SONIC_PROGRESS"
    if path_builder in _FULL_SONIC_PATHS:
        return "INDEPENDENT_ONE_SIDED_FULL_SONIC_PROGRESS"
    raise ValueError(f"unsupported Tier-2 exploration path builder: {path_builder}")


def _build_frontier_proposal(
    definition,
    atom_symbols: Sequence[str],
    reactant_frontier: np.ndarray,
    product_frontier: np.ndarray,
    *,
    path_builder: str,
    images: int,
    step_size_angstrom: float,
    endpoint_start_coordinates_angstrom: np.ndarray | None = None,
    endpoint_end_coordinates_angstrom: np.ndarray | None = None,
    common_coordinate_count: int = 0,
) -> FreezingStringFrontierProposal | None:
    """Build both seeds from the same pre-cycle frozen frontier pair.

    Shared geometric paths are used only when their representation has a
    unique continuation (rigid quaternions or the qualified mixed path).
    General SONIC paths are continued independently from each frozen side, so
    a documented Tier-1 branch disagreement is not rejected a second time.
    """

    if path_builder == _MIXED_POSE_PATH:
        realized = realize_mixed_sonic_rigid_pose_endpoint_path(
            definition,
            atom_symbols,
            reactant_frontier,
            product_frontier,
            images=images,
        )
        shared = tuple(
            np.asarray(image.coordinates_angstrom, dtype=float)
            for image in realized.images
        )
        return _proposal_from_shared_path(definition, shared, step_size_angstrom)
    if path_builder == _RIGID_POSE_PATH:
        realized = realize_rigid_pose_endpoint_path(
            definition,
            reactant_frontier,
            product_frontier,
            images=images,
        )
        shared = tuple(
            np.asarray(image.coordinates_angstrom, dtype=float)
            for image in realized.images
        )
        return _proposal_from_shared_path(definition, shared, step_size_angstrom)
    if path_builder not in _FULL_SONIC_PATHS | _SCALAR_PROGRESS_PATHS:
        raise ValueError(f"unsupported Tier-2 exploration path builder: {path_builder}")
    scalar_progress = path_builder in _SCALAR_PROGRESS_PATHS
    if scalar_progress:
        if (
            endpoint_start_coordinates_angstrom is None
            or endpoint_end_coordinates_angstrom is None
        ):
            raise ValueError(
                "scalar-progress Tier-2 continuation requires the global endpoints"
            )
        scalar_options = {
            "images": images,
            "required_arc_angstrom": 2.0 * float(step_size_angstrom),
        }
        if common_coordinate_count:
            scalar_options["common_coordinate_count"] = common_coordinate_count
        reactant_path = _realize_one_sided_absolute_scalar_path(
            definition,
            atom_symbols,
            endpoint_start_coordinates_angstrom,
            endpoint_end_coordinates_angstrom,
            reactant_frontier,
            product_frontier,
            **scalar_options,
        )
        product_path = _realize_one_sided_absolute_scalar_path(
            definition,
            atom_symbols,
            endpoint_start_coordinates_angstrom,
            endpoint_end_coordinates_angstrom,
            product_frontier,
            reactant_frontier,
            **scalar_options,
        )
        proposal = _proposal_from_independent_paths(
            definition,
            reactant_path,
            product_path,
            step_size_angstrom,
        )
        if proposal is None or proposal.product_seed is None:
            return proposal
        start_values = evaluate_gic_values(
            definition, coordinates_angstrom=endpoint_start_coordinates_angstrom
        )
        end_values = evaluate_gic_values(
            definition, coordinates_angstrom=endpoint_end_coordinates_angstrom
        )
        displacement = sonic_endpoint_displacement(
            definition, start_values, end_values
        )
        denominator = float(displacement @ displacement)

        def absolute_progress(coordinates: np.ndarray) -> float:
            values = evaluate_gic_values(
                definition, coordinates_angstrom=coordinates
            )
            delta = sonic_endpoint_displacement(definition, start_values, values)
            return float(displacement @ delta / denominator)

        if absolute_progress(proposal.reactant_seed) < absolute_progress(
            proposal.product_seed
        ):
            return proposal
        midpoint_progress = 0.5 * (
            absolute_progress(reactant_frontier)
            + absolute_progress(product_frontier)
        )
        if common_coordinate_count:
            midpoint = realize_sonic_endpoint_block_progress_from_seed(
                definition,
                atom_symbols,
                endpoint_start_coordinates_angstrom,
                endpoint_end_coordinates_angstrom,
                reactant_frontier,
                midpoint_progress,
                common_coordinate_count=common_coordinate_count,
            )
        else:
            midpoint = realize_sonic_endpoint_scalar_progress_from_seed(
                definition,
                atom_symbols,
                endpoint_start_coordinates_angstrom,
                endpoint_end_coordinates_angstrom,
                reactant_frontier,
                midpoint_progress,
            )
        midpoint_coordinates = np.asarray(midpoint.coordinates_angstrom, dtype=float)
        return FreezingStringFrontierProposal(
            reactant_seed=midpoint_coordinates,
            product_seed=None,
            reactant_tangent_sonic=displacement / np.sqrt(denominator),
            product_tangent_sonic=None,
            remaining_arc_angstrom=proposal.remaining_arc_angstrom,
            reactant_step_angstrom=float(
                _cartesian_arc((reactant_frontier, midpoint_coordinates))[-1]
            ),
            product_step_angstrom=None,
        )
    reactant_path = _realize_one_sided_sonic_path(
        definition,
        atom_symbols,
        reactant_frontier,
        product_frontier,
        images=images,
        scalar_progress=False,
    )
    product_path = _realize_one_sided_sonic_path(
        definition,
        atom_symbols,
        product_frontier,
        reactant_frontier,
        images=images,
        scalar_progress=False,
    )
    return _proposal_from_independent_paths(
        definition,
        reactant_path,
        product_path,
        step_size_angstrom,
    )


def _realize_one_sided_absolute_scalar_path(
    definition,
    atom_symbols: Sequence[str],
    endpoint_start_coordinates_angstrom: np.ndarray,
    endpoint_end_coordinates_angstrom: np.ndarray,
    current_coordinates_angstrom: np.ndarray,
    target_coordinates_angstrom: np.ndarray,
    *,
    images: int,
    common_coordinate_count: int = 0,
    required_arc_angstrom: float | None = None,
) -> tuple[np.ndarray, ...]:
    """Continue one frontier on the immutable endpoint scalar gauge."""

    if not isinstance(images, int) or images < 3 or images % 2 == 0:
        raise ValueError("one-sided Tier-2 continuation needs an odd image count >= 3")
    endpoint_start = np.asarray(endpoint_start_coordinates_angstrom, dtype=float)
    endpoint_end = np.asarray(endpoint_end_coordinates_angstrom, dtype=float)
    current = np.asarray(current_coordinates_angstrom, dtype=float)
    target = np.asarray(target_coordinates_angstrom, dtype=float)
    start_values = evaluate_gic_values(
        definition, coordinates_angstrom=endpoint_start
    )
    end_values = evaluate_gic_values(
        definition, coordinates_angstrom=endpoint_end
    )
    displacement = sonic_endpoint_displacement(definition, start_values, end_values)
    denominator = float(displacement @ displacement)
    if denominator <= 1.0e-24:
        raise RuntimeError("reaction-kernel freezing string has zero endpoint progress")

    def progress(coordinates: np.ndarray) -> float:
        values = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
        delta = sonic_endpoint_displacement(definition, start_values, values)
        return float(displacement @ delta / denominator)

    current_progress = progress(current)
    target_progress = progress(target)
    coordinates: list[np.ndarray] = [current.copy()]
    seed = current.copy()
    completed = True
    for fraction in np.linspace(current_progress, target_progress, images)[1:-1]:
        try:
            if common_coordinate_count:
                image = realize_sonic_endpoint_block_progress_from_seed(
                    definition,
                    atom_symbols,
                    endpoint_start,
                    endpoint_end,
                    seed,
                    float(fraction),
                    common_coordinate_count=common_coordinate_count,
                )
            else:
                image = realize_sonic_endpoint_scalar_progress_from_seed(
                    definition,
                    atom_symbols,
                    endpoint_start,
                    endpoint_end,
                    seed,
                    float(fraction),
                )
        except RuntimeError:
            available_arc = float(_cartesian_arc(coordinates)[-1])
            if (
                required_arc_angstrom is None
                or available_arc < float(required_arc_angstrom)
            ):
                raise
            completed = False
            break
        seed = np.asarray(image.coordinates_angstrom, dtype=float)
        coordinates.append(seed)
    if completed:
        coordinates.append(target.copy())
    return tuple(coordinates)


def _realize_one_sided_sonic_path(
    definition,
    atom_symbols: Sequence[str],
    start_coordinates_angstrom: np.ndarray,
    end_coordinates_angstrom: np.ndarray,
    *,
    images: int,
    scalar_progress: bool,
) -> tuple[np.ndarray, ...]:
    if not isinstance(images, int) or images < 3 or images % 2 == 0:
        raise ValueError("one-sided Tier-2 continuation needs an odd image count >= 3")
    start = np.asarray(start_coordinates_angstrom, dtype=float)
    end = np.asarray(end_coordinates_angstrom, dtype=float)
    coordinates: list[np.ndarray] = [start.copy()]
    current = start.copy()
    realize = (
        realize_sonic_endpoint_scalar_progress_from_seed
        if scalar_progress
        else realize_sonic_endpoint_progress_from_seed
    )
    for fraction in np.linspace(0.0, 1.0, images)[1:-1]:
        image = realize(
            definition,
            atom_symbols,
            start,
            end,
            current,
            float(fraction),
        )
        current = np.asarray(image.coordinates_angstrom, dtype=float)
        coordinates.append(current)
    coordinates.append(end.copy())
    return tuple(coordinates)


def _proposal_from_shared_path(
    definition,
    path: Sequence[np.ndarray],
    step_size_angstrom: float,
) -> FreezingStringFrontierProposal | None:
    arc = _cartesian_arc(path)
    if float(arc[-1]) < float(step_size_angstrom):
        return None
    selected = select_freezing_string_frontiers(path, step_size_angstrom)
    product_tangent = (
        None
        if selected.product_index is None
        else _local_sonic_tangent(definition, path, selected.product_index)
    )
    return FreezingStringFrontierProposal(
        reactant_seed=np.asarray(path[selected.reactant_index], dtype=float),
        product_seed=(
            None
            if selected.product_index is None
            else np.asarray(path[selected.product_index], dtype=float)
        ),
        reactant_tangent_sonic=_local_sonic_tangent(
            definition, path, selected.reactant_index
        ),
        product_tangent_sonic=product_tangent,
        remaining_arc_angstrom=selected.remaining_arc_angstrom,
        reactant_step_angstrom=selected.reactant_step_angstrom,
        product_step_angstrom=selected.product_step_angstrom,
    )


def _proposal_from_independent_paths(
    definition,
    reactant_path: Sequence[np.ndarray],
    product_path: Sequence[np.ndarray],
    step_size_angstrom: float,
) -> FreezingStringFrontierProposal | None:
    reactant_arc = _cartesian_arc(reactant_path)
    product_arc = _cartesian_arc(product_path)
    remaining = min(float(reactant_arc[-1]), float(product_arc[-1]))
    step = float(step_size_angstrom)
    if remaining < step:
        return None
    if remaining <= 2.0 * step:
        index = int(np.argmin(np.abs(reactant_arc - 0.5 * remaining)))
        index = min(max(index, 1), len(reactant_path) - 2)
        return FreezingStringFrontierProposal(
            reactant_seed=np.asarray(reactant_path[index], dtype=float),
            product_seed=None,
            reactant_tangent_sonic=_local_sonic_tangent(
                definition, reactant_path, index
            ),
            product_tangent_sonic=None,
            remaining_arc_angstrom=remaining,
            reactant_step_angstrom=float(reactant_arc[index]),
            product_step_angstrom=None,
        )
    reactant_index = int(np.argmin(np.abs(reactant_arc - step)))
    product_index = int(np.argmin(np.abs(product_arc - step)))
    reactant_index = min(max(reactant_index, 1), len(reactant_path) - 2)
    product_index = min(max(product_index, 1), len(product_path) - 2)
    return FreezingStringFrontierProposal(
        reactant_seed=np.asarray(reactant_path[reactant_index], dtype=float),
        product_seed=np.asarray(product_path[product_index], dtype=float),
        reactant_tangent_sonic=_local_sonic_tangent(
            definition, reactant_path, reactant_index
        ),
        product_tangent_sonic=_local_sonic_tangent(
            definition, product_path, product_index
        ),
        remaining_arc_angstrom=remaining,
        reactant_step_angstrom=float(reactant_arc[reactant_index]),
        product_step_angstrom=float(product_arc[product_index]),
    )


def prepare_transition_state_freezing_string(
    exploration_manifest: Path | str,
    *,
    tier1_result: Path | str,
    tier0_energy_result: Path | str | None = None,
    endpoint_optimizer_summaries: Sequence[Path | str] | None = None,
    tier1_exploitation_failure: Path | str | None = None,
    executable: str = "xtb",
    nominal_nodes: int = 9,
    interpolation_images: int = 101,
    optimization_steps_per_node: int = 1,
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateFreezingString:
    """Freeze a Tier-2 request without launching energy or gradient evaluations."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    tier1_path = Path(tier1_result).expanduser().resolve()
    tier0_path = (
        None
        if tier0_energy_result is None
        else Path(tier0_energy_result).expanduser().resolve()
    )
    exploitation_failure_path = (
        None
        if tier1_exploitation_failure is None
        else Path(tier1_exploitation_failure).expanduser().resolve()
    )
    manifest = _read_object(manifest_path)
    tier1 = _read_object(tier1_path)
    if manifest.get("scientific_path") != "transition_state_search":
        raise ValueError("Tier-2 freezing string requires a TS-search manifest")
    path_builder = str(manifest.get("path_builder", ""))
    if path_builder not in _SUPPORTED_PATH_BUILDERS:
        raise ValueError(f"unsupported Tier-2 exploration path builder: {path_builder}")
    charge = int(manifest.get("charge", 0))
    multiplicity = int(manifest.get("multiplicity", 1))
    tier1_status = str(tier1.get("status", ""))
    escalation_evidence: dict[str, object]
    evidence_paths: tuple[Path, ...] = ()
    if tier1_status == "TIER1_OPTIMIZATION_INCOMPLETE":
        escalation_evidence = {"reason": "TIER1_OPTIMIZATION_INCOMPLETE"}
    elif tier1_status == "TIER2_REQUIRED_BRANCH_DISAGREEMENT":
        escalation_evidence = {"reason": "TIER2_REQUIRED_BRANCH_DISAGREEMENT"}
    elif tier1_status == "TIER1_COMPLETE":
        if exploitation_failure_path is None:
            raise ValueError(
                "complete Tier-1 data require a documented failed exact-Hessian "
                "exploitation before Tier-2 escalation"
            )
        escalation_evidence, evidence_paths = _validate_exact_hessian_escalation(
            exploitation_failure_path
        )
    else:
        raise ValueError("Tier-2 requires a documented Tier-1 escalation state")
    endpoint_paths = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["canonical_endpoint_geometries"]
    )
    endpoint_energies, endpoint_energy_source, endpoint_energy_paths = (
        _validate_endpoint_energy_source(
            tier0_path,
            endpoint_optimizer_summaries,
            endpoint_paths,
        )
    )
    if int(nominal_nodes) < 5:
        raise ValueError("Tier-2 nominal node count must be at least five")
    if int(interpolation_images) < 11 or int(interpolation_images) % 2 == 0:
        raise ValueError("Tier-2 dense interpolation needs an odd image count >= 11")
    if int(optimization_steps_per_node) != 1:
        raise ValueError("qualified Tier-2 freezing string uses exactly one step per node")

    root = manifest_path.parent / "freezing-string"
    if root.exists():
        raise FileExistsError(f"Tier-2 string directory already exists: {root}")
    root.mkdir()
    protected_paths = (
        manifest_path,
        tier1_path,
        Path(str(manifest["combined_sonic_definition"])).expanduser().resolve(),
        *endpoint_paths,
        *(Path(str(value)).expanduser().resolve() for value in manifest["image_paths"]),
        *endpoint_energy_paths,
        *evidence_paths,
    )
    implementation_paths = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (
            run_transition_state_freezing_string,
            build_exploration_orthogonal_model,
            optimize_geometry,
            realize_mixed_sonic_rigid_pose_endpoint_path,
            realize_rigid_pose_endpoint_path,
            realize_sonic_endpoint_block_progress_from_seed,
            realize_sonic_endpoint_progress_from_seed,
            realize_sonic_endpoint_scalar_progress_from_seed,
            evaluate_gic_values,
        )
    )
    protocol = ts_exploration_protocol_path()
    protected_paths = tuple(
        dict.fromkeys((*protected_paths, protocol, *implementation_paths))
    )
    for path in protected_paths:
        if not path.is_file():
            raise ValueError(f"invalid Tier-2 protected input: {path}")
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=2,
    )
    request_path = root / "freezing-string-request.json"
    request = {
        "schema": TS_GUESS_FREEZING_STRING_REQUEST_SCHEMA,
        "exploration_manifest": str(manifest_path),
        "tier1_result": str(tier1_path),
        "tier0_energy_result": None if tier0_path is None else str(tier0_path),
        "endpoint_energies_hartree": list(endpoint_energies),
        "endpoint_energy_source": endpoint_energy_source,
        "tier2_escalation": escalation_evidence,
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected_paths
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "charge": charge,
        "multiplicity": multiplicity,
        "executable": str(executable),
        "nominal_nodes": int(nominal_nodes),
        "interpolation_images": int(interpolation_images),
        "optimization_steps_per_node": 1,
        "frontier_concurrency": 2,
        "timeout_seconds": float(timeout_seconds),
        "string_contract": TIER2_STRING_CONTRACT,
        "path_builder": path_builder,
        "common_coordinate_count": int(manifest.get("common_definition_count", 0)),
        "path_realization_contract": _path_realization_contract(path_builder),
        "resources": resources.to_dict(),
    }
    request_path.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_freezing_string",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.freezing_string.v1/xtb",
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
    return PreparedTransitionStateFreezingString(
        request_path=str(request_path),
        launch_plan_path=str(plan_path),
        launch_plan=plan,
    )


def run_transition_state_freezing_string(request_path: Path | str) -> dict[str, object]:
    """Grow, relax once, and freeze local internal-coordinate frontier nodes."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    _validate_request(request, source)
    manifest = _read_object(Path(str(request["exploration_manifest"])))
    definition = gic_definition_from_dict(
        json.loads(Path(str(manifest["combined_sonic_definition"])).read_text(encoding="utf-8"))
    )
    endpoint_paths = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["canonical_endpoint_geometries"]
    )
    start = read_xyz(endpoint_paths[0])
    end = read_xyz(endpoint_paths[1])
    path_builder = str(request["path_builder"])
    endpoint_start_values = evaluate_gic_values(
        definition, coordinates_angstrom=start.coordinates_angstrom
    )
    endpoint_end_values = evaluate_gic_values(
        definition, coordinates_angstrom=end.coordinates_angstrom
    )
    endpoint_displacement = sonic_endpoint_displacement(
        definition, endpoint_start_values, endpoint_end_values
    )
    endpoint_displacement_norm2 = float(endpoint_displacement @ endpoint_displacement)
    persistent_scalar_gauge = path_builder in _SCALAR_PROGRESS_PATHS
    common_coordinate_count = int(request.get("common_coordinate_count", 0))
    path_constraints = (
        endpoint_path_block_constraint_matrix(
            definition,
            endpoint_start_values,
            endpoint_end_values,
            common_coordinate_count,
        )
        if persistent_scalar_gauge and common_coordinate_count
        else None
    )
    if persistent_scalar_gauge and endpoint_displacement_norm2 <= 1.0e-24:
        raise RuntimeError("reaction-kernel freezing string has zero endpoint progress")
    scaffold_coordinates = tuple(
        np.asarray(
            read_xyz(Path(str(value)).expanduser().resolve()).coordinates_angstrom,
            dtype=float,
        )
        for value in manifest["image_paths"]
    )
    initial_arc = float(_cartesian_arc(scaffold_coordinates)[-1])
    step_size = initial_arc / float(request["nominal_nodes"])

    resources = CalculationResources.from_dict(request["resources"])
    def build_backend() -> QMScanBackend:
        return QMScanBackend(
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
            },
        )
    settings = OptimizerSettings(
        max_steps=1,
        trust_radius=0.15,
        max_trust_radius=0.25,
        convergence_profile="geometry_seed",
        stationary_point="minimum",
        compute_final_hessian=False,
        verify_irc=False,
        coordinate_parallel_workers=1,
        resume=True,
    )
    root = source.parent
    reactant_nodes: list[dict[str, object]] = [
        _endpoint_record(
            "reactant",
            endpoint_paths[0],
            float(request["endpoint_energies_hartree"][0]),
            str(request["endpoint_energy_source"]["kind"]),
        )
    ]
    product_nodes: list[dict[str, object]] = [
        _endpoint_record(
            "product",
            endpoint_paths[1],
            float(request["endpoint_energies_hartree"][-1]),
            str(request["endpoint_energy_source"]["kind"]),
        )
    ]
    reactant_frontier = np.asarray(start.coordinates_angstrom, dtype=float)
    product_frontier = np.asarray(end.coordinates_angstrom, dtype=float)
    cycle = 0
    while True:
        if cycle >= int(request["nominal_nodes"]):
            raise RuntimeError("freezing string did not close within its nominal-node safety bound")
        cycle_start = reactant_frontier.copy()
        cycle_end = product_frontier.copy()
        proposal = _build_frontier_proposal(
            definition,
            start.atoms,
            cycle_start,
            cycle_end,
            path_builder=path_builder,
            images=int(request["interpolation_images"]),
            step_size_angstrom=step_size,
            endpoint_start_coordinates_angstrom=start.coordinates_angstrom,
            endpoint_end_coordinates_angstrom=end.coordinates_angstrom,
            common_coordinate_count=common_coordinate_count,
        )
        if proposal is None:
            break
        cycle += 1
        reactant_arguments = {
            "root": root,
            "side": "reactant",
            "cycle": cycle,
            "seed": proposal.reactant_seed,
            "atoms": start.atoms,
            "definition": definition,
            "local_start": cycle_start,
            "local_end": cycle_end,
            "path_tangent_sonic": (
                None
                if path_constraints is not None
                else endpoint_displacement
                if persistent_scalar_gauge
                else proposal.reactant_tangent_sonic
            ),
            "path_constraint_sonic": path_constraints,
            "backend": build_backend(),
            "settings": settings,
            "timeout_seconds": float(request["timeout_seconds"]),
            "local_arc": proposal.remaining_arc_angstrom,
            "interpolation_step": proposal.reactant_step_angstrom,
            "endpoint_start_values": (
                endpoint_start_values if persistent_scalar_gauge else None
            ),
            "endpoint_displacement": (
                endpoint_displacement if persistent_scalar_gauge else None
            ),
        }
        product_arguments: dict[str, object] | None = None
        if proposal.product_seed is not None:
            product_arguments = {
                "root": root,
                "side": "product",
                "cycle": cycle,
                "seed": proposal.product_seed,
                "atoms": start.atoms,
                "definition": definition,
                "local_start": cycle_start,
                "local_end": cycle_end,
                "path_tangent_sonic": (
                    None
                    if path_constraints is not None
                    else endpoint_displacement
                    if persistent_scalar_gauge
                    else proposal.product_tangent_sonic
                ),
                "path_constraint_sonic": path_constraints,
                "backend": build_backend(),
                "settings": settings,
                "timeout_seconds": float(request["timeout_seconds"]),
                "local_arc": proposal.remaining_arc_angstrom,
                "interpolation_step": float(proposal.product_step_angstrom),
                "endpoint_start_values": (
                    endpoint_start_values if persistent_scalar_gauge else None
                ),
                "endpoint_displacement": (
                    endpoint_displacement if persistent_scalar_gauge else None
                ),
            }
        if product_arguments is None:
            reactant_record = _relax_and_freeze(**reactant_arguments)
            product_record = None
        else:
            with ThreadPoolExecutor(
                max_workers=int(request["frontier_concurrency"])
            ) as pool:
                reactant_future = pool.submit(_relax_and_freeze, **reactant_arguments)
                product_future = pool.submit(_relax_and_freeze, **product_arguments)
                reactant_record = reactant_future.result()
                product_record = product_future.result()
        reactant_nodes.append(reactant_record)
        _validate_monotone_endpoint_progress(
            reactant_nodes, side="reactant", enabled=persistent_scalar_gauge
        )
        reactant_frontier = np.asarray(
            read_xyz(Path(str(reactant_record["geometry"]))).coordinates_angstrom
        )
        _write_progress(root, reactant_nodes, product_nodes, cycle, "reactant")
        if product_record is None:
            break
        product_nodes.append(product_record)
        _validate_monotone_endpoint_progress(
            product_nodes, side="product", enabled=persistent_scalar_gauge
        )
        product_frontier = np.asarray(
            read_xyz(Path(str(product_record["geometry"]))).coordinates_angstrom
        )
        _write_progress(root, reactant_nodes, product_nodes, cycle, "product")

    ordered = reactant_nodes + list(reversed(product_nodes))
    energies = tuple(float(node["energy_hartree"]) for node in ordered)
    fractions = tuple(float(value) for value in _normalized_node_arc(ordered))
    status, selection_payload = _classify_and_write_string_profile(
        root,
        definition,
        start.atoms,
        ordered,
        fractions,
        energies,
        path_builder=path_builder,
    )
    payload: dict[str, object] = {
        "schema": TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
        "status": status,
        "request_path": str(source),
        "initial_arc_angstrom": initial_arc,
        "step_size_angstrom": step_size,
        "nodes": ordered,
        "node_fractions": fractions,
        "energies_hartree": energies,
        "selection": selection_payload,
        "path_builder": path_builder,
        "path_realization_contract": str(request["path_realization_contract"]),
        "energy_evaluations": sum(int(node.get("energy_evaluations", 0)) for node in ordered),
        "gradient_evaluations": sum(int(node.get("gradient_evaluations", 0)) for node in ordered),
    }
    (root / "freezing-string-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def reclassify_transition_state_freezing_string_result(
    result_path: Path | str,
) -> dict[str, object]:
    """Reapply the pure profile classifier without any electronic calculation."""

    source = Path(result_path).expanduser().resolve()
    payload = _read_object(source)
    if payload.get("schema") != TS_GUESS_FREEZING_STRING_RESULT_SCHEMA:
        raise ValueError("unsupported Tier-2 result for profile reclassification")
    request = _read_object(Path(str(payload["request_path"])).expanduser().resolve())
    if request.get("schema") != TS_GUESS_FREEZING_STRING_REQUEST_SCHEMA or request.get(
        "string_contract"
    ) != TIER2_STRING_CONTRACT:
        raise ValueError("unsupported Tier-2 request for profile reclassification")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid Tier-2 protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if path.suffix == ".py":
            continue
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"Tier-2 scientific input changed after execution: {path}")
    manifest = _read_object(Path(str(request["exploration_manifest"])))
    definition = gic_definition_from_dict(
        json.loads(Path(str(manifest["combined_sonic_definition"])).read_text(encoding="utf-8"))
    )
    endpoint = read_xyz(Path(str(manifest["canonical_endpoint_geometries"][0])))
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 3:
        raise ValueError("Tier-2 result has no complete ordered string")
    fractions = tuple(float(value) for value in payload["node_fractions"])
    energies = tuple(float(value) for value in payload["energies_hartree"])
    status, selection = _classify_and_write_string_profile(
        source.parent,
        definition,
        endpoint.atoms,
        nodes,
        fractions,
        energies,
        path_builder=str(request.get("path_builder", _MIXED_POSE_PATH)),
    )
    payload["status"] = status
    payload["selection"] = selection
    payload["profile_reclassified_without_qm"] = True
    source.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _relax_and_freeze(
    root: Path,
    *,
    side: str,
    cycle: int,
    seed: np.ndarray,
    atoms: Sequence[str],
    definition,
    local_start: np.ndarray,
    local_end: np.ndarray,
    path_tangent_sonic: np.ndarray | None,
    path_constraint_sonic: np.ndarray | None,
    backend: QMScanBackend,
    settings: OptimizerSettings,
    timeout_seconds: float,
    local_arc: float,
    interpolation_step: float,
    endpoint_start_values: np.ndarray | None = None,
    endpoint_displacement: np.ndarray | None = None,
) -> dict[str, object]:
    node_root = root / side / f"node-{cycle:03d}"
    node_root.mkdir(parents=True, exist_ok=True)
    seed_xyz = node_root / "seed.xyz"
    write_xyz(seed_xyz, atoms, seed, comment=f"Tier-2 {side} frontier {cycle}", precision=16)
    local_definition, model = build_exploration_orthogonal_model(
        seed_xyz,
        node_root / "seed.xyzin",
        definition,
        local_start,
        local_end,
        path_tangent_sonic=path_tangent_sonic,
        path_constraint_sonic=path_constraint_sonic,
    )
    del local_definition
    result = optimize_geometry(
        node_root / "seed.xyzin",
        run_dir=node_root / "link",
        coordinate_model=model,
        backend=backend,
        settings=settings,
        timeout=timeout_seconds,
    )
    final_xyz = node_root / "frozen.xyz"
    write_xyz(
        final_xyz,
        atoms,
        result.final_coordinates_angstrom,
        comment=f"Tier-2 frozen {side} frontier {cycle}",
        precision=16,
    )
    record: dict[str, object] = {
        "side": side,
        "cycle": cycle,
        "geometry": str(final_xyz),
        "seed_geometry": str(seed_xyz),
        "energy_hartree": float(result.final_energy_hartree),
        "optimization_steps": len(result.iterations),
        "optimizer_status": result.status,
        "last_step_status": result.iterations[-1].status if result.iterations else "initial",
        "energy_evaluations": int(result.energy_evaluations),
        "gradient_evaluations": int(result.gradient_evaluations),
        "local_frontier_arc_angstrom": float(local_arc),
        "interpolation_step_angstrom": float(interpolation_step),
        "summary": str(result.summary_path),
    }
    if endpoint_start_values is not None or endpoint_displacement is not None:
        if endpoint_start_values is None or endpoint_displacement is None:
            raise ValueError("persistent endpoint progress gauge is incomplete")
        displacement = np.asarray(endpoint_displacement, dtype=float).reshape(-1)
        denominator = float(displacement @ displacement)
        if denominator <= 1.0e-24:
            raise ValueError("persistent endpoint progress gauge has zero rank")
        values = evaluate_gic_values(
            definition,
            coordinates_angstrom=np.asarray(result.final_coordinates_angstrom, dtype=float),
        )
        progress_delta = sonic_endpoint_displacement(
            definition,
            np.asarray(endpoint_start_values, dtype=float),
            values,
        )
        record["endpoint_progress"] = float(
            displacement @ progress_delta / denominator
        )
        record["progress_gauge"] = "PERSISTENT_ENDPOINT_REACTION_DIRECTION"
    (node_root / "node-result.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def _validate_monotone_endpoint_progress(
    nodes: Sequence[Mapping[str, object]],
    *,
    side: str,
    enabled: bool,
    tolerance: float = 5.0e-8,
) -> None:
    """Reject a frozen scalar-path node that reverses endpoint progress."""

    if not enabled or len(nodes) < 2:
        return
    current = nodes[-1].get("endpoint_progress")
    if current is None:
        raise RuntimeError("persistent endpoint progress was not recorded")
    previous = nodes[-2].get("endpoint_progress")
    if previous is None:
        previous = 0.0 if side == "reactant" else 1.0
    delta = float(current) - float(previous)
    if side == "reactant":
        monotone = delta >= -float(tolerance)
    elif side == "product":
        monotone = delta <= float(tolerance)
    else:
        raise ValueError(f"unsupported freezing-string side: {side}")
    if not monotone:
        raise RuntimeError(
            "freezing-string persistent endpoint progress reversed: "
            f"side={side} previous={float(previous):.12g} "
            f"current={float(current):.12g} tolerance={float(tolerance):.3g}"
        )


def _endpoint_record(
    side: str,
    geometry: Path,
    energy: float,
    energy_source: str,
) -> dict[str, object]:
    return {
        "side": side,
        "cycle": 0,
        "geometry": str(geometry),
        "energy_hartree": float(energy),
        "optimization_steps": 0,
        "energy_evaluations": 0,
        "gradient_evaluations": 0,
        "source": f"protected {energy_source} endpoint energy",
    }


def _classify_and_write_string_profile(
    root: Path,
    definition,
    atom_symbols: Sequence[str],
    nodes: Sequence[Mapping[str, object]],
    fractions: Sequence[float],
    energies: Sequence[float],
    *,
    path_builder: str = _MIXED_POSE_PATH,
) -> tuple[str, dict[str, object] | None]:
    maxima = _strict_local_maximum_indices(energies)
    if not maxima:
        maximum = int(np.argmax(np.asarray(energies, dtype=float)))
        return (
            "TIER3_REQUIRED_ENDPOINT_OR_UNBRACKETED_MAXIMUM",
            {
                "discrete_index": maximum,
                "geometry": nodes[maximum]["geometry"],
                "reason": "the frozen string has no strict bracketed interior maximum",
            },
        )
    candidates = tuple(
        _write_local_maximum_candidate(
            root,
            definition,
            atom_symbols,
            nodes,
            fractions,
            energies,
            index,
            ordinal,
            path_builder=path_builder,
        )
        for ordinal, index in enumerate(maxima, start=1)
    )
    if len(candidates) > 1:
        return (
            "TIER3_REQUIRED_MULTISTEP_STRING",
            {
                "local_maxima_indices": list(maxima),
                "candidate_count": len(candidates),
                "candidates": list(candidates),
                "reason": "multiple strict maxima are separated by an interior path minimum",
            },
        )
    candidate = dict(candidates[0])
    selected_path = root / "selected-interpolated.xyz"
    selected_path.write_bytes(Path(str(candidate["geometry"])).read_bytes())
    candidate["geometry"] = str(selected_path)
    return TIER2_COMPLETE_STATUS, candidate


def classify_transition_state_string_profile(
    root: Path,
    definition,
    atom_symbols: Sequence[str],
    nodes: Sequence[Mapping[str, object]],
    fractions: Sequence[float],
    energies: Sequence[float],
    *,
    path_builder: str = _MIXED_POSE_PATH,
) -> tuple[str, dict[str, object] | None]:
    """Classify one complete ordered string and materialize its TS candidates."""

    return _classify_and_write_string_profile(
        root,
        definition,
        atom_symbols,
        nodes,
        fractions,
        energies,
        path_builder=path_builder,
    )


def _strict_local_maximum_indices(energies: Sequence[float]) -> tuple[int, ...]:
    values = tuple(float(value) for value in energies)
    if len(values) < 3 or not np.all(np.isfinite(values)):
        raise ValueError("string profile requires at least three finite energies")
    return tuple(
        index
        for index in range(1, len(values) - 1)
        if values[index] > values[index - 1] and values[index] > values[index + 1]
    )


def _write_local_maximum_candidate(
    root: Path,
    definition,
    atom_symbols: Sequence[str],
    nodes: Sequence[Mapping[str, object]],
    fractions: Sequence[float],
    energies: Sequence[float],
    index: int,
    ordinal: int,
    *,
    path_builder: str,
) -> dict[str, object]:
    estimate = fit_sonic_path_energy_maximum(
        fractions[index - 1 : index + 2],
        energies[index - 1 : index + 2],
    )
    left_index, right_index = index - 1, index + 1
    local_fraction = (
        (estimate.fraction - fractions[left_index])
        / (fractions[right_index] - fractions[left_index])
    )
    left_geometry = read_xyz(Path(str(nodes[left_index]["geometry"])))
    right_geometry = read_xyz(Path(str(nodes[right_index]["geometry"])))
    if path_builder == _MIXED_POSE_PATH:
        selected_image = realize_mixed_sonic_rigid_pose_endpoint_fraction(
            definition,
            atom_symbols,
            left_geometry.coordinates_angstrom,
            right_geometry.coordinates_angstrom,
            local_fraction,
        )
    elif path_builder == _RIGID_POSE_PATH:
        selected_image = realize_rigid_pose_endpoint_fraction(
            definition,
            left_geometry.coordinates_angstrom,
            right_geometry.coordinates_angstrom,
            local_fraction,
        )
    else:
        realize = (
            realize_sonic_endpoint_scalar_progress_from_seed
            if path_builder in _SCALAR_PROGRESS_PATHS
            else realize_sonic_endpoint_progress_from_seed
        )
        selected_image = realize(
            definition,
            atom_symbols,
            left_geometry.coordinates_angstrom,
            right_geometry.coordinates_angstrom,
            left_geometry.coordinates_angstrom,
            local_fraction,
        )
    candidate_path = root / f"candidate-{ordinal:03d}-interpolated.xyz"
    write_xyz(
        candidate_path,
        atom_symbols,
        selected_image.coordinates_angstrom,
        comment=f"Tier-2 local string-energy maximum candidate {ordinal}",
        precision=16,
    )
    return {
        "discrete_index": int(index),
        "bracket_indices": [left_index, index, right_index],
        "interpolated_fraction": float(estimate.fraction),
        "local_bracket_fraction": float(local_fraction),
        "estimated_energy_hartree": float(estimate.estimated_energy_hartree),
        "curvature_hartree": float(estimate.curvature_hartree),
        "discrete_geometry": nodes[index]["geometry"],
        "geometry": str(candidate_path),
    }


def _write_progress(
    root: Path,
    reactant_nodes: Sequence[Mapping[str, object]],
    product_nodes: Sequence[Mapping[str, object]],
    cycle: int,
    last_completed_side: str,
) -> None:
    payload = {
        "schema": "matrix.keymaker.ts_guess_freezing_string_progress.v1",
        "cycle": int(cycle),
        "last_completed_side": str(last_completed_side),
        "reactant_nodes": list(reactant_nodes),
        "product_nodes": list(product_nodes),
    }
    (root / "freezing-string-progress.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _cartesian_arc(path: Sequence[np.ndarray]) -> np.ndarray:
    arc = np.zeros(len(path), dtype=float)
    for index in range(1, len(path)):
        previous = np.asarray(path[index - 1], dtype=float)
        aligned = kabsch_align(np.asarray(path[index], dtype=float), previous)
        arc[index] = arc[index - 1] + float(np.linalg.norm(aligned - previous))
    return arc


def _local_sonic_tangent(
    definition,
    path: Sequence[np.ndarray],
    index: int,
) -> np.ndarray:
    if index <= 0 or index >= len(path) - 1:
        raise ValueError("freezing-string tangent requires an interior dense-path image")
    before = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(path[index - 1], dtype=float),
    )
    after = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(path[index + 1], dtype=float),
    )
    tangent = sonic_endpoint_displacement(definition, before, after)
    if float(np.linalg.norm(tangent)) <= 1.0e-12:
        raise RuntimeError("freezing-string local SONIC tangent has zero rank")
    return tangent


def _normalized_node_arc(nodes: Sequence[Mapping[str, object]]) -> np.ndarray:
    coordinates = tuple(
        np.asarray(read_xyz(Path(str(node["geometry"]))).coordinates_angstrom, dtype=float)
        for node in nodes
    )
    arc = _cartesian_arc(coordinates)
    if float(arc[-1]) <= 0.0:
        raise RuntimeError("freezing string has zero Cartesian arc length")
    return arc / float(arc[-1])


def _validate_endpoint_energy_source(
    tier0_path: Path | None,
    endpoint_optimizer_summaries: Sequence[Path | str] | None,
    endpoint_paths: Sequence[Path],
) -> tuple[tuple[float, float], dict[str, object], tuple[Path, ...]]:
    if tier0_path is not None and endpoint_optimizer_summaries is not None:
        raise ValueError("choose one protected Tier-2 endpoint-energy source")
    if tier0_path is not None:
        tier0 = _read_object(tier0_path)
        if tier0.get("schema") not in {
            None,
            "matrix.keymaker.ts_guess_energy_scan_result.v1",
        } or tier0.get("status") not in {
            "READY_FOR_STANDARD_EXPLOITATION",
            "TIER1_ORTHOGONAL_RELAXATION_REQUIRED",
        }:
            raise ValueError("Tier-2 requires a completed protected Tier-0 energy scan")
        energies = tuple(float(value) for value in tier0.get("energies_hartree", ()))
        if len(energies) < 2 or not np.all(np.isfinite((energies[0], energies[-1]))):
            raise ValueError("Tier-0 escalation lacks finite endpoint energies")
        return (
            (energies[0], energies[-1]),
            {"kind": "TIER0_ENERGY_SCAN", "path": str(tier0_path)},
            (tier0_path,),
        )
    raw_summaries = tuple(endpoint_optimizer_summaries or ())
    if len(raw_summaries) != 2:
        raise ValueError(
            "Tier-2 requires either a Tier-0 energy result or two certified "
            "endpoint optimizer summaries"
        )
    summary_paths = tuple(Path(value).expanduser().resolve() for value in raw_summaries)
    energies: list[float] = []
    rms_values: list[float] = []
    for index, (summary_path, endpoint_path) in enumerate(
        zip(summary_paths, endpoint_paths, strict=True)
    ):
        summary = _read_object(summary_path)
        if (
            summary.get("converged") is not True
            or summary.get("stationary_point") != "minimum"
            or summary.get("exact_final_hessian") is not True
            or int(summary.get("final_hessian_index", -1)) != 0
        ):
            raise ValueError(
                f"Tier-2 endpoint {index} is not a certified exact index-zero minimum"
            )
        energy = float(summary.get("final_energy_hartree", np.nan))
        coordinates = np.asarray(summary.get("final_coordinates_angstrom"), dtype=float)
        endpoint = read_xyz(endpoint_path)
        if not np.isfinite(energy) or coordinates.shape != endpoint.coordinates_angstrom.shape:
            raise ValueError(f"Tier-2 endpoint {index} optimizer summary is malformed")
        aligned = kabsch_align(coordinates, endpoint.coordinates_angstrom)
        rms = float(
            np.sqrt(np.mean(np.sum((aligned - endpoint.coordinates_angstrom) ** 2, axis=1)))
        )
        if rms > 1.0e-6:
            raise ValueError(
                f"Tier-2 endpoint {index} summary does not reproduce its canonical geometry: "
                f"rms={rms:.6g} angstrom"
            )
        energies.append(energy)
        rms_values.append(rms)
    return (
        (energies[0], energies[1]),
        {
            "kind": "CERTIFIED_EXACT_INDEX_ZERO_MINIMA",
            "optimizer_summaries": [str(path) for path in summary_paths],
            "canonical_geometry_rms_angstrom": rms_values,
        },
        summary_paths,
    )


def _validate_exact_hessian_escalation(
    failure_path: Path,
) -> tuple[dict[str, object], tuple[Path, ...]]:
    """Validate a failed standard exploitation before reopening exploration."""

    failure = _read_object(failure_path)
    if failure.get("schema") != "matrix.keymaker.ts_guess_exploitation_failure.v1":
        raise ValueError("Tier-2 exact-Hessian escalation has an unsupported failure record")
    request_path = Path(str(failure.get("request_path", ""))).expanduser().resolve()
    if not request_path.is_file() or request_path.parent != failure_path.parent:
        raise ValueError("Tier-2 exact-Hessian escalation does not identify its request")
    request = _read_object(request_path)
    if (
        request.get("schema") != "matrix.keymaker.ts_guess_exploitation_request.v1"
        or request.get("exact_final_hessian_required") is not True
        or int(request.get("required_final_hessian_index", -1)) != 1
    ):
        raise ValueError("Tier-2 escalation requires a standard exact index-one request")
    match = re.fullmatch(
        r"exact IRC initiation requires one negative optimizer-Hessian mode; found (\d+)",
        str(failure.get("message", "")),
    )
    if match is None:
        raise ValueError("Tier-2 escalation is not an exact-Hessian index failure")
    observed_index = int(match.group(1))
    if observed_index == 1:
        raise ValueError("an exact index-one result cannot escalate back to Tier 2")
    hessian_path = failure_path.parent / "link" / "final_cartesian_hessian.json"
    hessian = _read_object(hessian_path)
    if hessian.get("schema") != "matrix.link.final_cartesian_hessian.v1":
        raise ValueError("Tier-2 escalation lacks the exact Cartesian Hessian artifact")
    atoms = hessian.get("atoms")
    matrix = np.asarray(hessian.get("hessian"), dtype=float)
    if not isinstance(atoms, list) or matrix.shape != (3 * len(atoms), 3 * len(atoms)):
        raise ValueError("Tier-2 escalation exact Cartesian Hessian is malformed")
    return (
        {
            "reason": "TIER1_COMPLETE_BUT_EXPLOITATION_EXACT_HESSIAN_INDEX_MISMATCH",
            "observed_hessian_index": observed_index,
            "required_hessian_index": 1,
            "failure_record": str(failure_path),
            "exploitation_request": str(request_path),
            "exact_cartesian_hessian": str(hessian_path),
        },
        (failure_path, request_path, hessian_path),
    )


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_GUESS_FREEZING_STRING_REQUEST_SCHEMA:
        raise ValueError("unsupported Tier-2 freezing-string request")
    if request.get("string_contract") != TIER2_STRING_CONTRACT:
        raise ValueError("unsupported Tier-2 freezing-string contract")
    path_builder = str(request.get("path_builder", ""))
    if path_builder not in _SUPPORTED_PATH_BUILDERS:
        raise ValueError("Tier-2 request has an unsupported exploration path builder")
    if request.get("path_realization_contract") != _path_realization_contract(path_builder):
        raise ValueError("Tier-2 path builder contradicts its realization contract")
    if int(request.get("optimization_steps_per_node", 0)) != 1:
        raise ValueError("Tier-2 request changed the one-step freezing contract")
    resources = CalculationResources.from_dict(request["resources"])
    if int(request.get("frontier_concurrency", 0)) != 2:
        raise ValueError("Tier-2 freezing string requires two concurrent frontiers")
    if resources.concurrent_jobs != 2:
        raise ValueError("Tier-2 resources contradict the frontier concurrency")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid Tier-2 protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"Tier-2 protected input changed after preflight: {path}")
    manifest = Path(str(request["exploration_manifest"])).expanduser().resolve()
    if source.parent != manifest.parent / "freezing-string":
        raise ValueError("Tier-2 request directory contradicts its exploration manifest")


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run an authorized Tier-2 TS freezing string")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_transition_state_freezing_string(args.request)
    except Exception as exc:
        failure = {
            "schema": "matrix.keymaker.ts_guess_freezing_string_failure.v1",
            "request_path": str(args.request.expanduser().resolve()),
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        args.request.expanduser().resolve().parent.joinpath(
            "freezing-string-failure.json"
        ).write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FreezingStringFrontierSelection",
    "FreezingStringFrontierProposal",
    "PreparedTransitionStateFreezingString",
    "TIER2_STRING_CONTRACT",
    "TS_GUESS_FREEZING_STRING_REQUEST_SCHEMA",
    "TS_GUESS_FREEZING_STRING_RESULT_SCHEMA",
    "classify_transition_state_string_profile",
    "prepare_transition_state_freezing_string",
    "reclassify_transition_state_freezing_string_result",
    "run_transition_state_freezing_string",
    "select_freezing_string_frontiers",
]
