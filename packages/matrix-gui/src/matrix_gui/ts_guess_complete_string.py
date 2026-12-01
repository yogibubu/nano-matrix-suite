"""Authorized Tier-3 complete SONIC/quaternion string relaxation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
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

from .ts_guess_freezing_string import (
    TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
    _strict_local_maximum_indices,
    classify_transition_state_string_profile,
)
from .ts_guess_relaxed_scan import build_exploration_orthogonal_model
from .ts_guess_protocol import ts_exploration_protocol_path
from .ts_tier_contract import (
    TIER2_COMPLETE_STATUS,
    TIER3_BRACKETED_COMPLETE_STATUS,
    TIER3_MULTISTEP_COMPLETE_STATUS,
    TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA,
)


TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA = "matrix.keymaker.ts_guess_complete_string_request.v1"
TS_GUESS_LOCAL_STRING_QUALIFICATION_SCHEMA = (
    "matrix.keymaker.ts_guess_local_string_qualification.v1"
)
TIER3_LOCAL_STRING_QUALIFICATION_CONTRACT = "PERSISTENT_THREE_NODE_LOCAL_MAXIMUM_V1"
TIER3_STRING_CONTRACT = "FULL_INTERNAL_COORDINATE_STRING_C1_V3"
TIER3_TANGENT_POLICY = "ENERGY_WEIGHTED_IMPROVED_STRING_TANGENT"
TIER3_INITIAL_TRUST_RADIUS_ANGSTROM = 0.15
TIER3_MINIMUM_TRIAL_TRUST_RADIUS_ANGSTROM = 1.0e-3
TIER3_ADAPTIVE_REFINEMENT_ANGLE_DEGREES = 45.0
TIER3_ADAPTIVE_REFINEMENT_MAXIMUM_NEW_NODES = 4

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
class PreparedTransitionStateCompleteString:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


@dataclass(frozen=True)
class ArcReparameterizationTarget:
    segment_index: int
    segment_fraction: float


def complete_string_arc_targets(
    segment_arcs_angstrom: Sequence[Sequence[float] | np.ndarray],
    node_count: int,
) -> tuple[ArcReparameterizationTarget, ...]:
    """Map equal global arc positions onto piecewise dense path parameters."""

    count = int(node_count)
    if count < 3 or len(segment_arcs_angstrom) < 1:
        raise ValueError("complete-string reparameterization needs at least three nodes")
    arcs = tuple(np.asarray(values, dtype=float).reshape(-1) for values in segment_arcs_angstrom)
    if any(
        values.size < 2
        or not np.all(np.isfinite(values))
        or abs(float(values[0])) > 1.0e-12
        or np.any(np.diff(values) <= 0.0)
        for values in arcs
    ):
        raise ValueError("each dense segment arc must be finite and strictly increasing from zero")
    lengths = np.asarray([float(values[-1]) for values in arcs], dtype=float)
    boundaries = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(boundaries[-1])
    if total <= 0.0:
        raise ValueError("complete string has zero arc length")

    targets: list[ArcReparameterizationTarget] = []
    for target in np.linspace(0.0, total, count)[1:-1]:
        segment = min(int(np.searchsorted(boundaries, target, side="right") - 1), len(arcs) - 1)
        local_target = float(target - boundaries[segment])
        local_arc = arcs[segment]
        right = min(int(np.searchsorted(local_arc, local_target, side="right")), local_arc.size - 1)
        left = max(right - 1, 0)
        denominator = float(local_arc[right] - local_arc[left])
        local_weight = float((local_target - local_arc[left]) / denominator)
        fraction = (float(left) + local_weight) / float(local_arc.size - 1)
        targets.append(ArcReparameterizationTarget(segment, fraction))
    return tuple(targets)


def complete_string_progress_targets(node_count: int) -> tuple[float, ...]:
    """Return the uniform immutable-gauge positions for internal nodes."""

    count = int(node_count)
    if count < 3:
        raise ValueError("complete-string progress needs at least three nodes")
    return tuple(float(index) / float(count - 1) for index in range(1, count - 1))


def prepare_transition_state_complete_string(
    tier2_result: Path | str,
    *,
    tier2_exploitation_failure: Path | str | None = None,
    executable: str = "xtb",
    maximum_sweeps: int = 6,
    dense_images_per_segment: int = 21,
    transverse_gradient_tolerance: float = 1.0e-3,
    reparameterization_displacement_tolerance_angstrom: float = 1.8e-3,
    concurrent_jobs: int = 3,
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateCompleteString:
    """Freeze a Tier-3 request without launching energy or gradient evaluations."""

    tier2_path = Path(tier2_result).expanduser().resolve()
    tier2 = _read_object(tier2_path)
    if tier2.get("schema") != TS_GUESS_FREEZING_STRING_RESULT_SCHEMA:
        raise ValueError("Tier-3 requires a supported Tier-2 result")
    tier2_status = str(tier2.get("status", ""))
    escalation_paths: tuple[Path, ...] = ()
    if tier2_status == "TIER3_REQUIRED_MULTISTEP_STRING":
        escalation = {"reason": "TIER2_MULTISTEP_PROFILE"}
    elif tier2_status == "TIER2_COMPLETE_BRACKETED_MAXIMUM":
        if tier2_exploitation_failure is None:
            raise ValueError(
                "a bracketed Tier-2 maximum requires a documented exhausted "
                "standard exploitation before Tier-3 escalation"
            )
        escalation, escalation_paths = _validate_tier2_exploitation_escalation(
            tier2_path,
            Path(tier2_exploitation_failure).expanduser().resolve(),
        )
    else:
        raise ValueError(
            "Tier-3 complete string requires a documented multistep Tier-2 path "
            "or an exhausted exploitation from a bracketed Tier-2 maximum"
        )
    nodes = tier2.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 5:
        raise ValueError("Tier-3 requires a complete Tier-2 string with at least five nodes")
    if int(maximum_sweeps) <= 0:
        raise ValueError("Tier-3 maximum sweeps must be positive")
    if int(dense_images_per_segment) < 5 or int(dense_images_per_segment) % 2 == 0:
        raise ValueError("Tier-3 dense segment interpolation needs an odd image count >= 5")
    if int(concurrent_jobs) <= 0 or int(concurrent_jobs) > len(nodes) - 2:
        raise ValueError("Tier-3 concurrency must fit the number of internal string nodes")
    for label, value in (
        ("transverse gradient tolerance", transverse_gradient_tolerance),
        (
            "reparameterization displacement tolerance",
            reparameterization_displacement_tolerance_angstrom,
        ),
    ):
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"Tier-3 {label} must be finite and positive")

    tier2_request = Path(str(tier2["request_path"])).expanduser().resolve()
    request2 = _read_object(tier2_request)
    manifest_path = Path(str(request2["exploration_manifest"])).expanduser().resolve()
    manifest = _read_object(manifest_path)
    path_builder = str(manifest.get("path_builder", ""))
    if path_builder not in _SUPPORTED_PATH_BUILDERS:
        raise ValueError(f"unsupported Tier-3 path builder: {path_builder}")
    charge = int(manifest.get("charge", 0))
    multiplicity = int(manifest.get("multiplicity", 1))

    root = tier2_path.parent / "complete-string"
    if root.exists():
        raise FileExistsError(f"Tier-3 string directory already exists: {root}")
    root.mkdir()
    node_paths = tuple(
        Path(str(node["geometry"])).expanduser().resolve()
        for node in nodes
        if isinstance(node, Mapping)
    )
    protected_paths = (
        tier2_path,
        tier2_request,
        manifest_path,
        ts_exploration_protocol_path(),
        Path(str(manifest["combined_sonic_definition"])).expanduser().resolve(),
        *node_paths,
        *(
            Path(str(value)).expanduser().resolve()
            for value in manifest["canonical_endpoint_geometries"]
        ),
        *escalation_paths,
    )
    implementation_paths = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (
            run_transition_state_complete_string,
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
    protected_paths = tuple(dict.fromkeys((*protected_paths, *implementation_paths)))
    for path in protected_paths:
        if not path.is_file():
            raise ValueError(f"invalid Tier-3 protected input: {path}")

    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=int(concurrent_jobs),
    )
    internal_nodes = len(nodes) - 2
    optimization_steps_per_node = 20 if path_builder in _SCALAR_PROGRESS_PATHS else 1
    maximum_trial_attempts = (
        1
        if optimization_steps_per_node > 1
        else _bounded_trust_attempt_count(
            TIER3_INITIAL_TRUST_RADIUS_ANGSTROM,
            TIER3_MINIMUM_TRIAL_TRUST_RADIUS_ANGSTROM,
        )
    )
    maximum_node_steps = internal_nodes * int(maximum_sweeps) * optimization_steps_per_node
    request_path = root / "complete-string-request.json"
    request = {
        "schema": TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA,
        "tier2_result": str(tier2_path),
        "tier3_escalation": escalation,
        "exploration_manifest": str(manifest_path),
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected_paths
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "charge": charge,
        "multiplicity": multiplicity,
        "executable": str(executable),
        "node_count": len(nodes),
        "internal_node_count": internal_nodes,
        "maximum_sweeps": int(maximum_sweeps),
        "optimization_steps_per_node_per_sweep": optimization_steps_per_node,
        "maximum_trial_attempts_per_node": maximum_trial_attempts,
        "minimum_trial_trust_radius_angstrom": (TIER3_MINIMUM_TRIAL_TRUST_RADIUS_ANGSTROM),
        "maximum_node_optimization_steps": maximum_node_steps,
        "maximum_energy_evaluations": (2 * maximum_node_steps * maximum_trial_attempts),
        "maximum_gradient_evaluations": (2 * maximum_node_steps * maximum_trial_attempts),
        "dense_images_per_segment": int(dense_images_per_segment),
        "transverse_gradient_tolerance": float(transverse_gradient_tolerance),
        "reparameterization_displacement_tolerance_angstrom": float(
            reparameterization_displacement_tolerance_angstrom
        ),
        "timeout_seconds_per_evaluation": float(timeout_seconds),
        "string_contract": TIER3_STRING_CONTRACT,
        "tangent_policy": TIER3_TANGENT_POLICY,
        "path_builder": path_builder,
        "common_coordinate_count": int(manifest.get("common_definition_count", 0)),
        "resources": resources.to_dict(),
    }
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_complete_string",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.complete_string.v1/xtb",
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
    return PreparedTransitionStateCompleteString(
        request_path=str(request_path),
        launch_plan_path=str(plan_path),
        launch_plan=plan,
    )


def prepare_transition_state_complete_string_continuation(
    previous_result: Path | str,
) -> PreparedTransitionStateCompleteString:
    """Freeze a new bounded Tier-3 segment from an incomplete prior segment."""

    result_path = Path(previous_result).expanduser().resolve()
    result = _read_object(result_path)
    if result.get("schema") != TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA:
        raise ValueError("Tier-3 continuation requires a supported prior result")
    if result.get("status") != "TIER3_INCOMPLETE_AT_SAFETY_BOUND":
        raise ValueError("Tier-3 continuation requires an incomplete bounded segment")
    prior_request_path = Path(str(result["request_path"])).expanduser().resolve()
    prior_request = _read_object(prior_request_path)
    if prior_request.get("schema") != TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA:
        raise ValueError("Tier-3 continuation has an unsupported prior request")
    sweeps = result.get("sweeps")
    if not isinstance(sweeps, list) or not sweeps:
        raise ValueError("Tier-3 continuation requires at least one completed sweep")
    final_sweep = sweeps[-1]
    if not isinstance(final_sweep, Mapping) or final_sweep.get("converged") is not False:
        raise ValueError("Tier-3 continuation requires a final unconverged sweep")
    sweep_offset = int(final_sweep.get("sweep", 0))
    if sweep_offset <= 0 or sweep_offset != len(sweeps):
        raise ValueError("Tier-3 continuation requires contiguous cumulative sweeps")

    tier2_path = Path(str(prior_request["tier2_result"])).expanduser().resolve()
    tier2 = _read_object(tier2_path)
    nodes = tier2.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 5:
        raise ValueError("Tier-3 continuation requires the complete Tier-2 string")
    node_count = int(prior_request.get("node_count", len(nodes)))
    if node_count < len(nodes):
        raise ValueError("Tier-3 continuation cannot discard string nodes")
    starting_nodes = tuple(
        result_path.parent / f"sweep-{sweep_offset:03d}" / f"reparameterized-{index:03d}.xyz"
        for index in range(node_count)
    )
    if any(not path.is_file() for path in starting_nodes):
        raise ValueError("Tier-3 continuation lacks the final reparameterized string")

    complete_root = tier2_path.parent / "complete-string"
    if not (
        result_path.parent == complete_root
        or result_path.parent.parent == complete_root
        and result_path.parent.name.startswith("continuation-")
    ):
        raise ValueError("Tier-3 continuation result lies outside its complete string")
    segment_index = 1
    while (complete_root / f"continuation-{segment_index:03d}").exists():
        segment_index += 1
    root = complete_root / f"continuation-{segment_index:03d}"
    root.mkdir()

    manifest_path = Path(str(prior_request["exploration_manifest"])).expanduser().resolve()
    manifest = _read_object(manifest_path)
    definition_path = Path(str(manifest["combined_sonic_definition"])).expanduser().resolve()
    definition = gic_definition_from_dict(json.loads(definition_path.read_text(encoding="utf-8")))
    starting_geometries = tuple(
        np.asarray(read_xyz(path).coordinates_angstrom, dtype=float) for path in starting_nodes
    )
    final_records = final_sweep.get("nodes")
    if not isinstance(final_records, list) or len(final_records) != node_count - 2:
        raise ValueError("Tier-3 continuation lacks final node energies")
    source_energies = (
        float(nodes[0]["energy_hartree"]),
        *(float(record["energy_hartree"]) for record in final_records),
        float(nodes[-1]["energy_hartree"]),
    )
    atoms = read_xyz(starting_nodes[0]).atoms
    turning_angles = _string_turning_angles_degrees(starting_geometries)
    prior_continuation = prior_request.get("continuation")
    prior_refinement = (
        prior_continuation.get("adaptive_refinement")
        if isinstance(prior_continuation, Mapping)
        else None
    )
    already_refined = bool(
        isinstance(prior_refinement, Mapping)
        and int(prior_refinement.get("refined_node_count", node_count))
        > int(prior_refinement.get("source_node_count", node_count))
    )
    upgrading_to_improved_tangent = prior_request.get("string_contract") != TIER3_STRING_CONTRACT
    refinement_segments = (
        ()
        if already_refined or upgrading_to_improved_tangent
        else _high_curvature_refinement_segments(
            turning_angles,
            threshold_degrees=TIER3_ADAPTIVE_REFINEMENT_ANGLE_DEGREES,
            maximum_new_nodes=TIER3_ADAPTIVE_REFINEMENT_MAXIMUM_NEW_NODES,
        )
    )
    continued_starting_nodes: list[Path] = []
    continued_energies: list[float] = []
    for index, coordinates in enumerate(starting_geometries):
        original = root / f"starting-node-{len(continued_starting_nodes):03d}.xyz"
        write_xyz(
            original,
            atoms,
            coordinates,
            comment=f"Tier-3 continuation source node {index}",
            precision=16,
        )
        continued_starting_nodes.append(original)
        continued_energies.append(source_energies[index])
        if index not in refinement_segments:
            continue
        midpoint = _realize_complete_string_fraction(
            definition,
            atoms,
            starting_geometries,
            index,
            fraction=0.5,
            seed=0.5 * (coordinates + starting_geometries[index + 1]),
            path_builder=str(prior_request["path_builder"]),
            common_coordinate_count=int(prior_request["common_coordinate_count"]),
        )
        refined = root / f"starting-node-{len(continued_starting_nodes):03d}.xyz"
        write_xyz(
            refined,
            atoms,
            midpoint,
            comment=f"Tier-3 adaptive midpoint after source segment {index}",
            precision=16,
        )
        continued_starting_nodes.append(refined)
        continued_energies.append(0.5 * (source_energies[index] + source_energies[index + 1]))
    refined_node_count = len(continued_starting_nodes)

    protected_paths = tuple(
        dict.fromkeys(
            (
                result_path,
                prior_request_path,
                tier2_path,
                manifest_path,
                definition_path,
                *starting_nodes,
                *continued_starting_nodes,
                ts_exploration_protocol_path(),
                Path(__file__).resolve(),
            )
        )
    )
    for path in protected_paths:
        if not path.is_file():
            raise ValueError(f"invalid Tier-3 continuation protected input: {path}")

    resources = CalculationResources.from_dict(prior_request["resources"])
    inherited_keys = (
        "tier2_result",
        "tier3_escalation",
        "exploration_manifest",
        "backend",
        "method",
        "charge",
        "multiplicity",
        "executable",
        "node_count",
        "internal_node_count",
        "maximum_sweeps",
        "optimization_steps_per_node_per_sweep",
        "maximum_trial_attempts_per_node",
        "minimum_trial_trust_radius_angstrom",
        "maximum_node_optimization_steps",
        "maximum_energy_evaluations",
        "maximum_gradient_evaluations",
        "dense_images_per_segment",
        "transverse_gradient_tolerance",
        "reparameterization_displacement_tolerance_angstrom",
        "timeout_seconds_per_evaluation",
        "string_contract",
        "path_builder",
        "common_coordinate_count",
        "resources",
    )
    request = {key: prior_request[key] for key in inherited_keys}
    internal_nodes = refined_node_count - 2
    optimization_steps = int(request["optimization_steps_per_node_per_sweep"])
    maximum_attempts = int(request["maximum_trial_attempts_per_node"])
    maximum_node_steps = internal_nodes * int(request["maximum_sweeps"]) * optimization_steps
    request.update(
        {
            "string_contract": TIER3_STRING_CONTRACT,
            "tangent_policy": TIER3_TANGENT_POLICY,
            "node_count": refined_node_count,
            "internal_node_count": internal_nodes,
            "maximum_node_optimization_steps": maximum_node_steps,
            "maximum_energy_evaluations": 2 * maximum_node_steps * maximum_attempts,
            "maximum_gradient_evaluations": 2 * maximum_node_steps * maximum_attempts,
        }
    )
    request.update(
        {
            "schema": TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA,
            "continuation": {
                "previous_result": str(result_path),
                "previous_request": str(prior_request_path),
                "segment_index": segment_index,
                "sweep_index_offset": sweep_offset,
                "starting_node_geometries": [str(path) for path in continued_starting_nodes],
                "starting_node_energies_hartree": continued_energies,
                "adaptive_refinement": {
                    "turning_angle_threshold_degrees": (TIER3_ADAPTIVE_REFINEMENT_ANGLE_DEGREES),
                    "maximum_new_nodes": (TIER3_ADAPTIVE_REFINEMENT_MAXIMUM_NEW_NODES),
                    "source_node_count": node_count,
                    "refined_node_count": refined_node_count,
                    "turning_angles_degrees": list(turning_angles),
                    "refined_segment_indices": list(refinement_segments),
                },
            },
            "protected_inputs": [
                {"path": str(path), "sha256": _sha256(path)} for path in protected_paths
            ],
        }
    )
    request_path = root / "complete-string-request.json"
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_complete_string",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.complete_string.continuation.v1/xtb",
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
    return PreparedTransitionStateCompleteString(
        request_path=str(request_path),
        launch_plan_path=str(plan_path),
        launch_plan=plan,
    )


def qualify_transition_state_complete_string_local_maxima(
    complete_string_result: Path | str,
) -> dict[str, object]:
    """Extract and qualify converged local maxima from an incomplete full string.

    Qualification is deliberately separate from the global Tier-3 status.  A
    maximum is accepted only when its three-node bracket has converged under
    the request-frozen transverse-gradient and reparameterization tolerances,
    and the same discrete maximum persists with a stable geometry in the
    penultimate sweep.  Nodes outside that bracket cannot affect the decision.
    """

    result_path = Path(complete_string_result).expanduser().resolve()
    result = _read_object(result_path)
    if result.get("schema") != TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA:
        raise ValueError("local string qualification requires a supported Tier-3 result")
    if result.get("status") != "TIER3_INCOMPLETE_AT_SAFETY_BOUND":
        raise ValueError("local string qualification requires an incomplete bounded Tier-3 result")
    sweeps = result.get("sweeps")
    if not isinstance(sweeps, list) or len(sweeps) < 2:
        raise ValueError("local string qualification requires at least two Tier-3 sweeps")
    final_sweep = sweeps[-1]
    previous_sweep = sweeps[-2]
    if not isinstance(final_sweep, Mapping) or not isinstance(previous_sweep, Mapping):
        raise ValueError("local string qualification requires ordered sweep records")
    final_internal = final_sweep.get("nodes")
    previous_internal = previous_sweep.get("nodes")
    if not isinstance(final_internal, list) or not isinstance(previous_internal, list):
        raise ValueError("local string qualification requires ordered node records")
    if len(final_internal) != len(previous_internal) or not final_internal:
        raise ValueError("local string qualification requires compatible final sweeps")

    request_path = Path(str(result["request_path"])).expanduser().resolve()
    request = _read_object(request_path)
    if request.get("schema") != TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA:
        raise ValueError("local string qualification has an unsupported Tier-3 request")
    node_count = int(request.get("node_count", 0))
    internal_node_count = int(request.get("internal_node_count", -1))
    if node_count != len(final_internal) + 2 or internal_node_count != len(final_internal):
        raise ValueError("local string qualification has inconsistent current node counts")
    tier2_path = Path(str(request["tier2_result"])).expanduser().resolve()
    tier2 = _read_object(tier2_path)
    tier2_nodes = tier2.get("nodes")
    if not isinstance(tier2_nodes, list) or len(tier2_nodes) < 2:
        raise ValueError("local string qualification cannot recover the fixed endpoints")
    endpoint_records = (tier2_nodes[0], tier2_nodes[-1])
    if not all(isinstance(value, Mapping) for value in endpoint_records):
        raise ValueError("local string qualification has invalid Tier-2 endpoints")
    final_records = [endpoint_records[0], *final_internal, endpoint_records[1]]
    previous_records = [endpoint_records[0], *previous_internal, endpoint_records[1]]
    final_energies = tuple(float(record["energy_hartree"]) for record in final_records)
    previous_energies = tuple(float(record["energy_hartree"]) for record in previous_records)
    maxima = _strict_local_maximum_indices(final_energies)
    previous_maxima = set(_strict_local_maximum_indices(previous_energies))

    gradient_tolerance = float(request["transverse_gradient_tolerance"])
    displacement_tolerance = float(request["reparameterization_displacement_tolerance_angstrom"])
    final_sweep_number = int(final_sweep["sweep"])
    previous_sweep_number = int(previous_sweep["sweep"])
    final_sweep_root = result_path.parent / f"sweep-{final_sweep_number:03d}"
    qualification_root = result_path.parent / "local-maximum-qualification"
    if qualification_root.exists():
        raise FileExistsError(
            f"local string qualification directory already exists: {qualification_root}"
        )
    qualification_root.mkdir()

    source_paths: list[Path] = [result_path, request_path, tier2_path, Path(__file__).resolve()]
    candidates: list[dict[str, object]] = []
    node_count = len(final_records)
    for maximum in maxima:
        bracket = (maximum - 1, maximum, maximum + 1)
        candidate_root = qualification_root / f"maximum-{maximum:03d}"
        candidate_root.mkdir()
        segment: list[dict[str, object]] = []
        local_gradients: list[float] = []
        local_displacements: list[float] = []
        for local_position, index in enumerate(bracket):
            record = final_records[index]
            if not isinstance(record, Mapping):
                raise ValueError("local string qualification found an invalid node record")
            relaxed_source = Path(str(record["geometry"])).expanduser().resolve()
            reparameterized_source = (
                final_sweep_root / f"reparameterized-{index:03d}.xyz"
            ).resolve()
            if not relaxed_source.is_file() or not reparameterized_source.is_file():
                raise ValueError("local string qualification lacks bracket geometry evidence")
            relaxed = read_xyz(relaxed_source)
            reparameterized = read_xyz(reparameterized_source)
            if relaxed.atoms != reparameterized.atoms:
                raise ValueError("local string qualification bracket atom ordering changed")
            aligned = kabsch_align(
                np.asarray(reparameterized.coordinates_angstrom, dtype=float),
                np.asarray(relaxed.coordinates_angstrom, dtype=float),
            )
            displacement = float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (aligned - np.asarray(relaxed.coordinates_angstrom, dtype=float)) ** 2,
                            axis=1,
                        )
                    )
                )
            )
            local_displacements.append(displacement)
            gradient = None
            if 0 < index < node_count - 1:
                internal_record = final_internal[index - 1]
                if not isinstance(internal_record, Mapping):
                    raise ValueError("local string qualification found an invalid internal node")
                gradient = float(internal_record["transverse_gradient_norm"])
                local_gradients.append(gradient)
            relaxed_copy = candidate_root / f"relaxed-node-{local_position:03d}.xyz"
            reparameterized_copy = candidate_root / f"reparameterized-node-{local_position:03d}.xyz"
            relaxed_copy.write_bytes(relaxed_source.read_bytes())
            reparameterized_copy.write_bytes(reparameterized_source.read_bytes())
            source_paths.extend((relaxed_source, reparameterized_source))
            segment.append(
                {
                    "local_position": local_position,
                    "string_index": index,
                    "energy_hartree": float(record["energy_hartree"]),
                    "transverse_gradient_norm": gradient,
                    "reparameterization_displacement_angstrom": displacement,
                    "relaxed_geometry": str(relaxed_copy),
                    "reparameterized_geometry": str(reparameterized_copy),
                    "source_relaxed_geometry": str(relaxed_source),
                    "source_reparameterized_geometry": str(reparameterized_source),
                }
            )

        persisted = maximum in previous_maxima
        maximum_change = None
        if persisted:
            previous_record = previous_records[maximum]
            final_record = final_records[maximum]
            if not isinstance(previous_record, Mapping) or not isinstance(final_record, Mapping):
                raise ValueError("local string qualification maximum history is invalid")
            previous_geometry = read_xyz(
                Path(str(previous_record["geometry"])).expanduser().resolve()
            )
            final_geometry = read_xyz(Path(str(final_record["geometry"])).expanduser().resolve())
            aligned = kabsch_align(
                np.asarray(final_geometry.coordinates_angstrom, dtype=float),
                np.asarray(previous_geometry.coordinates_angstrom, dtype=float),
            )
            maximum_change = float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (
                                aligned
                                - np.asarray(previous_geometry.coordinates_angstrom, dtype=float)
                            )
                            ** 2,
                            axis=1,
                        )
                    )
                )
            )
        maximum_gradient = max(local_gradients, default=0.0)
        maximum_displacement = max(local_displacements, default=0.0)
        checks = {
            "strict_bracketed_maximum": True,
            "same_discrete_maximum_in_penultimate_sweep": persisted,
            "local_transverse_gradients_converged": maximum_gradient <= gradient_tolerance,
            "local_reparameterization_converged": (maximum_displacement <= displacement_tolerance),
            "maximum_geometry_stable_between_sweeps": bool(
                maximum_change is not None and maximum_change <= displacement_tolerance
            ),
        }
        qualified = all(checks.values())
        candidates.append(
            {
                "maximum_index": maximum,
                "bracket_indices": list(bracket),
                "final_sweep": final_sweep_number,
                "penultimate_sweep": previous_sweep_number,
                "qualified": qualified,
                "checks": checks,
                "maximum_local_transverse_gradient_norm": maximum_gradient,
                "maximum_local_reparameterization_displacement_angstrom": (maximum_displacement),
                "maximum_geometry_change_from_penultimate_sweep_angstrom": maximum_change,
                "segment": segment,
            }
        )

    qualified_count = sum(bool(candidate["qualified"]) for candidate in candidates)
    status = {
        0: "NO_LOCALLY_QUALIFIED_MAXIMUM",
        1: "ONE_LOCALLY_QUALIFIED_MAXIMUM",
    }.get(qualified_count, "MULTIPLE_LOCALLY_QUALIFIED_MAXIMA")
    protected_paths = tuple(dict.fromkeys(source_paths))
    payload: dict[str, object] = {
        "schema": TS_GUESS_LOCAL_STRING_QUALIFICATION_SCHEMA,
        "contract": TIER3_LOCAL_STRING_QUALIFICATION_CONTRACT,
        "status": status,
        "complete_string_result": str(result_path),
        "complete_string_sha256": _sha256(result_path),
        "complete_string_status": result["status"],
        "global_string_converged": False,
        "global_metrics": {
            "maximum_transverse_gradient_norm": float(
                final_sweep["maximum_transverse_gradient_norm"]
            ),
            "maximum_reparameterization_displacement_angstrom": float(
                final_sweep["maximum_reparameterization_displacement_angstrom"]
            ),
        },
        "thresholds": {
            "transverse_gradient_norm": gradient_tolerance,
            "reparameterization_displacement_angstrom": displacement_tolerance,
            "maximum_geometry_change_between_sweeps_angstrom": displacement_tolerance,
        },
        "strict_maximum_count": len(maxima),
        "qualified_maximum_count": qualified_count,
        "candidates": candidates,
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected_paths
        ],
    }
    output = qualification_root / "local-maximum-qualification.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def run_transition_state_complete_string(request_path: Path | str) -> dict[str, object]:
    """Relax every internal node transversely and reparameterize the full string."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    _validate_request(request, source)
    tier2 = _read_object(Path(str(request["tier2_result"])))
    manifest = _read_object(Path(str(request["exploration_manifest"])))
    definition = gic_definition_from_dict(
        json.loads(Path(str(manifest["combined_sonic_definition"])).read_text(encoding="utf-8"))
    )
    initial_nodes = tier2["nodes"]
    if not isinstance(initial_nodes, list):
        raise ValueError("Tier-3 input string is incomplete")
    atoms = read_xyz(Path(str(initial_nodes[0]["geometry"]))).atoms
    continuation = request.get("continuation")
    if isinstance(continuation, Mapping):
        starting_paths = continuation.get("starting_node_geometries")
        if not isinstance(starting_paths, list) or len(starting_paths) != int(
            request["node_count"]
        ):
            raise ValueError("Tier-3 continuation starting string is incomplete")
        coordinates = tuple(
            np.asarray(read_xyz(Path(str(path))).coordinates_angstrom, dtype=float)
            for path in starting_paths
        )
        starting_energies = continuation.get("starting_node_energies_hartree")
        if not isinstance(starting_energies, list) or len(starting_energies) != len(coordinates):
            raise ValueError("Tier-3 continuation starting energies are incomplete")
        node_energies = tuple(float(value) for value in starting_energies)
        previous_result = _read_object(
            Path(str(continuation["previous_result"])).expanduser().resolve()
        )
        previous_sweeps = previous_result.get("sweeps")
        if not isinstance(previous_sweeps, list):
            raise ValueError("Tier-3 continuation prior sweep history is invalid")
        sweeps = [dict(value) for value in previous_sweeps if isinstance(value, Mapping)]
        if len(sweeps) != len(previous_sweeps):
            raise ValueError("Tier-3 continuation prior sweep history is invalid")
        sweep_offset = int(continuation["sweep_index_offset"])
        total_energy_evaluations = int(previous_result.get("energy_evaluations", 0))
        total_gradient_evaluations = int(previous_result.get("gradient_evaluations", 0))
    else:
        coordinates = tuple(
            np.asarray(read_xyz(Path(str(node["geometry"]))).coordinates_angstrom, dtype=float)
            for node in initial_nodes
        )
        node_energies = tuple(float(node["energy_hartree"]) for node in initial_nodes)
        sweeps = []
        sweep_offset = 0
        total_energy_evaluations = 0
        total_gradient_evaluations = 0
    endpoint_energies = (
        float(initial_nodes[0]["energy_hartree"]),
        float(initial_nodes[-1]["energy_hartree"]),
    )
    root = source.parent
    final_records: list[dict[str, object]] | None = None

    for sweep in range(
        sweep_offset + 1,
        sweep_offset + int(request["maximum_sweeps"]) + 1,
    ):
        sweep_root = root / f"sweep-{sweep:03d}"
        sweep_root.mkdir(exist_ok=True)
        records = _relax_complete_string_sweep(
            sweep_root,
            sweep=sweep,
            coordinates=coordinates,
            atoms=atoms,
            definition=definition,
            request=request,
            node_energies=node_energies,
        )
        total_energy_evaluations += sum(int(item["energy_evaluations"]) for item in records)
        total_gradient_evaluations += sum(int(item["gradient_evaluations"]) for item in records)
        relaxed = (
            coordinates[0],
            *(
                np.asarray(read_xyz(Path(str(item["geometry"]))).coordinates_angstrom, dtype=float)
                for item in records
            ),
            coordinates[-1],
        )
        reparameterized = _reparameterize_complete_string(
            definition,
            atoms,
            relaxed,
            dense_images_per_segment=int(request["dense_images_per_segment"]),
            path_builder=str(request["path_builder"]),
            common_coordinate_count=int(request.get("common_coordinate_count", 0)),
        )
        displacement = _maximum_aligned_node_rms(relaxed, reparameterized)
        gradient_norm = max(float(item["transverse_gradient_norm"]) for item in records)
        converged = bool(
            gradient_norm <= float(request["transverse_gradient_tolerance"])
            and displacement <= float(request["reparameterization_displacement_tolerance_angstrom"])
        )
        for index, value in enumerate(reparameterized):
            write_xyz(
                sweep_root / f"reparameterized-{index:03d}.xyz",
                atoms,
                value,
                comment=f"Tier-3 sweep {sweep} reparameterized node {index}",
                precision=16,
            )
        sweep_payload = {
            "sweep": sweep,
            "nodes": records,
            "maximum_transverse_gradient_norm": gradient_norm,
            "maximum_reparameterization_displacement_angstrom": displacement,
            "converged": converged,
        }
        (sweep_root / "sweep-result.json").write_text(
            json.dumps(sweep_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        sweeps.append(sweep_payload)
        if converged:
            coordinates = relaxed
            final_records = records
            break
        coordinates = reparameterized
        node_energies = (
            endpoint_energies[0],
            *(float(item["energy_hartree"]) for item in records),
            endpoint_energies[1],
        )

    if final_records is None:
        payload: dict[str, object] = {
            "schema": TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA,
            "status": "TIER3_INCOMPLETE_AT_SAFETY_BOUND",
            "request_path": str(source),
            "sweeps": sweeps,
            "energy_evaluations": total_energy_evaluations,
            "gradient_evaluations": total_gradient_evaluations,
        }
    else:
        final_nodes: list[dict[str, object]] = [
            {
                **dict(initial_nodes[0]),
                "geometry": str(Path(str(initial_nodes[0]["geometry"])).resolve()),
            }
        ]
        final_nodes.extend(final_records)
        final_nodes.append(
            {
                **dict(initial_nodes[-1]),
                "geometry": str(Path(str(initial_nodes[-1]["geometry"])).resolve()),
            }
        )
        energies = (
            endpoint_energies[0],
            *(float(item["energy_hartree"]) for item in final_records),
            endpoint_energies[1],
        )
        fractions = _normalized_arc(coordinates)
        profile_status, selection = classify_transition_state_string_profile(
            root,
            definition,
            atoms,
            final_nodes,
            fractions,
            energies,
        )
        payload = {
            "schema": TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA,
            "status": _complete_string_status(profile_status),
            "request_path": str(source),
            "nodes": final_nodes,
            "node_fractions": fractions,
            "energies_hartree": energies,
            "selection": selection,
            "sweeps": sweeps,
            "energy_evaluations": total_energy_evaluations,
            "gradient_evaluations": total_gradient_evaluations,
        }
    (root / "complete-string-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _relax_complete_string_sweep(
    root: Path,
    *,
    sweep: int,
    coordinates: Sequence[np.ndarray],
    atoms: Sequence[str],
    definition,
    request: Mapping[str, object],
    node_energies: Sequence[float],
) -> list[dict[str, object]]:
    workers = CalculationResources.from_dict(request["resources"]).concurrent_jobs
    output: dict[int, dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _relax_complete_string_node,
                root,
                sweep=sweep,
                index=index,
                coordinates=coordinates,
                atoms=atoms,
                definition=definition,
                request=request,
                node_energies=node_energies,
            ): index
            for index in range(1, len(coordinates) - 1)
        }
        for future in as_completed(futures):
            index = futures[future]
            output[index] = future.result()
    return [output[index] for index in range(1, len(coordinates) - 1)]


def _relax_complete_string_node(
    root: Path,
    *,
    sweep: int,
    index: int,
    coordinates: Sequence[np.ndarray],
    atoms: Sequence[str],
    definition,
    request: Mapping[str, object],
    node_energies: Sequence[float],
) -> dict[str, object]:
    node_root = root / f"node-{index:03d}"
    result_path = node_root / "node-result.json"
    if result_path.is_file():
        return _read_object(result_path)
    node_root.mkdir(parents=True, exist_ok=True)
    seed_path = node_root / "seed.xyz"
    write_xyz(
        seed_path,
        atoms,
        coordinates[index],
        comment=f"Tier-3 sweep {sweep} node {index}",
        precision=16,
    )
    path_builder = str(request["path_builder"])
    path_constraint = None
    if path_builder in _SCALAR_PROGRESS_PATHS:
        endpoint_start_values = evaluate_gic_values(definition, coordinates_angstrom=coordinates[0])
        endpoint_end_values = evaluate_gic_values(definition, coordinates_angstrom=coordinates[-1])
        common_count = int(request.get("common_coordinate_count", 0))
        if common_count:
            path_constraint = endpoint_path_block_constraint_matrix(
                definition,
                endpoint_start_values,
                endpoint_end_values,
                common_count,
            )
            tangent = None
        else:
            tangent = sonic_endpoint_displacement(
                definition, endpoint_start_values, endpoint_end_values
            )
    else:
        tangent = _local_string_tangent(
            definition,
            atoms,
            coordinates,
            index,
            path_builder=path_builder,
            common_coordinate_count=int(request.get("common_coordinate_count", 0)),
            node_energies=node_energies,
        )
    _local_definition, model = build_exploration_orthogonal_model(
        seed_path,
        node_root / "seed.xyzin",
        definition,
        coordinates[index - 1],
        coordinates[index + 1],
        path_tangent_sonic=tangent,
        path_constraint_sonic=path_constraint,
    )
    resources = CalculationResources.from_dict(request["resources"])
    backend = QMScanBackend(
        "xtb",
        route="--gfn 2",
        charge=int(request.get("charge", 0)),
        multiplicity=int(request.get("multiplicity", 1)),
        executable=str(request["executable"]),
        timeout=float(request["timeout_seconds_per_evaluation"]),
        properties=("energy", "gradient"),
        processors=resources.threads_per_job,
        memory_gb=max(1, int(np.ceil(resources.memory_per_job_gb))),
        env={
            "OMP_NUM_THREADS": str(resources.threads_per_job),
            "MKL_NUM_THREADS": str(resources.threads_per_job),
            "OPENBLAS_NUM_THREADS": str(resources.threads_per_job),
        },
    )
    attempts = []
    maximum_attempts = int(request.get("maximum_trial_attempts_per_node", 1))
    optimization_steps = int(request["optimization_steps_per_node_per_sweep"])
    result = None
    for attempt in range(maximum_attempts):
        settings = OptimizerSettings(
            max_steps=optimization_steps,
            trust_radius=TIER3_INITIAL_TRUST_RADIUS_ANGSTROM * (0.5**attempt),
            max_trust_radius=0.25,
            convergence_profile="geometry_seed",
            stationary_point="minimum",
            compute_final_hessian=False,
            verify_irc=False,
            coordinate_parallel_workers=1,
            resume=True,
        )
        result = optimize_geometry(
            node_root / "seed.xyzin",
            run_dir=node_root / ("link" if attempt == 0 else f"link-retry-{attempt}"),
            coordinate_model=model,
            backend=backend,
            settings=settings,
            timeout=float(request["timeout_seconds_per_evaluation"]),
        )
        last_status = str(result.iterations[-1].status) if result.iterations else "initial"
        attempts.append(
            {
                "attempt": attempt + 1,
                "trust_radius_angstrom": settings.trust_radius,
                "status": last_status,
                "energy_evaluations": int(result.energy_evaluations),
                "gradient_evaluations": int(result.gradient_evaluations),
            }
        )
        if not result.iterations or last_status.startswith("accepted"):
            break
    assert result is not None
    if (
        optimization_steps == 1
        and result.iterations
        and not str(result.iterations[-1].status).startswith("accepted")
    ):
        raise RuntimeError(
            f"Tier-3 node {index} did not accept its transverse step after "
            f"{maximum_attempts} trust-radius attempts"
        )
    geometry = node_root / "relaxed.xyz"
    write_xyz(
        geometry,
        atoms,
        result.final_coordinates_angstrom,
        comment=f"Tier-3 relaxed sweep {sweep} node {index}",
        precision=16,
    )
    record = {
        "sweep": sweep,
        "index": index,
        "geometry": str(geometry),
        "seed_geometry": str(seed_path),
        "energy_hartree": float(result.final_energy_hartree),
        "transverse_gradient_norm": float(np.linalg.norm(result.final_gradient)),
        "optimizer_status": result.status,
        "last_step_status": result.iterations[-1].status if result.iterations else "initial",
        "optimization_steps": len(result.iterations),
        "energy_evaluations": sum(int(item["energy_evaluations"]) for item in attempts),
        "gradient_evaluations": sum(int(item["gradient_evaluations"]) for item in attempts),
        "trust_radius_attempts": attempts,
        "summary": str(result.summary_path),
    }
    result_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def _realize_complete_string_fraction(
    definition,
    atoms: Sequence[str],
    coordinates: Sequence[np.ndarray],
    segment_index: int,
    *,
    fraction: float,
    seed: np.ndarray,
    path_builder: str,
    common_coordinate_count: int,
) -> np.ndarray:
    left = np.asarray(coordinates[segment_index], dtype=float)
    right = np.asarray(coordinates[segment_index + 1], dtype=float)
    value = float(fraction)
    if path_builder == _MIXED_POSE_PATH:
        image = realize_mixed_sonic_rigid_pose_endpoint_fraction(
            definition, atoms, left, right, value
        )
    elif path_builder == _RIGID_POSE_PATH:
        image = realize_rigid_pose_endpoint_fraction(definition, left, right, value)
    elif path_builder in _SCALAR_PROGRESS_PATHS:
        global_start = np.asarray(coordinates[0], dtype=float)
        global_end = np.asarray(coordinates[-1], dtype=float)
        start_values = evaluate_gic_values(definition, coordinates_angstrom=global_start)
        end_values = evaluate_gic_values(definition, coordinates_angstrom=global_end)
        displacement = sonic_endpoint_displacement(definition, start_values, end_values)
        denominator = float(displacement @ displacement)
        if denominator <= 1.0e-24:
            raise RuntimeError("complete string has zero endpoint progress")

        def progress(point: np.ndarray) -> float:
            point_values = evaluate_gic_values(definition, coordinates_angstrom=point)
            delta = sonic_endpoint_displacement(definition, start_values, point_values)
            return float(displacement @ delta / denominator)

        target_progress = (1.0 - value) * progress(left) + value * progress(right)
        if common_coordinate_count:
            image = realize_sonic_endpoint_block_progress_from_seed(
                definition,
                atoms,
                global_start,
                global_end,
                seed,
                target_progress,
                common_coordinate_count=common_coordinate_count,
            )
        else:
            image = realize_sonic_endpoint_scalar_progress_from_seed(
                definition,
                atoms,
                global_start,
                global_end,
                seed,
                target_progress,
            )
    elif path_builder in _FULL_SONIC_PATHS:
        image = realize_sonic_endpoint_progress_from_seed(
            definition, atoms, left, right, seed, value
        )
    else:
        raise ValueError(f"unsupported complete-string path builder: {path_builder}")
    return np.asarray(image.coordinates_angstrom, dtype=float)


def _realize_complete_string_segment(
    definition,
    atoms: Sequence[str],
    coordinates: Sequence[np.ndarray],
    segment_index: int,
    *,
    images: int,
    path_builder: str,
    common_coordinate_count: int,
) -> tuple[np.ndarray, ...]:
    left = np.asarray(coordinates[segment_index], dtype=float)
    right = np.asarray(coordinates[segment_index + 1], dtype=float)
    if path_builder == _MIXED_POSE_PATH:
        path = realize_mixed_sonic_rigid_pose_endpoint_path(
            definition, atoms, left, right, images=images
        )
        return tuple(np.asarray(image.coordinates_angstrom, dtype=float) for image in path.images)
    if path_builder == _RIGID_POSE_PATH:
        path = realize_rigid_pose_endpoint_path(definition, left, right, images=images)
        return tuple(np.asarray(image.coordinates_angstrom, dtype=float) for image in path.images)
    output = [left]
    seed = left
    for fraction in np.linspace(0.0, 1.0, images)[1:-1]:
        seed = _realize_complete_string_fraction(
            definition,
            atoms,
            coordinates,
            segment_index,
            fraction=float(fraction),
            seed=seed,
            path_builder=path_builder,
            common_coordinate_count=common_coordinate_count,
        )
        output.append(seed)
    output.append(right)
    return tuple(output)


def _reparameterize_complete_string(
    definition,
    atoms: Sequence[str],
    coordinates: Sequence[np.ndarray],
    *,
    dense_images_per_segment: int,
    path_builder: str,
    common_coordinate_count: int,
) -> tuple[np.ndarray, ...]:
    if path_builder in _SCALAR_PROGRESS_PATHS:
        global_start = np.asarray(coordinates[0], dtype=float)
        global_end = np.asarray(coordinates[-1], dtype=float)
        output = [global_start]
        for index, target_progress in enumerate(
            complete_string_progress_targets(len(coordinates)), start=1
        ):
            seed = np.asarray(coordinates[index], dtype=float)
            if common_coordinate_count:
                image = realize_sonic_endpoint_block_progress_from_seed(
                    definition,
                    atoms,
                    global_start,
                    global_end,
                    seed,
                    target_progress,
                    common_coordinate_count=common_coordinate_count,
                )
            else:
                image = realize_sonic_endpoint_scalar_progress_from_seed(
                    definition,
                    atoms,
                    global_start,
                    global_end,
                    seed,
                    target_progress,
                )
            output.append(np.asarray(image.coordinates_angstrom, dtype=float))
        output.append(global_end)
        return tuple(output)
    segment_coordinates = tuple(
        _realize_complete_string_segment(
            definition,
            atoms,
            coordinates,
            index,
            images=dense_images_per_segment,
            path_builder=path_builder,
            common_coordinate_count=common_coordinate_count,
        )
        for index in range(len(coordinates) - 1)
    )
    targets = complete_string_arc_targets(
        tuple(_cartesian_arc(values) for values in segment_coordinates),
        len(coordinates),
    )
    output = [np.asarray(coordinates[0], dtype=float)]
    for target in targets:
        if target.segment_fraction <= 1.0e-14:
            value = np.asarray(coordinates[target.segment_index], dtype=float)
        elif target.segment_fraction >= 1.0 - 1.0e-14:
            value = np.asarray(coordinates[target.segment_index + 1], dtype=float)
        else:
            segment = segment_coordinates[target.segment_index]
            dense_position = target.segment_fraction * float(len(segment) - 1)
            seed_index = min(int(np.floor(dense_position)), len(segment) - 2)
            value = _realize_complete_string_fraction(
                definition,
                atoms,
                coordinates,
                target.segment_index,
                fraction=target.segment_fraction,
                seed=np.asarray(segment[seed_index], dtype=float),
                path_builder=path_builder,
                common_coordinate_count=common_coordinate_count,
            )
        output.append(value)
    output.append(np.asarray(coordinates[-1], dtype=float))
    return tuple(output)


def _local_string_tangent(
    definition,
    atoms: Sequence[str],
    coordinates: Sequence[np.ndarray],
    index: int,
    *,
    path_builder: str,
    common_coordinate_count: int,
    node_energies: Sequence[float],
) -> np.ndarray:
    if len(node_energies) != len(coordinates):
        raise ValueError("string tangent energies do not match node count")
    backward_path = _realize_complete_string_segment(
        definition,
        atoms,
        (coordinates[index - 1], coordinates[index]),
        0,
        images=5,
        path_builder=path_builder,
        common_coordinate_count=common_coordinate_count,
    )
    forward_path = _realize_complete_string_segment(
        definition,
        atoms,
        (coordinates[index], coordinates[index + 1]),
        0,
        images=5,
        path_builder=path_builder,
        common_coordinate_count=common_coordinate_count,
    )
    backward_before = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(backward_path[3], dtype=float),
    )
    center = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(coordinates[index], dtype=float),
    )
    forward_after = evaluate_gic_values(
        definition,
        coordinates_angstrom=np.asarray(forward_path[1], dtype=float),
    )
    backward = sonic_endpoint_displacement(definition, backward_before, center)
    forward = sonic_endpoint_displacement(definition, center, forward_after)
    tangent = _improved_string_tangent(
        backward,
        forward,
        (
            float(node_energies[index - 1]),
            float(node_energies[index]),
            float(node_energies[index + 1]),
        ),
    )
    if float(np.linalg.norm(tangent)) <= 1.0e-12:
        raise RuntimeError("complete-string local SONIC tangent has zero rank")
    return tangent


def _improved_string_tangent(
    backward: np.ndarray,
    forward: np.ndarray,
    energies_hartree: Sequence[float],
) -> np.ndarray:
    """Return the energy-weighted improved tangent used by string/NEB methods."""

    before = np.asarray(backward, dtype=float).reshape(-1)
    after = np.asarray(forward, dtype=float).reshape(-1)
    if before.shape != after.shape:
        raise ValueError("forward and backward string tangents have different dimensions")
    energies = tuple(float(value) for value in energies_hartree)
    if len(energies) != 3 or any(not np.isfinite(value) for value in energies):
        raise ValueError("improved string tangent requires three finite energies")
    left, center, right = energies
    if right > center > left:
        tangent = after
    elif right < center < left:
        tangent = before
    else:
        delta_forward = abs(right - center)
        delta_backward = abs(left - center)
        larger = max(delta_forward, delta_backward)
        smaller = min(delta_forward, delta_backward)
        if right > left:
            tangent = larger * after + smaller * before
        else:
            tangent = smaller * after + larger * before
    norm = float(np.linalg.norm(tangent))
    if norm <= 1.0e-30:
        tangent = before + after
        norm = float(np.linalg.norm(tangent))
    if norm <= 1.0e-30:
        raise RuntimeError("improved string tangent has zero norm")
    return tangent / norm


def _complete_string_status(profile_status: str) -> str:
    mapping = {
        TIER2_COMPLETE_STATUS: TIER3_BRACKETED_COMPLETE_STATUS,
        "TIER3_REQUIRED_MULTISTEP_STRING": TIER3_MULTISTEP_COMPLETE_STATUS,
        "TIER3_REQUIRED_ENDPOINT_OR_UNBRACKETED_MAXIMUM": (
            "TIER3_FAILED_ENDPOINT_OR_UNBRACKETED_MAXIMUM"
        ),
    }
    try:
        return mapping[str(profile_status)]
    except KeyError as exc:
        raise RuntimeError(f"unsupported complete-string profile status: {profile_status}") from exc


def _cartesian_arc(coordinates: Sequence[np.ndarray]) -> np.ndarray:
    arc = np.zeros(len(coordinates), dtype=float)
    for index in range(1, len(coordinates)):
        previous = np.asarray(coordinates[index - 1], dtype=float)
        aligned = kabsch_align(np.asarray(coordinates[index], dtype=float), previous)
        arc[index] = arc[index - 1] + float(np.linalg.norm(aligned - previous))
    return arc


def _normalized_arc(coordinates: Sequence[np.ndarray]) -> tuple[float, ...]:
    arc = _cartesian_arc(coordinates)
    if float(arc[-1]) <= 0.0:
        raise RuntimeError("complete string has zero Cartesian arc length")
    return tuple(float(value) for value in arc / float(arc[-1]))


def _string_turning_angles_degrees(
    coordinates: Sequence[np.ndarray],
) -> tuple[float, ...]:
    """Measure local Cartesian string curvature in a common aligned frame."""

    if len(coordinates) < 3:
        raise ValueError("string curvature requires at least three nodes")
    aligned = [np.asarray(coordinates[0], dtype=float)]
    for value in coordinates[1:]:
        aligned.append(kabsch_align(np.asarray(value, dtype=float), aligned[-1]))
    tangents = [
        (right - left).reshape(-1) for left, right in zip(aligned[:-1], aligned[1:], strict=True)
    ]
    angles = []
    for before, after in zip(tangents[:-1], tangents[1:], strict=True):
        denominator = float(np.linalg.norm(before) * np.linalg.norm(after))
        if denominator <= 1.0e-30:
            raise ValueError("string curvature encountered a zero-length segment")
        cosine = float(np.dot(before, after) / denominator)
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    return tuple(angles)


def _high_curvature_refinement_segments(
    turning_angles_degrees: Sequence[float],
    *,
    threshold_degrees: float,
    maximum_new_nodes: int,
) -> tuple[int, ...]:
    """Select adjacent segments around the sharpest resolved string corners."""

    threshold = float(threshold_degrees)
    maximum = int(maximum_new_nodes)
    if not np.isfinite(threshold) or threshold <= 0.0 or threshold >= 180.0:
        raise ValueError("string refinement angle must lie between zero and 180 degrees")
    if maximum < 0:
        raise ValueError("maximum new string nodes cannot be negative")
    ranked = sorted(
        (
            (float(angle), node_index)
            for node_index, angle in enumerate(turning_angles_degrees, start=1)
            if float(angle) > threshold
        ),
        reverse=True,
    )
    selected: list[int] = []
    for _angle, node_index in ranked:
        for segment_index in (node_index - 1, node_index):
            if segment_index not in selected:
                selected.append(segment_index)
            if len(selected) >= maximum:
                return tuple(sorted(selected))
    return tuple(sorted(selected))


def _maximum_aligned_node_rms(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> float:
    if len(left) != len(right):
        raise ValueError("string displacement comparison requires equal node counts")
    values = []
    for before, after in zip(left[1:-1], right[1:-1], strict=True):
        reference = np.asarray(before, dtype=float)
        aligned = kabsch_align(np.asarray(after, dtype=float), reference)
        values.append(float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1)))))
    return max(values, default=0.0)


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA:
        raise ValueError("unsupported Tier-3 complete-string request")
    string_contract = str(request.get("string_contract", ""))
    if string_contract != TIER3_STRING_CONTRACT:
        raise ValueError("unsupported Tier-3 complete-string contract")
    if request.get("tangent_policy") != TIER3_TANGENT_POLICY:
        raise ValueError("Tier-3 request changed the improved-tangent policy")
    scalar_progress = str(request.get("path_builder", "")) in _SCALAR_PROGRESS_PATHS
    expected_steps = 20 if scalar_progress else 1
    expected_attempts = (
        1
        if scalar_progress
        else _bounded_trust_attempt_count(
            TIER3_INITIAL_TRUST_RADIUS_ANGSTROM,
            TIER3_MINIMUM_TRIAL_TRUST_RADIUS_ANGSTROM,
        )
    )
    if int(request.get("optimization_steps_per_node_per_sweep", 0)) != expected_steps:
        raise ValueError("Tier-3 request changed the path-family relaxation contract")
    if int(request.get("maximum_trial_attempts_per_node", 0)) != expected_attempts:
        raise ValueError("Tier-3 request changed the bounded trust-retry contract")
    if float(request.get("minimum_trial_trust_radius_angstrom", 0.0)) != (
        TIER3_MINIMUM_TRIAL_TRUST_RADIUS_ANGSTROM
    ):
        raise ValueError("Tier-3 request changed the minimum trial trust radius")
    node_count = int(request.get("node_count", 0))
    internal_nodes = int(request.get("internal_node_count", -1))
    if node_count < 5 or internal_nodes != node_count - 2:
        raise ValueError("Tier-3 request has inconsistent string node counts")
    maximum_node_steps = (
        internal_nodes
        * int(request.get("maximum_sweeps", 0))
        * int(request.get("optimization_steps_per_node_per_sweep", 0))
    )
    maximum_attempts = int(request.get("maximum_trial_attempts_per_node", 0))
    if int(request.get("maximum_node_optimization_steps", -1)) != maximum_node_steps:
        raise ValueError("Tier-3 request has an inconsistent node-step bound")
    for key in ("maximum_energy_evaluations", "maximum_gradient_evaluations"):
        if int(request.get(key, -1)) != 2 * maximum_node_steps * maximum_attempts:
            raise ValueError(f"Tier-3 request has an inconsistent {key} bound")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid Tier-3 protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"Tier-3 protected input changed after preflight: {path}")
    tier2 = Path(str(request["tier2_result"])).expanduser().resolve()
    continuation = request.get("continuation")
    if continuation is None:
        if source.parent != tier2.parent / "complete-string":
            raise ValueError("Tier-3 request directory contradicts its Tier-2 result")
        return
    if not isinstance(continuation, Mapping):
        raise ValueError("invalid Tier-3 continuation record")
    starting_nodes = continuation.get("starting_node_geometries")
    if not isinstance(starting_nodes, list) or len(starting_nodes) != node_count:
        raise ValueError("Tier-3 continuation node count changed after preflight")
    starting_energies = continuation.get("starting_node_energies_hartree")
    if not isinstance(starting_energies, list) or len(starting_energies) != node_count:
        raise ValueError("Tier-3 continuation energy count changed after preflight")
    refinement = continuation.get("adaptive_refinement")
    if not isinstance(refinement, Mapping):
        raise ValueError("Tier-3 continuation lacks its curvature-refinement audit")
    if int(refinement.get("refined_node_count", -1)) != node_count:
        raise ValueError("Tier-3 refinement audit contradicts the request node count")
    previous_result = Path(str(continuation.get("previous_result", ""))).expanduser().resolve()
    previous_request = Path(str(continuation.get("previous_request", ""))).expanduser().resolve()
    complete_root = tier2.parent / "complete-string"
    previous_parent_is_valid = bool(
        previous_result.parent == complete_root
        or previous_result.parent.parent == complete_root
        and previous_result.parent.name.startswith("continuation-")
    )
    if (
        source.parent.parent != complete_root
        or not previous_parent_is_valid
        or previous_request != Path(str(_read_object(previous_result)["request_path"])).resolve()
        or not source.parent.name.startswith("continuation-")
    ):
        raise ValueError("Tier-3 continuation directory contradicts its lineage")


def _validate_tier2_exploitation_escalation(
    tier2_path: Path,
    failure_path: Path,
) -> tuple[dict[str, object], tuple[Path, ...]]:
    """Require an audited 50-step exhaustion from this exact Tier-2 seed."""

    failure = _read_object(failure_path)
    if failure.get("schema") != "matrix.keymaker.ts_guess_exploitation_failure.v1":
        raise ValueError("Tier-3 exploitation escalation has an unsupported failure record")
    if failure.get("message") != "standard TS exploitation did not converge: max_steps":
        raise ValueError("Tier-3 escalation requires an exhausted standard exploitation")
    request_path = Path(str(failure.get("request_path", ""))).expanduser().resolve()
    if not request_path.is_file() or request_path.parent != failure_path.parent:
        raise ValueError("Tier-3 escalation failure does not identify its request")
    request = _read_object(request_path)
    if (
        request.get("schema") != "matrix.keymaker.ts_guess_exploitation_request.v1"
        or request.get("selection_authorization") != "AUTOMATIC_BRACKETED_TIER2_MAXIMUM"
        or Path(str(request.get("freezing_string_result", ""))).expanduser().resolve() != tier2_path
    ):
        raise ValueError("Tier-3 escalation is not bound to this Tier-2 maximum")
    maximum_steps = int(request.get("maximum_steps", 0))
    if maximum_steps != 50:
        raise ValueError("Tier-3 escalation requires the qualified 50-step exploitation")
    summary_path = failure_path.parent / "link" / "optimizer_summary.json"
    summary = _read_object(summary_path)
    iterations = summary.get("iterations")
    if (
        summary.get("status") != "max_steps"
        or not isinstance(iterations, list)
        or len(iterations) != maximum_steps
    ):
        raise ValueError("Tier-3 escalation lacks a complete max-step optimizer record")
    return (
        {
            "reason": "TIER2_BRACKETED_MAXIMUM_EXPLOITATION_MAX_STEPS",
            "maximum_steps": maximum_steps,
            "failure_record": str(failure_path),
            "exploitation_request": str(request_path),
            "optimizer_summary": str(summary_path),
        },
        (failure_path, request_path, summary_path),
    )


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _bounded_trust_attempt_count(initial_radius: float, minimum_radius: float) -> int:
    """Count halvings while retaining the last radius not below the floor."""

    initial = float(initial_radius)
    minimum = float(minimum_radius)
    if not np.isfinite(initial) or not np.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("Tier-3 trust radii must be finite and positive")
    if initial < minimum:
        raise ValueError("Tier-3 initial trust radius is below its retry floor")
    return int(np.floor(np.log2(initial / minimum))) + 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run an authorized Tier-3 complete TS string")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_transition_state_complete_string(args.request)
    except Exception as exc:
        failure = {
            "schema": "matrix.keymaker.ts_guess_complete_string_failure.v1",
            "request_path": str(args.request.expanduser().resolve()),
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        args.request.expanduser().resolve().parent.joinpath(
            "complete-string-failure.json"
        ).write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ArcReparameterizationTarget",
    "PreparedTransitionStateCompleteString",
    "TIER3_LOCAL_STRING_QUALIFICATION_CONTRACT",
    "TIER3_STRING_CONTRACT",
    "TS_GUESS_COMPLETE_STRING_REQUEST_SCHEMA",
    "TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA",
    "TS_GUESS_LOCAL_STRING_QUALIFICATION_SCHEMA",
    "complete_string_arc_targets",
    "prepare_transition_state_complete_string",
    "prepare_transition_state_complete_string_continuation",
    "qualify_transition_state_complete_string_local_maxima",
    "run_transition_state_complete_string",
]
