"""KEYMAKER route for generating a TS seed from two minimum geometries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Sequence

import numpy as np

from matrix_chem import (
    build_endpoint_primitive_partition,
    build_transition_state_guess,
    partition_reaction_topology,
    reaction_atlas_entry,
    read_geometry,
    read_molecular_symmetry,
    read_oracle_transition_state_geometry_contract,
    read_oracle_sonic_contract,
    read_xyz,
    write_xyz,
)
from matrix_link import (
    SonicEndpointPath,
    SonicEndpointPathImage,
    endpoint_path_coordinate_frame,
    fit_sonic_path_energy_maximum,
    realize_mixed_sonic_rigid_pose_endpoint_fraction,
    realize_mixed_sonic_rigid_pose_endpoint_path,
    realize_rigid_pose_endpoint_fraction,
    realize_rigid_pose_endpoint_path,
    realize_sonic_endpoint_fraction,
    realize_sonic_endpoint_path,
)
from matrix_oracle import (
    analyze_structure,
    write_exploration_coordinate_atlas_contract,
    write_oracle_sonic_contract_from_xyzin,
    write_oracle_transition_state_geometry_contract_from_xyzin,
)
from matrix_smith import (
    build_gic_definition_from_xyzin,
    combine_endpoint_connectivity_sonic_definitions,
    combine_endpoint_sonic_definitions,
    evaluate_gic_values,
    gic_definition_section_lines,
    gic_definition_json,
    gic_definition_from_dict,
    materialize_soop_definition,
    read_gic_definition_from_xyzin,
    recenter_sonic_definition_from_xyzin,
    sonic_definition_identity_sha256,
    write_reactive_sonic_pool_artifact,
    write_gic_definition_from_oracle_contract,
)


@dataclass(frozen=True)
class TransitionStateGuessWorkflowResult:
    schema: str
    scientific_phase: str
    scientific_path: str
    artifact_role: str
    chart_lifecycle: str
    source_kind: str
    start_minimum: str
    end_minimum: str
    output_directory: str
    central_guess: str
    central_guess_role: str
    image_paths: tuple[str, ...]
    path_fractions: tuple[float, ...]
    canonical_endpoint_geometries: tuple[str, str]
    endpoint_pair_identity_sha256: str
    reactive_source_count: int
    atom_mapping: tuple[int, ...]
    backend: str
    method: str
    charge: int
    multiplicity: int
    reaction_class_id: str
    path_builder: str
    mobile_atoms: tuple[int, ...]
    start_anchor_atoms: tuple[int, ...]
    end_anchor_atoms: tuple[int, ...]
    common_definition_count: int
    reactive_rank: int
    reactive_source_labels: tuple[str, ...]
    reactive_transformation: tuple[tuple[float, ...], ...]
    endpoint_sonic_definitions: tuple[str, str]
    combined_sonic_definition: str
    path_coordinate_residual_max: float
    path_branch_rms_max_angstrom: float
    path_realization_iterations: tuple[int, ...]
    selection_status: str
    selected_geometry: str
    guess_search_only: bool
    optimization_handoff: str
    exploitation_handoff_directory: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TransitionStateGuessSelectionResult:
    schema: str
    scientific_phase: str
    scientific_path: str
    exploration_manifest: str
    energy_units: str
    energies_hartree: tuple[float, ...]
    discrete_maximum_index: int
    interpolation_bracket_indices: tuple[int, int, int]
    selected_fraction: float
    estimated_energy_hartree: float
    curvature_hartree: float
    selected_geometry: str
    selected_geometry_sha256: str
    exploitation_directory: str
    exploitation_xyzin: str
    standard_ts_sonic_definition: str
    standard_ts_sonic_identity_sha256: str
    standard_ts_sonic_rank: int
    standard_ts_sonic_target_rank: int
    standard_ts_category: str
    standard_ts_reaction_kernel: tuple[tuple[int, int, str], ...]
    selected_coordinate_residual: float
    selected_branch_rms_angstrom: float
    handoff_content: str
    exploration_chart_transferred: bool
    ready_for_standard_link_ts: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class TransitionStateGuessEscalationError(RuntimeError):
    """A valid Tier-0 path needs a more flexible exploration tier."""


@dataclass(frozen=True)
class StandardTransitionStateHandoff:
    directory: Path
    geometry_path: Path
    xyzin_path: Path
    sonic_definition_path: Path
    sonic_definition: object
    geometry_contract: object


def prepare_standard_transition_state_handoff(
    atom_symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    target_directory: Path | str,
    *,
    expected_reaction_class: str,
    comment: str,
    source_metadata: dict[str, object] | None = None,
    cartesian_symmetrization: str | None = None,
    lifecycle_anchor_xyzin: Path | str | None = None,
    endpoint_sonic_definitions: tuple[object, object] | None = None,
) -> StandardTransitionStateHandoff:
    """Re-perceive a TS and install its connectivity-complete SONIC basis."""

    target = Path(target_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"TS exploitation directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        staged_xyz = staging / "initial-geometry.xyz"
        write_xyz(
            staged_xyz,
            tuple(str(value) for value in atom_symbols),
            np.asarray(coordinates_angstrom, dtype=float),
            comment=str(comment),
            precision=16,
        )
        staged_xyzin = staging / "initial-geometry.xyzin"
        analysis_kwargs = (
            {}
            if cartesian_symmetrization is None
            else {"cartesian_symmetrization": str(cartesian_symmetrization)}
        )
        analysis = analyze_structure(
            staged_xyz,
            staged_xyzin,
            source_kind="xyz",
            **analysis_kwargs,
        )
        if analysis.status != "PASS":
            raise RuntimeError("ORACLE analysis of the selected TS seed failed")
        write_oracle_sonic_contract_from_xyzin(staged_xyzin)
        anchor_path = (
            None
            if lifecycle_anchor_xyzin is None
            else Path(lifecycle_anchor_xyzin).expanduser().resolve()
        )
        lifecycle_anchor = (
            None
            if anchor_path is None
            else read_oracle_transition_state_geometry_contract(anchor_path)
        )
        ts_contract = write_oracle_transition_state_geometry_contract_from_xyzin(
            staged_xyzin,
            lifecycle_anchor=lifecycle_anchor,
        )
        # The endpoint reaction class and the single-geometry TS category are
        # complementary records.  A saddle seed can legitimately have the
        # topology of either basin (or an intermediate topology), so the
        # endpoint-derived class must not be imposed as a single-geometry
        # ORACLE classification constraint.
        if expected_reaction_class == "ATOM_TRANSFER" and len(ts_contract.reaction_kernel) < 2:
            raise RuntimeError(
                "single-geometry ORACLE TS atom-transfer kernel requires two reactive arms"
            )
        endpoint_combination = None
        endpoint_candidate_path = None
        endpoint_reactive_pool_path = None
        if endpoint_sonic_definitions is not None:
            if anchor_path is not None:
                raise ValueError(
                    "endpoint connectivity charts and a lifecycle anchor are mutually exclusive"
                )
            standard_definition = write_gic_definition_from_oracle_contract(
                staged_xyzin,
                symmetrize=True,
                orientation="SONIC",
                scientific_path="TRANSITION_STATE",
            )
            endpoint_combination = combine_endpoint_connectivity_sonic_definitions(
                endpoint_sonic_definitions[0],
                endpoint_sonic_definitions[1],
                atom_symbols,
                np.asarray(read_xyz(staged_xyzin).coordinates_angstrom, dtype=float),
                reaction_class_id=expected_reaction_class,
            )
            endpoint_candidate_path = staging / "endpoint-connectivity-candidate.xyzin"
            shutil.copyfile(staged_xyzin, endpoint_candidate_path)
            endpoint_candidate_definition = materialize_soop_definition(
                endpoint_combination.definition,
                read_oracle_sonic_contract(staged_xyzin),
                symmetry_operations=read_molecular_symmetry(staged_xyzin).operations,
            )
            endpoint_candidate_definition = recenter_sonic_definition_from_xyzin(
                endpoint_candidate_path,
                endpoint_candidate_definition,
                preserve_primitive_source=True,
            )
            from matrix_core import replace_section

            replace_section(
                endpoint_candidate_path,
                "GIC",
                gic_definition_section_lines(endpoint_candidate_definition),
            )
            if endpoint_combination.reactive_family_mixing_allowed:
                endpoint_reactive_pool_path = staging / "endpoint-reactive-sonic-pool.json"
                write_reactive_sonic_pool_artifact(
                    endpoint_reactive_pool_path,
                    endpoint_combination.reactive_pool_definition,
                    common_count=endpoint_combination.common_count,
                    source_topology_ids=tuple(
                        sonic_definition_identity_sha256(definition)
                        for definition in endpoint_sonic_definitions
                    ),
                )
        elif anchor_path is None:
            standard_definition = write_gic_definition_from_oracle_contract(
                staged_xyzin,
                symmetrize=True,
                orientation="SONIC",
                scientific_path="TRANSITION_STATE",
            )
        else:
            standard_definition = recenter_sonic_definition_from_xyzin(
                staged_xyzin,
                read_gic_definition_from_xyzin(anchor_path),
            )
        # The .xyzin is the authoritative KEYMAKER handoff, not merely an
        # ORACLE construction scratch file.  Persist the exact SOOP-only chart
        # delivered in the companion JSON so replay never exposes the
        # provisional U/IMPD primitive pool.
        from matrix_core import replace_section

        replace_section(
            staged_xyzin,
            "GIC",
            gic_definition_section_lines(standard_definition),
        )
        staged_definition = staging / "standard-ts-sonic-definition.json"
        staged_definition.write_text(
            gic_definition_json(standard_definition) + "\n", encoding="utf-8"
        )
        target_manifest = staging / "handoff-manifest.json"
        target_manifest.write_text(
            json.dumps(
                {
                    "schema": "matrix.keymaker.transition_state_exploitation_handoff.v1",
                    "source_phase": "exploration",
                    "source_path": "transition_state_search",
                    "handoff_content": (
                        "CARTESIAN_GEOMETRY_PLUS_ENDPOINT_CONNECTIVITY_CANDIDATE"
                        if endpoint_combination is not None
                        else "CARTESIAN_GEOMETRY_ONLY"
                        if anchor_path is None
                        else "CARTESIAN_GEOMETRY_PLUS_CERTIFIED_REACTION_AND_SONIC_IDENTITY"
                    ),
                    "exploration_chart_transferred": False,
                    "endpoint_connectivity_pool_used": endpoint_reactive_pool_path is not None,
                    "endpoint_connectivity_change": (
                        None
                        if endpoint_combination is None
                        else endpoint_combination.connectivity_change
                    ),
                    "endpoint_reactive_family_mixing_allowed": (
                        None
                        if endpoint_combination is None
                        else endpoint_combination.reactive_family_mixing_allowed
                    ),
                    "endpoint_connectivity_candidate": (
                        None
                        if endpoint_candidate_path is None
                        else endpoint_candidate_path.name
                    ),
                    "endpoint_reactive_sonic_pool": (
                        None
                        if endpoint_reactive_pool_path is None
                        else endpoint_reactive_pool_path.name
                    ),
                    "endpoint_reactive_sonic_policy": (
                        None
                        if endpoint_reactive_pool_path is None
                        else "FULL_POOL_DLC_PLUS_REACTIVE_WILSON_GF"
                    ),
                    "endpoint_candidate_selection": (
                        None
                        if endpoint_candidate_path is None
                        else "DEFERRED_TO_INITIAL_HESSIAN_MODE_AND_CURVATURE_GATE"
                    ),
                    "conserved_sonic_count": (
                        None
                        if endpoint_combination is None
                        else endpoint_combination.common_count
                    ),
                    "reactive_source_count": (
                        None
                        if endpoint_reactive_pool_path is None
                        else len(endpoint_combination.reactive_source_labels)
                    ),
                    "certified_sonic_identity_recentered": anchor_path is not None,
                    "reaction_kernel_lifecycle": (
                        "FRESH_SINGLE_GEOMETRY_PERCEPTION"
                        if anchor_path is None
                        else "CERTIFIED_KERNEL_ANCHORED_FRESH_PERCEPTION"
                    ),
                    "reaction_kernel_anchor": (
                        None if anchor_path is None else str(anchor_path)
                    ),
                    "initial_geometry": "initial-geometry.xyz",
                    "oracle_smith_state": "initial-geometry.xyzin",
                    "standard_ts_sonic_definition": "standard-ts-sonic-definition.json",
                    "ready_for_standard_link_ts": True,
                    "source_metadata": dict(source_metadata or {}),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return StandardTransitionStateHandoff(
        directory=target,
        geometry_path=target / "initial-geometry.xyz",
        xyzin_path=target / "initial-geometry.xyzin",
        sonic_definition_path=target / "standard-ts-sonic-definition.json",
        sonic_definition=standard_definition,
        geometry_contract=ts_contract,
    )


def run_transition_state_guess_from_minima(
    project_root: Path | str,
    start_minimum: Path | str,
    end_minimum: Path | str,
    *,
    images: int = 7,
    output_directory: Path | str | None = None,
    atom_mapping: tuple[int, ...] | None = None,
    backend: str = "xtb",
    method: str = "GFN2-xTB",
) -> TransitionStateGuessWorkflowResult:
    """Prepare a self-contained TS seed from two endpoint minima."""

    root = Path(project_root).expanduser().resolve()
    start_path = Path(start_minimum).expanduser().resolve()
    end_path = Path(end_minimum).expanduser().resolve()
    start = _read_geometry(start_path)
    end = _read_geometry(end_path)
    topology = partition_reaction_topology(start, end, atom_mapping=atom_mapping)
    coordinate_partition = build_endpoint_primitive_partition(start, end, topology)
    if coordinate_partition.start_unmatched_nonreactive or (
        coordinate_partition.end_unmatched_nonreactive
    ):
        raise ValueError(
            "endpoint coordinate differences extend beyond the classified reaction kernel"
        )
    path = build_transition_state_guess(
        start,
        end,
        images=images,
        atom_mapping=atom_mapping,
    )
    selection_status = "PENDING_ENERGY_SCAN"
    central_guess_role = "PROVISIONAL_UNSCANNED_MIDDLE_IMAGE"
    charge = 0 if path.start.charge is None else int(path.start.charge)
    multiplicity = 1 if path.start.multiplicity is None else int(path.start.multiplicity)
    target = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else root / "keymaker-pipeline" / "exploration" / "transition-state-search"
    )
    target.mkdir(parents=True, exist_ok=True)
    canonical_start = target / "minimum-a-canonical.xyz"
    canonical_end = target / "minimum-b-canonical.xyz"
    write_xyz(
        canonical_start,
        path.start.atoms,
        path.start.coordinates_angstrom,
        comment=(
            "Canonical first minimum for endpoint SONIC construction; "
            f"charge={charge}; multiplicity={multiplicity}"
        ),
        precision=16,
    )
    write_xyz(
        canonical_end,
        path.end.atoms,
        path.end.coordinates_angstrom,
        comment=(
            "Mapped and aligned second minimum for endpoint SONIC construction; "
            f"charge={charge}; multiplicity={multiplicity}"
        ),
        precision=16,
    )
    start_xyzin = target / "minimum-a.xyzin"
    end_xyzin = target / "minimum-b.xyzin"
    for source, xyzin in ((canonical_start, start_xyzin), (canonical_end, end_xyzin)):
        analysis = analyze_structure(
            source,
            xyzin,
            source_kind="xyz",
            cartesian_symmetrization="retain",
        )
        if analysis.status != "PASS":
            raise RuntimeError(f"ORACLE endpoint analysis failed: {source}")
        write_oracle_sonic_contract_from_xyzin(xyzin)
    reaction_class = topology.reaction_class_id
    write_exploration_coordinate_atlas_contract(start_xyzin)
    write_exploration_coordinate_atlas_contract(end_xyzin)
    if reaction_class in {
        "ATOM_TRANSFER",
        "FRAGMENT_TRANSFER",
        "RING_OPENING",
        "RING_CLOSURE",
        "DIATOMIC_ELIMINATION",
        "DIATOMIC_ADDITION",
        "SUBSTITUTION",
        "REARRANGEMENT",
    }:
        start_sonic = build_gic_definition_from_xyzin(
            start_xyzin,
            symmetrize=False,
            fragment_context="exploration",
            separate_exocyclic_torsions=True,
        )
        end_sonic = build_gic_definition_from_xyzin(
            end_xyzin,
            symmetrize=False,
            fragment_context="exploration",
            separate_exocyclic_torsions=True,
        )
        combined = combine_endpoint_sonic_definitions(
            start_sonic,
            end_sonic,
            path.start.atoms,
            reaction_class_id=reaction_class,
        )
        definition = combined.definition
        path_builder = reaction_atlas_entry(reaction_class).coordinate_builder
        common_count = combined.common_count
        reactive_rank = len(combined.transformation)
        reactive_labels = combined.source_labels
        reactive_transformation = combined.transformation
        realized_path, selection_status = _realize_tier0_or_tier1_scaffold(
            definition,
            path.start.atoms,
            path.start.coordinates_angstrom,
            path.end.coordinates_angstrom,
            path.images,
            images=images,
            symmetry=None,
        )
        path_residual = realized_path.maximum_residual_norm
        path_branch_rms = realized_path.maximum_branch_rms_angstrom
        path_iterations = tuple(
            image.realization_iterations for image in realized_path.images
        )
    elif reaction_class in {
        "CONFORMATIONAL_TRANSITION",
        "NONCOVALENT_REORIENTATION",
    }:
        start_sonic = build_gic_definition_from_xyzin(
            start_xyzin,
            symmetrize=False,
            fragment_context="exploration",
            separate_exocyclic_torsions=True,
        )
        end_sonic = build_gic_definition_from_xyzin(
            end_xyzin,
            symmetrize=False,
            fragment_context="exploration",
            separate_exocyclic_torsions=True,
        )
        definition = start_sonic
        start_values = evaluate_gic_values(
            definition, coordinates_angstrom=path.start.coordinates_angstrom
        )
        end_values = evaluate_gic_values(
            definition, coordinates_angstrom=path.end.coordinates_angstrom
        )
        frame = endpoint_path_coordinate_frame(definition, start_values, end_values)
        displacement = np.asarray(frame.displacement, dtype=float)
        reactive_labels = tuple(
            definition.gics[index].identifier
            for index in np.flatnonzero(np.abs(displacement) > 1.0e-10)
        )
        reactive_transformation = (frame.reaction_direction,)
        common_count = len(definition.gics)
        reactive_rank = 1
        if reaction_class == "CONFORMATIONAL_TRANSITION":
            path_builder = "COMMON_PERIODIC_SONIC_PATH"
            realized_path, selection_status = _realize_tier0_or_tier1_scaffold(
                definition,
                path.start.atoms,
                path.start.coordinates_angstrom,
                path.end.coordinates_angstrom,
                path.images,
                images=images,
                symmetry=None,
            )
            path_residual = realized_path.maximum_residual_norm
            path_branch_rms = realized_path.maximum_branch_rms_angstrom
            path_iterations = tuple(
                image.realization_iterations for image in realized_path.images
            )
        else:
            path_builder = "QUATERNION_RIGID_POSE_PATH"
            try:
                realized_path = realize_rigid_pose_endpoint_path(
                    definition,
                    path.start.coordinates_angstrom,
                    path.end.coordinates_angstrom,
                    images=images,
                )
                path_residual = 0.0
                path_branch_rms = max(
                    realized_path.start_reproduction_rms_angstrom,
                    realized_path.end_reproduction_rms_angstrom,
                )
                path_iterations = (0,) * images
            except ValueError as exc:
                if "not rigidly representable" not in str(exc):
                    raise
                path_builder = "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH"
                try:
                    realized_path = realize_mixed_sonic_rigid_pose_endpoint_path(
                        definition,
                        path.start.atoms,
                        path.start.coordinates_angstrom,
                        path.end.coordinates_angstrom,
                        images=images,
                    )
                except RuntimeError as path_error:
                    realized_path = _tier1_cartesian_scaffold(path.images, path_error)
                    selection_status = "REQUIRES_TIER1_ORTHOGONAL_RELAXATION"
                path_residual = realized_path.maximum_internal_coordinate_residual
                path_branch_rms = max(
                    realized_path.maximum_internal_branch_rms_angstrom,
                    realized_path.start_reproduction_rms_angstrom,
                    realized_path.end_reproduction_rms_angstrom,
                )
                path_iterations = (0,) * images
    else:
        raise NotImplementedError(
            f"TS exploration path is not executable for {reaction_class}"
        )
    combined_sonic_path = target / "combined-sonic-definition.json"
    combined_sonic_path.write_text(
        gic_definition_json(definition) + "\n",
        encoding="utf-8",
    )
    image_paths: list[str] = []
    for image in realized_path.images:
        image_path = target / f"image-{image.index:03d}.xyz"
        write_xyz(
            image_path,
            path.start.atoms,
            image.coordinates_angstrom,
            comment=(
                f"{path_builder} endpoint path {image.index}/{images - 1} "
                f"(s={image.fraction:.8f}); charge={charge}; "
                f"multiplicity={multiplicity}"
            ),
            precision=16,
        )
        image_paths.append(str(image_path))
    result = TransitionStateGuessWorkflowResult(
        schema="matrix.keymaker.transition_state_guess.v7",
        scientific_phase="exploration",
        scientific_path="transition_state_search",
        artifact_role="temporary_ts_seed_search",
        chart_lifecycle="EXPLORATION_ONLY",
        source_kind="TWO_MINIMA",
        start_minimum=str(start_path),
        end_minimum=str(end_path),
        output_directory=str(target),
        central_guess=image_paths[len(image_paths) // 2],
        central_guess_role=(
            central_guess_role
            if selection_status == "PENDING_ENERGY_SCAN"
            else "TIER1_BRANCH_SCAFFOLD_MIDDLE_IMAGE"
        ),
        image_paths=tuple(image_paths),
        path_fractions=tuple(image.fraction for image in realized_path.images),
        canonical_endpoint_geometries=(str(canonical_start), str(canonical_end)),
        endpoint_pair_identity_sha256=_canonical_endpoint_pair_identity(
            path.start.atoms,
            path.start.coordinates_angstrom,
            path.end.coordinates_angstrom,
        ),
        reactive_source_count=len(reactive_labels),
        atom_mapping=path.atom_mapping,
        backend=str(backend),
        method=str(method),
        charge=charge,
        multiplicity=multiplicity,
        reaction_class_id=reaction_class,
        path_builder=path_builder,
        mobile_atoms=topology.mobile_atoms,
        start_anchor_atoms=topology.start_anchor_atoms,
        end_anchor_atoms=topology.end_anchor_atoms,
        common_definition_count=common_count,
        reactive_rank=reactive_rank,
        reactive_source_labels=reactive_labels,
        reactive_transformation=reactive_transformation,
        endpoint_sonic_definitions=(str(start_xyzin), str(end_xyzin)),
        combined_sonic_definition=str(combined_sonic_path),
        path_coordinate_residual_max=path_residual,
        path_branch_rms_max_angstrom=path_branch_rms,
        path_realization_iterations=path_iterations,
        selection_status=selection_status,
        selected_geometry="",
        guess_search_only=True,
        optimization_handoff="STANDARD_TS_ORACLE_SMITH_LINK_REPERCEPTION",
        exploitation_handoff_directory=str(
            root / "keymaker-pipeline" / "exploitation" / "transition-state"
        ),
    )
    (target / "guess-manifest.json").write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _canonical_endpoint_pair_identity(
    atoms: Sequence[str],
    first_coordinates_angstrom: np.ndarray,
    second_coordinates_angstrom: np.ndarray,
) -> str:
    """Return an orientation- and endpoint-order-invariant mapped-pair key."""

    symbols = tuple(str(atom) for atom in atoms)

    def endpoint_payload(coordinates: np.ndarray) -> bytes:
        values = np.asarray(coordinates, dtype=float)
        if values.shape != (len(symbols), 3):
            raise ValueError("canonical endpoint identity has incompatible coordinates")
        distances = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
        payload = {
            "atoms": symbols,
            "pair_distances_angstrom": np.round(distances, decimals=10).tolist(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    endpoints = sorted(
        (endpoint_payload(first_coordinates_angstrom), endpoint_payload(second_coordinates_angstrom))
    )
    digest = hashlib.sha256()
    for payload in endpoints:
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)
    return digest.hexdigest()


def _realize_tier0_or_tier1_scaffold(
    definition,
    atom_symbols: Sequence[str],
    start_coordinates_angstrom: np.ndarray,
    end_coordinates_angstrom: np.ndarray,
    cartesian_images,
    *,
    images: int,
    symmetry,
) -> tuple[SonicEndpointPath, str]:
    """Realize Tier 0 or retain a Cartesian scaffold for mandatory Tier 1.

    A failed nonlinear realization or incompatible endpoint continuations is
    scientific evidence that the one-dimensional Tier-0 path is insufficient.
    The aligned Cartesian images are retained only as protected bookkeeping;
    Tier 1 rebuilds every interior seed by continuation from each endpoint.
    """

    try:
        realized = realize_sonic_endpoint_path(
            definition,
            atom_symbols,
            start_coordinates_angstrom,
            end_coordinates_angstrom,
            images=images,
            symmetry=symmetry,
        )
    except (FloatingPointError, RuntimeError) as exc:
        message = str(exc)
        if isinstance(exc, FloatingPointError) and message == "fragment orientation is underdefined":
            return (
                _tier1_cartesian_scaffold(cartesian_images, exc),
                "REQUIRES_TIER1_ORTHOGONAL_RELAXATION",
            )
        if not (
            message.startswith("SONIC endpoint-path back-transformation did not converge")
            or message.startswith(
                "forward/backward SONIC continuations reached different Cartesian branches"
            )
        ):
            raise
        return (
            _tier1_cartesian_scaffold(cartesian_images, exc),
            "REQUIRES_TIER1_ORTHOGONAL_RELAXATION",
        )
    return realized, "PENDING_ENERGY_SCAN"


def _tier1_cartesian_scaffold(
    cartesian_images,
    error: RuntimeError | FloatingPointError,
) -> SonicEndpointPath:
    message = str(error)
    residual = _reported_path_metric(message, "residual=")
    branch_rms = _reported_path_metric(message, "rms=")
    images = tuple(
        SonicEndpointPathImage(
            index=int(image.index),
            fraction=float(image.fraction),
            coordinates_angstrom=tuple(
                tuple(float(value) for value in row)
                for row in image.geometry.coordinates_angstrom
            ),
            residual_norm=residual,
            realization_iterations=0,
            branch_rms_angstrom=branch_rms,
        )
        for image in cartesian_images
    )
    return SonicEndpointPath(
        schema="matrix.link.sonic_endpoint_path.tier1_scaffold.v1",
        images=images,
        maximum_residual_norm=residual,
        maximum_branch_rms_angstrom=branch_rms,
        symmetry_preserved=False,
    )


def _reported_path_metric(message: str, marker: str) -> float:
    if marker not in message:
        return 0.0
    token = message.split(marker, 1)[1].split()[0]
    try:
        value = float(token)
    except ValueError:
        return 0.0
    return value if np.isfinite(value) and value >= 0.0 else 0.0


def finalize_transition_state_guess_search(
    exploration_manifest: Path | str,
    energies_hartree: Sequence[float],
    *,
    exploitation_directory: Path | str | None = None,
) -> TransitionStateGuessSelectionResult:
    """Select the path maximum and build its chart from endpoint connectivities."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_exploration_manifest(payload, manifest_path)
    energies = tuple(float(value) for value in energies_hartree)
    fractions = tuple(float(value) for value in payload["path_fractions"])
    if len(energies) != len(fractions):
        raise ValueError(
            "TS-search energy count must equal the complete exploration image count"
        )
    estimate = fit_sonic_path_energy_maximum(fractions, energies)

    exploration_directory = manifest_path.parent.resolve()
    selection_report = exploration_directory / "energy-selection.json"
    if selection_report.exists():
        raise FileExistsError(f"TS-search selection already exists: {selection_report}")
    definition_path = _contained_file(
        payload["combined_sonic_definition"], exploration_directory
    )
    definition = gic_definition_from_dict(
        json.loads(definition_path.read_text(encoding="utf-8"))
    )
    endpoint_paths = tuple(
        _contained_file(value, exploration_directory)
        for value in payload["canonical_endpoint_geometries"]
    )
    start = read_xyz(endpoint_paths[0])
    end = read_xyz(endpoint_paths[1])
    if start.atoms != end.atoms:
        raise ValueError("canonical TS-search endpoints have incompatible atom ordering")
    endpoint_sonic_paths = tuple(
        _contained_file(value, exploration_directory)
        for value in payload["endpoint_sonic_definitions"]
    )
    endpoint_sonic_definitions = tuple(
        build_gic_definition_from_xyzin(
            path,
            symmetrize=False,
            fragment_context="exploration",
            separate_exocyclic_torsions=True,
        )
        for path in endpoint_sonic_paths
    )
    path_builder = str(payload.get("path_builder", "DUAL_ATTACHMENT_CHART"))
    if path_builder == "QUATERNION_RIGID_POSE_PATH":
        selected = realize_rigid_pose_endpoint_fraction(
            definition,
            start.coordinates_angstrom,
            end.coordinates_angstrom,
            estimate.fraction,
        )
        selected_residual = 0.0
        selected_branch_rms = float(payload["path_branch_rms_max_angstrom"])
    elif path_builder == "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH":
        selected = realize_mixed_sonic_rigid_pose_endpoint_fraction(
            definition,
            start.atoms,
            start.coordinates_angstrom,
            end.coordinates_angstrom,
            estimate.fraction,
        )
        selected_residual = 0.0
        selected_branch_rms = float(payload["path_branch_rms_max_angstrom"])
    else:
        selected = realize_sonic_endpoint_fraction(
            definition,
            start.atoms,
            start.coordinates_angstrom,
            end.coordinates_angstrom,
            estimate.fraction,
            symmetry=(
                read_molecular_symmetry(endpoint_sonic_paths[0])
                if path_builder == "DUAL_ATTACHMENT_CHART"
                else None
            ),
        )
        selected_residual = selected.residual_norm
        selected_branch_rms = selected.branch_rms_angstrom

    if str(payload["reaction_class_id"]) == "NONCOVALENT_REORIENTATION":
        topology = partition_reaction_topology(
            start,
            end,
            atom_mapping=tuple(int(value) for value in payload["atom_mapping"]),
        )
        clashes = _interfragment_vdw_clashes(
            start.atoms,
            np.asarray(selected.coordinates_angstrom, dtype=float),
            topology.mobile_atoms,
            topology.fixed_atoms,
        )
        if clashes:
            detail = ", ".join(
                f"{left}-{right}:{distance:.6f}<{minimum:.6f}A"
                for left, right, distance, minimum in clashes
            )
            raise TransitionStateGuessEscalationError(
                "Tier-0 noncovalent path has interfragment van der Waals clashes; "
                f"orthogonally relaxed Tier 1 is required ({detail})"
            )

    target = (
        Path(exploitation_directory).expanduser().resolve()
        if exploitation_directory is not None
        else exploration_directory / "exploitation-transition-state"
    )
    handoff = prepare_standard_transition_state_handoff(
        start.atoms,
        np.asarray(selected.coordinates_angstrom, dtype=float),
        target,
        expected_reaction_class=str(payload["reaction_class_id"]),
        comment=(
            "TS seed selected by GFN2-xTB SONIC-path interpolation "
            f"(s={estimate.fraction:.16g})"
        ),
        source_metadata={
            "exploration_reaction_class": str(payload["reaction_class_id"]),
            "selection": "BRACKETED_TIER0_ENERGY_MAXIMUM",
        },
        cartesian_symmetrization="apply",
        endpoint_sonic_definitions=(
            endpoint_sonic_definitions[0], endpoint_sonic_definitions[1]
        ),
    )
    selected_geometry = handoff.geometry_path
    exploitation_xyzin = handoff.xyzin_path
    standard_definition_path = handoff.sonic_definition_path
    standard_definition = handoff.sonic_definition
    ts_contract = handoff.geometry_contract
    result = TransitionStateGuessSelectionResult(
        schema="matrix.keymaker.transition_state_guess_selection.v1",
        scientific_phase="exploration",
        scientific_path="transition_state_search",
        exploration_manifest=str(manifest_path),
        energy_units="hartree",
        energies_hartree=energies,
        discrete_maximum_index=estimate.discrete_index,
        interpolation_bracket_indices=estimate.bracket_indices,
        selected_fraction=estimate.fraction,
        estimated_energy_hartree=estimate.estimated_energy_hartree,
        curvature_hartree=estimate.curvature_hartree,
        selected_geometry=str(selected_geometry),
        selected_geometry_sha256=hashlib.sha256(selected_geometry.read_bytes()).hexdigest(),
        exploitation_directory=str(target),
        exploitation_xyzin=str(exploitation_xyzin),
        standard_ts_sonic_definition=str(standard_definition_path),
        standard_ts_sonic_identity_sha256=sonic_definition_identity_sha256(
            standard_definition
        ),
        standard_ts_sonic_rank=standard_definition.rank,
        standard_ts_sonic_target_rank=standard_definition.target_rank,
        standard_ts_category=ts_contract.category_id,
        standard_ts_reaction_kernel=tuple(
            (edge.atoms[0], edge.atoms[1], edge.role)
            for edge in ts_contract.reaction_kernel
        ),
        selected_coordinate_residual=selected_residual,
        selected_branch_rms_angstrom=selected_branch_rms,
        handoff_content="CARTESIAN_GEOMETRY_PLUS_ENDPOINT_CONNECTIVITY_CANDIDATE",
        exploration_chart_transferred=False,
        ready_for_standard_link_ts=True,
    )
    selection_report.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _validate_exploration_manifest(payload: object, manifest_path: Path) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"invalid TS-search manifest object: {manifest_path}")
    if payload.get("schema") not in {
        "matrix.keymaker.transition_state_guess.v5",
        "matrix.keymaker.transition_state_guess.v6",
        "matrix.keymaker.transition_state_guess.v7",
    }:
        raise ValueError(f"TS-search manifest has invalid schema: {payload.get('schema')!r}")
    expected = {
        "scientific_phase": "exploration",
        "scientific_path": "transition_state_search",
        "chart_lifecycle": "EXPLORATION_ONLY",
        "selection_status": "PENDING_ENERGY_SCAN",
        "selected_geometry": "",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"TS-search manifest has invalid {key}: {payload.get(key)!r}")


def _contained_file(value: object, directory: Path) -> Path:
    path = Path(str(value)).expanduser().resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"TS-search artifact escapes its exploration directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"TS-search artifact not found: {path}")
    return path


def _interfragment_vdw_clashes(
    atom_symbols: Sequence[str],
    coordinates_angstrom: np.ndarray,
    mobile_atoms: Sequence[int],
    fixed_atoms: Sequence[int],
    *,
    minimum_scale: float = 0.65,
) -> tuple[tuple[int, int, float, float], ...]:
    """Return severe contacts only between the two endpoint fragments."""

    from matrix_chem.topology.elements import atomic_number
    from matrix_chem.topology.vdw_radii import uff_vdw_radius

    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    scale = float(minimum_scale)
    if coordinates.shape != (len(atom_symbols), 3) or not 0.0 < scale < 1.0:
        raise ValueError("invalid noncovalent Tier-0 clash audit")
    output: list[tuple[int, int, float, float]] = []
    for left in sorted({int(value) for value in mobile_atoms}):
        left_radius = uff_vdw_radius(int(atomic_number(atom_symbols[left]) or 0))
        if left_radius is None:
            continue
        for right in sorted({int(value) for value in fixed_atoms}):
            right_radius = uff_vdw_radius(int(atomic_number(atom_symbols[right]) or 0))
            if right_radius is None:
                continue
            minimum = scale * float(left_radius + right_radius)
            distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
            if distance < minimum:
                output.append((left + 1, right + 1, distance, minimum))
    return tuple(output)


def _read_geometry(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"minimum geometry not found: {path}")
    return read_xyz(path) if path.suffix.casefold() in {".xyz", ".xyzin"} else read_geometry(path)


__all__ = [
    "StandardTransitionStateHandoff",
    "TransitionStateGuessEscalationError",
    "TransitionStateGuessSelectionResult",
    "TransitionStateGuessWorkflowResult",
    "finalize_transition_state_guess_search",
    "prepare_standard_transition_state_handoff",
    "run_transition_state_guess_from_minima",
]
