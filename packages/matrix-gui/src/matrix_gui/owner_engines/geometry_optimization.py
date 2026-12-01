"""Verified Keymaker orchestration for ORACLE -> SMITH -> LINK -> ORACLE."""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, replace
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

from matrix_core import (
    CalculationLaunchAuthorization,
    CalculationLaunchPlan,
    CalculationResources,
    ProvenanceLedger,
    build_workflow_plan,
    calculation_protocol,
    complete_workflow_step,
    confirm_workflow_step,
    fail_workflow_step,
    read_workflow_plan,
    read_calculation_authorization_bundle,
    load_calculation_protocol_atlas,
    restart_workflow_step,
    start_workflow_step,
    workflow_step,
    write_workflow_plan,
    discover_execution_combinations,
    estimate_concurrent_jobs,
)
from matrix_chem import read_molecular_symmetry, read_xyzin_geometry, write_xyz
from matrix_qm import (
    BasisSetRequest,
    backend_execution_contract,
    canonical_backend_name,
    GDV_L1_BASIS,
    GDV_L1_METHOD,
    GDV_L1_ROUTE,
    acquire_basis_set,
    load_backend_execution_protocol,
    packaged_basis_set_path,
    recommend_qm_backend,
)

from ..actions import (
    link_optimize_action,
    oracle_import_action,
    oracle_reanalyze_action,
    oracle_smiles_import_action,
    smith_build_action,
)
from ..calculation_gateway import (
    authorize_gateway_calculation,
    prepare_gateway_calculation,
)
from ..inspectors import inspect_oracle, inspect_smith
from ..jobs import JobRecord, JobStatus, MatrixJobRunner
from ..project import open_matrix_project
from ..atomic_io import atomic_json_write


GEOMETRY_OPTIMIZATION_SCHEMA = "matrix.keymaker.geometry_optimization.v1"
STRUCTURE_ARTIFACT = "matrix.input.structure.v1"
ORACLE_ARTIFACT = "matrix.xyz.primitives.v2"
SMITH_ARTIFACT = "oracle.gic.definition.v1"
LINK_ARTIFACT = "matrix.link.optimized_structure.v1"
FINAL_ARTIFACT = "matrix.workflow.final_structure.v1"
AUTOMATIC_PLATEAU_RESTART_LIMIT = 2
KEYMAKER_L0_LABEL = "B3LYP-6-31+G*+D3BJ"
KEYMAKER_L1_LABEL = "revDSD-PBEP86-D3BJ/3F12-"


def _validate_link_optimizer_summary(
    summary: dict[str, Any],
    *,
    expected_stationary_point: str,
    expected_point_group: str = "C1",
    summary_path: Path | str | None = None,
) -> None:
    """Validate optimization completion without conflating it with TS certification."""

    if summary.get("schema") != "matrix.link.optimizer.summary.v1":
        raise RuntimeError("LINK optimizer summary has an unsupported schema")
    if not bool(summary.get("converged")):
        raise RuntimeError(f"LINK did not converge: {summary.get('status', 'unknown status')}")
    if summary.get("stationary_point") != expected_stationary_point:
        raise RuntimeError("LINK result has a different stationary-point protocol")
    if (
        expected_stationary_point == "transition_state"
        and summary.get("final_hessian_index") != 1
    ):
        raise RuntimeError("LINK transition state lacks an approximate index-one Hessian")
    point_group = str(expected_point_group).strip().upper()
    if point_group not in {"", "C1", "UNKNOWN"}:
        iterations = summary.get("iterations")
        statuses = {
            str(item.get("symmetry_status", ""))
            for item in iterations
            if isinstance(item, dict)
        } if isinstance(iterations, list) else set()
        manifest_path = Path(str(summary.get("runtime_method_manifest", "")))
        if not manifest_path.is_file() and summary_path is not None:
            # A remote LINK run records the absolute path valid on the compute
            # host.  After KeyMaker fetches the run directory, resolve that
            # artifact by basename beside the fetched summary instead of
            # rejecting an otherwise intact frozen-symmetry audit.
            fetched_manifest = Path(summary_path).parent / manifest_path.name
            if fetched_manifest.is_file():
                manifest_path = fetched_manifest
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        optimizer_settings = manifest.get("optimizer_settings", {})
        frozen_runtime = bool(
            manifest.get("symmetry_verification")
            == "validated_frozen_initial_group_and_per_iteration_gradient_projection"
            and isinstance(optimizer_settings, dict)
            and optimizer_settings.get("fd_totally_symmetric_only") is True
            and optimizer_settings.get("symmetrize_analytic_gradients") is True
        )
        if (
            statuses
            and statuses != {"frozen_initial_group_gradient_projection"}
        ) or not frozen_runtime:
            raise RuntimeError(
                f"LINK result did not preserve the frozen {point_group} symmetry contract"
            )


def _initialization_method_class(settings: "LinkOptimizationSettings") -> str:
    """Return the verified protocol class of the explicitly requested method."""

    method = settings.method.strip().casefold().replace("_", "-")
    compact = method.replace(" ", "")
    if compact in {
        "gfn-ff",
        "gfnff",
        "gfn0-xtb",
        "gfn1-xtb",
        "gfn2-xtb",
        "gfn0xtb",
        "gfn1xtb",
        "gfn2xtb",
    }:
        return "low_cost"
    if not compact and settings.backend.strip().casefold() == "xtb":
        # The verified MATRIX xTB adapter declares its empty method field as
        # the GFN2-xTB default; this is method metadata, not backend routing.
        return "low_cost"
    if not compact:
        raise ValueError("the initialization protocol needs an explicit final method class")
    return "higher_level"


@dataclass(frozen=True)
class LinkOptimizationSettings:
    stationary_point: str = "minimum"
    backend: str = "auto"
    method: str = "B3LYP"
    basis: str = "def2-SVP"
    route: str = ""
    extra_args: tuple[str, ...] = ()
    engine_command: str = ""
    executable: str = ""
    force_field: str = ""
    zaff_library: str = ""
    execution: str = "local"
    remote_host: str = ""
    remote_root: str = "~/MATRIX"
    remote_poll_seconds: float = 60.0
    charge: int = 0
    multiplicity: int = 1
    electronic_state: int = 0
    excited_states: int | None = None
    state_spin: str = "singlet"
    freeze_core: bool = False
    coordinate_kind: str = "sonic"
    coordinates: tuple[str, ...] = ()
    variables: str = ""
    fixed_atoms: tuple[int, ...] = ()
    step_model: str = "dense_rfo"
    lbfgs_history: int = 36
    lbfgs_min_active_coordinates: int = 512
    lbfgs_dense_memory_limit_mb: float = 256.0
    optimizer_checkpoint_interval: int = 10
    chart_lifecycle: bool | None = None

    max_steps: int = 50
    convergence: str = "normal"
    resume: bool = False
    core_valence_exponential: bool = False
    backtransform_continuation_step: float = 0.12
    backtransform_max_substeps: int = 32
    line_search_reductions: int = 3
    gradient_mode: str = "analytic"
    numerical_gradient_step_bohr: float = 1.0e-3
    numerical_gradient_stencil: str = "forward"
    backend_workers: int = 1
    # Zero delegates numerical-gradient concurrency to the resource estimator.
    # A positive value is an explicit upper bound, not permission to exceed the
    # machine envelope.
    fd_parallel_workers: int = 0
    backend_memory_gb: int | None = None
    backend_timeout: float | None = None
    basis_file: str = ""
    basis_manifest: str = ""
    basis_download_confirmed: bool = False
    backend_reason: str = ""
    initial_geometry_quality: str = "auto"
    canonical_qm_request: str = ""
    canonical_qm_run_sha256: str = ""
    composite_protocol_id: str = ""
    composite_protocol_sha256: str = ""
    # Layered QM/MM contract.  Atom indices are one-based at the Keymaker
    # boundary and are converted to LINK's zero-based internal convention.
    qm_region_atoms: tuple[int, ...] = ()
    qm2_region_atoms: tuple[int, ...] = ()
    mm_region_atoms: tuple[int, ...] = ()
    oniom_atom_types: tuple[str, ...] = ()
    oniom_low_backend: str = ""
    topology_bonds: tuple[tuple[int, int], ...] = ()
    electrostatic_embedding: bool = False
    link_atom_scale: float = 0.723

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "LinkOptimizationSettings":
        payload = dict(data)
        payload["extra_args"] = tuple(str(item) for item in payload.get("extra_args", ()))
        payload["coordinates"] = tuple(str(item) for item in payload.get("coordinates", ()))
        payload["fixed_atoms"] = tuple(int(item) for item in payload.get("fixed_atoms", ()))
        payload["qm_region_atoms"] = tuple(int(item) for item in payload.get("qm_region_atoms", ()))
        payload["qm2_region_atoms"] = tuple(int(item) for item in payload.get("qm2_region_atoms", ()))
        payload["mm_region_atoms"] = tuple(int(item) for item in payload.get("mm_region_atoms", ()))
        payload["oniom_atom_types"] = tuple(str(item) for item in payload.get("oniom_atom_types", ()))
        payload["oniom_low_backend"] = str(payload.get("oniom_low_backend", ""))
        payload["topology_bonds"] = tuple(tuple(int(v) for v in item) for item in payload.get("topology_bonds", ()))
        return cls(**payload)


@dataclass(frozen=True)
class PreparedLinkCalculation:
    """Exact Keymaker calculation plan awaiting one specific user decision."""

    settings: LinkOptimizationSettings
    action: Any
    launch_plan: CalculationLaunchPlan


@dataclass(frozen=True)
class OptimizationLevelValidation:
    level: str
    label: str
    available: bool
    backend: str
    method: str
    basis: str
    route: str
    basis_source: str
    basis_sha256: str
    translation: dict[str, Any]
    candidates: tuple[dict[str, Any], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidates"] = list(self.candidates)
        return payload


def optimization_settings_for_level(
    level: str,
    **overrides: Any,
) -> LinkOptimizationSettings:
    """Return the shared KEYMAKER/LINK optimization preset for L0 or L1.

    PL1 is intentionally absent: ORACLE applies it posteriorly to a completed
    L1 structure.
    """

    normalized = str(level).strip().upper()
    if normalized == "L0":
        settings = LinkOptimizationSettings(
            method="B3LYP",
            basis="6-31+G*",
            route="EmpiricalDispersion=GD3BJ",
        )
    elif normalized == "L1":
        settings = LinkOptimizationSettings(
            method=GDV_L1_METHOD,
            basis=GDV_L1_BASIS,
            route=GDV_L1_ROUTE,
        )
    else:
        raise ValueError("optimization level must be L0 or L1")
    unknown = sorted(set(overrides) - {item.name for item in fields(settings)})
    if unknown:
        raise ValueError(f"unknown LINK optimization settings: {', '.join(unknown)}")
    return replace(settings, **overrides)


def validate_optimization_level(
    level: str,
    *,
    available_backends: dict[str, bool] | None = None,
) -> OptimizationLevelValidation:
    """Validate the exact KEYMAKER level without scientific substitution."""

    normalized = str(level).strip().upper()
    settings = optimization_settings_for_level(normalized)
    if available_backends is None:
        from matrix_core import load_runtime_environment

        environment = load_runtime_environment(missing_ok=True)
        availability = {
            key: bool(
                (program := environment.program(key)) and program.enabled and program.available
            )
            for key in ("gdv", "g16")
        }
        remote_locations = {
            key: tuple(
                machine.name
                for machine in environment.remote_machines
                if machine.enabled and key in machine.engines
            )
            for key in ("gdv", "g16")
        }
    else:
        availability = {key: bool(available_backends.get(key, False)) for key in ("gdv", "g16")}
        remote_locations = {"gdv": (), "g16": ()}
    candidates = tuple(
        {
            "backend": key,
            "available_local": availability[key],
            "remote_locations": list(remote_locations[key]),
            "exact_method": True,
            "analytic_gradient": True,
            "basis_format": "gaussian94",
        }
        for key in ("gdv", "g16")
    )
    selected = next(
        (key for key in ("gdv", "g16") if availability[key] or remote_locations[key]),
        "",
    )
    basis_source = ""
    basis_sha256 = ""
    translation: dict[str, Any]
    if normalized == "L1":
        basis_path = packaged_basis_set_path(settings.basis)
        basis_source = str(basis_path)
        basis_sha256 = hashlib.sha256(basis_path.read_bytes()).hexdigest()
        translation = {
            "backend_family": "gaussian-compatible",
            "method_keyword": "revDSDPBEP86D3",
            "basis_mode": "Gen",
            "basis_resource": "matrix_qm:basis_sets/3F12red.gbs",
            "basis_sha256": basis_sha256,
            "dispersion_keyword": "D3BJ embedded in GDV keyword revDSDPBEP86D3",
            "gradient": "analytic",
        }
    else:
        translation = {
            "backend_family": "gaussian-compatible",
            "method_keyword": "B3LYP",
            "basis_keyword": "6-31+G*",
            "dispersion_keyword": "EmpiricalDispersion=GD3BJ",
            "gradient": "analytic",
        }
    available = bool(selected)
    reason = (
        f"exact {normalized} translation validated for {selected}"
        if available
        else (
            f"{normalized} requires an available GDV or Gaussian 16 backend; "
            "no method/basis substitution is permitted"
        )
    )
    return OptimizationLevelValidation(
        normalized,
        KEYMAKER_L0_LABEL if normalized == "L0" else KEYMAKER_L1_LABEL,
        available,
        selected,
        settings.method,
        settings.basis,
        settings.route,
        basis_source,
        basis_sha256,
        translation,
        candidates,
        reason,
    )


@dataclass(frozen=True)
class GeometryOptimizationState:
    project_root: str
    phase: str = "waiting_for_source"
    source_kind: str = ""
    source: str = ""
    stationary_point: str = "minimum"
    prepared_xyzin: str = ""
    optimized_xyzin: str = ""
    oracle_report: str = ""
    oracle_human_report: str = ""
    topology_snapshot: str = ""
    diagnostics_directory: str = ""
    diagnostics_manifest: str = ""
    coordinate_report: str = ""
    link_run_directory: str = ""
    link_summary: str = ""
    active_step: str = ""
    active_job_id: str = ""
    message: str = "Choose a structure file or enter a SMILES string."
    last_error: str = ""
    restart_count: int = 0
    restart_reason: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    schema: str = GEOMETRY_OPTIMIZATION_SCHEMA

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "GeometryOptimizationState":
        values: dict[str, object] = {}
        for item in fields(cls):
            if item.name in data:
                values[item.name] = data[item.name]
            elif item.default is not MISSING:
                values[item.name] = item.default
            elif item.default_factory is not MISSING:
                values[item.name] = item.default_factory()
            else:
                raise ValueError(f"geometry-optimization state lacks {item.name!r}")
        for item in fields(cls):
            if item.name not in {"settings", "restart_count"} and item.name in values:
                values[item.name] = str(values[item.name])
        if "restart_count" in values:
            values["restart_count"] = int(values["restart_count"])
        if not isinstance(values["settings"], dict):
            raise ValueError("geometry-optimization settings must be an object")
        return cls(**values)


class GeometryOptimizationWorkflow:
    """Coordinate and verify the complete local or remote LINK workflow."""

    def __init__(
        self,
        project_root: Path | str,
        *,
        runner: MatrixJobRunner | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.project = open_matrix_project(workdir=self.project_root)
        self.runner = runner or MatrixJobRunner(max_workers=1)
        self._owns_runner = runner is None
        self.state_path = self.project.workspace.state / "geometry-optimization.json"
        self.plan = read_workflow_plan(self.project.workspace)
        if self.plan.recipe_key != "geometry_optimization":
            raise ValueError("The LINK path requires the geometry_optimization recipe")
        self.state = self._read_state() if self.state_path.is_file() else self._initial_state()
        if self.active:
            attached_job_ids = {record.job_id for record in self.runner.records()}
            if self.state.active_job_id not in attached_job_ids:
                self._fail_active_step(
                    "the recorded subprocess is no longer attached; restarting from persisted artifacts"
                )
        self._write_state()

    @property
    def active(self) -> bool:
        return bool(self.state.active_job_id)

    @property
    def awaiting_confirmation(self) -> bool:
        return self.state.phase == "awaiting_link_confirmation"

    @property
    def completed(self) -> bool:
        return self.state.phase == "completed"

    @property
    def final_xyzin(self) -> Path | None:
        return Path(self.state.optimized_xyzin) if self.completed else None

    def start_file(
        self,
        source: Path | str,
        *,
        stationary_point: str = "minimum",
    ) -> JobRecord:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"structure file not found: {path}")
        return self._start_oracle(
            "file",
            self._preserve_input(path),
            stationary_point=stationary_point,
        )

    def start_smiles(
        self,
        smiles: str,
        *,
        stationary_point: str = "minimum",
    ) -> JobRecord:
        value = str(smiles).strip()
        if not value:
            raise ValueError("SMILES cannot be empty")
        return self._start_oracle(
            "smiles",
            value,
            stationary_point=stationary_point,
        )

    def prepare_resume(self) -> GeometryOptimizationState:
        """Reuse the frozen input on checkpoint resume, without reperception."""
        if self.active:
            raise RuntimeError("cannot resume while a Keymaker job is active")
        source = self._required_path(self.state.prepared_xyzin, "SMITH project")
        root = Path(self.state.link_run_directory)
        checkpoints = list(root.rglob("optimizer_checkpoint.json")) if root.is_dir() else []
        if not checkpoints:
            raise FileNotFoundError("LINK resume requires a saved optimizer checkpoint")
        contracts = [json.loads(p.read_text()) for p in root.rglob("optimizer_cache_contract.json")]
        matching = [c for c in contracts if Path(c["input_path"]).resolve() == source.resolve()]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if not matching or any(c["input_sha256"] != digest for c in matching):
            raise RuntimeError("LINK resume input differs from the checkpoint input; no reperception performed")
        if workflow_step(self.plan, "link_optimize").status in {"failed", "cancelled"}:
            self.plan = restart_workflow_step(self.plan, "link_optimize")
            write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(phase="awaiting_link_confirmation", active_step="", active_job_id="",
                        last_error="", message="Checkpoint resume prepared with unchanged ORACLE/SMITH input")
        return self.state

    def prepare_link_calculation(
        self,
        settings: LinkOptimizationSettings,
    ) -> PreparedLinkCalculation:
        """Build, but never start, the exact resource-explicit LINK request."""

        if not self.awaiting_confirmation:
            raise RuntimeError("ORACLE and SMITH must pass before LINK can be prepared")
        settings = self.prepare_qm_settings(settings)
        execution_protocol = load_backend_execution_protocol()
        try:
            from matrix_link import COMPOSITE_PROTOCOL_SELECTORS, load_composite_protocol

            execution_backend = (
                load_composite_protocol(settings.backend).backend
                if settings.backend in COMPOSITE_PROTOCOL_SELECTORS
                else (
                    "xtb"
                    if settings.backend in {
                        "matrix-gfn2",
                        "matrix_gfn2",
                        "capped_subtractive",
                    }
                    else settings.backend
                )
            )
            backend_key = canonical_backend_name(execution_backend, execution_protocol)
        except KeyError as exc:
            raise RuntimeError(
                f"backend {settings.backend!r} has no approved MATRIX execution protocol"
            ) from exc
        if settings.stationary_point != self.state.stationary_point:
            raise RuntimeError(
                "LINK stationary-point mode differs from the frozen ORACLE/SMITH contract"
            )
        protocol = calculation_protocol(
            "transition_state" if settings.stationary_point == "transition_state" else "minimum"
        )
        if settings.backend_memory_gb is None or int(settings.backend_memory_gb) <= 0:
            raise ValueError("maximum backend memory per job must be set before authorization")
        execution_contract = backend_execution_contract(backend_key, execution_protocol)
        if execution_contract.get("resource_parallelism", "threads") == "processes":
            process_count = max(1, int(settings.backend_workers))
            threads_per_process = 1
        else:
            process_count = 1
            threads_per_process = max(1, int(settings.backend_workers))
        prepared_xyzin = self._required_path(self.state.prepared_xyzin, "SMITH project")
        if settings.gradient_mode in {"numerical", "cartesian-numerical", "hybrid"}:
            from matrix_link import coordinate_model_from_xyzin

            task_regime = (
                "TRANSITION_STATE"
                if settings.stationary_point == "transition_state"
                else "MINIMUM"
            )
            coordinate_model = coordinate_model_from_xyzin(
                prepared_xyzin,
                kind=settings.coordinate_kind,
                coordinates=settings.coordinates,
                task_regime=task_regime,
                matrix_free=(
                    settings.stationary_point == "minimum"
                    and not settings.coordinates
                    and settings.coordinate_kind.strip().lower().replace("-", "_")
                    in {"sonic", "sycart", "cartesian_symmetry"}
                ),
            )
            displacement_multiplier = (
                2 if settings.numerical_gradient_stencil == "central" else 1
            )
            displacement_count = max(
                1,
                displacement_multiplier * len(coordinate_model.labels),
            )
            runtime_environment = self._runtime_environment()
            if settings.execution == "remote":
                limits = runtime_environment.remote_machine(
                    settings.remote_host,
                    engine=backend_key,
                ).limits
            else:
                limits = runtime_environment.local_limits
            estimate = estimate_concurrent_jobs(
                independent_calculations=displacement_count,
                threads_per_calculation=process_count * threads_per_process,
                memory_per_calculation_gb=float(settings.backend_memory_gb),
                assigned_threads=int(limits.processors),
                assigned_memory_gb=float(limits.memory_gb),
                assigned_job_limit=int(limits.max_concurrent_jobs),
                requested_cap=(
                    int(settings.fd_parallel_workers)
                    if int(settings.fd_parallel_workers) > 0
                    else None
                ),
            )
            limiting = ", ".join(estimate.limiting_factors)
            settings = replace(
                settings,
                fd_parallel_workers=estimate.workers,
                backend_reason=(
                    f"{settings.backend_reason} Numerical-gradient parallelism: "
                    f"{estimate.workers}/{displacement_count} energy displacements "
                    f"({limits.processors} assigned threads, {limits.memory_gb:g} GB, "
                    f"{limits.max_concurrent_jobs} jobs maximum; limited by {limiting})."
                ).strip(),
            )
        else:
            settings = replace(settings, fd_parallel_workers=1)
        action = self._link_action(settings)
        concurrent_jobs = int(settings.fd_parallel_workers)
        gateway = prepare_gateway_calculation(
            protocol=protocol.protocol_id,
            action=action,
            backend=f"LINK/{settings.backend}",
            host=(
                settings.remote_host
                if settings.execution == "remote"
                else "local"
            ),
            workdir=action.request.cwd or self.project_root,
            input_path=prepared_xyzin,
            resources=CalculationResources(
                process_count=process_count,
                threads_per_process=threads_per_process,
                memory_per_job_gb=float(settings.backend_memory_gb),
                concurrent_jobs=concurrent_jobs,
            ),
        )
        return PreparedLinkCalculation(
            settings=settings,
            action=action,
            launch_plan=gateway.launch_plan,
        )

    def authorize_link(
        self,
        prepared: PreparedLinkCalculation,
        authorization: CalculationLaunchAuthorization,
    ) -> JobRecord:
        if not self.awaiting_confirmation:
            raise RuntimeError("ORACLE and SMITH must pass before LINK can be authorized")
        from matrix_link.protocol_manifest import load_link_optimizer_protocol

        link_protocol = load_link_optimizer_protocol()
        calculation_atlas = load_calculation_protocol_atlas()
        calculation_contract = calculation_protocol(
            "transition_state"
            if prepared.settings.stationary_point == "transition_state"
            else "minimum"
        )
        settings = prepared.settings
        action = self._link_action(settings)
        if tuple(action.request.command) != tuple(prepared.action.request.command):
            raise RuntimeError("LINK command changed after the authorization plan was displayed")
        gateway = prepare_gateway_calculation(
            protocol=calculation_contract.protocol_id,
            action=action,
            backend=f"LINK/{settings.backend}",
            host=prepared.launch_plan.host,
            workdir=prepared.launch_plan.workdir,
            input_path=prepared.launch_plan.input_path,
            resources=prepared.launch_plan.resources,
        )
        if gateway.launch_plan.sha256 != prepared.launch_plan.sha256:
            raise RuntimeError("Keymaker calculation gateway changed after authorization")
        action = authorize_gateway_calculation(
            gateway,
            authorization,
            bundle_path=self.project.workspace.state / "link-calculation-authorization.json",
        )
        self._provenance().append(
            "authorization.granted",
            actor="user",
            subject_id="link_optimize",
            payload={
                "execution": settings.execution,
                "backend": settings.backend,
                "calculation_protocol": calculation_contract.protocol_id,
                "calculation_protocol_atlas_sha256": calculation_atlas.sha256,
                "method": settings.method,
                "basis": settings.basis,
                "composite_protocol_id": settings.composite_protocol_id,
                "composite_protocol_sha256": settings.composite_protocol_sha256,
                "calculation_launch_plan_sha256": prepared.launch_plan.sha256,
                "calculation_resources": prepared.launch_plan.resources.to_dict(),
                "link_optimizer_protocol": (
                    f"{link_protocol.protocol_id}@{link_protocol.manifest_version}"
                ),
                "link_optimizer_protocol_sha256": link_protocol.sha256,
            },
        )
        self.plan = confirm_workflow_step(self.plan, "link_optimize")
        write_workflow_plan(self.plan, self.project.workspace)
        if settings.resume:
            self._provenance().append(
                "job.restarted",
                actor="keymaker",
                subject_id="link_optimize",
                payload={
                    "workflow_step": "link_optimize",
                    "run_directory": str(
                        Path(self.state.link_run_directory).relative_to(self.project.workspace.root)
                    ),
                },
            )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "link_optimize", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        location = settings.remote_host if settings.execution == "remote" else "this machine"
        self._set_state(
            phase="link_running",
            active_step="link_optimize",
            active_job_id=record.job_id,
            settings=asdict(settings),
            message=f"LINK/{settings.backend} is optimizing in the background on {location}.",
        )
        return record

    def _link_action(self, settings: LinkOptimizationSettings):
        prepared = self._required_path(self.state.prepared_xyzin, "SMITH project")
        project = open_matrix_project(prepared, workdir=self.project_root)
        environment = self._runtime_environment()
        xtb_program = environment.program("xtb")
        seed_backend = "orca"
        if settings.composite_protocol_id:
            from matrix_link import load_composite_protocol

            seed_backend = str(
                load_composite_protocol(settings.backend).payload["initialization"]["backend"]
            )
        seed_local = next(
            (
                item
                for item in discover_execution_combinations(environment).combinations_for(
                    seed_backend
                )
                if item.kind in {"local", "resident"}
            ),
            None,
        )
        xtb_available = bool(xtb_program and xtb_program.enabled and xtb_program.available)
        return link_optimize_action(
            project,
            stationary_point=settings.stationary_point,
            backend=settings.backend,
            run_dir=self.state.link_run_directory,
            optimized_xyzin=self.state.optimized_xyzin,
            method=settings.method,
            basis=settings.basis,
            basis_file=settings.basis_file,
            route=settings.route,
            extra_args=settings.extra_args,
            engine_command=settings.engine_command,
            executable=settings.executable,
            force_field=settings.force_field or None,
            zaff_library=settings.zaff_library or None,
            execution=settings.execution,
            remote_host=settings.remote_host,
            remote_root=settings.remote_root,
            remote_poll_seconds=settings.remote_poll_seconds,
            charge=settings.charge,
            multiplicity=settings.multiplicity,
            electronic_state=settings.electronic_state,
            excited_states=settings.excited_states,
            state_spin=settings.state_spin,
            freeze_core=settings.freeze_core,
            coordinate_kind=settings.coordinate_kind,
            coordinates=settings.coordinates,
            variables=settings.variables or None,
            fixed_atoms=settings.fixed_atoms,
            step_model=settings.step_model,
            lbfgs_history=settings.lbfgs_history,
            lbfgs_min_active_coordinates=settings.lbfgs_min_active_coordinates,
            lbfgs_dense_memory_limit_mb=settings.lbfgs_dense_memory_limit_mb,
            optimizer_checkpoint_interval=settings.optimizer_checkpoint_interval,
            chart_lifecycle=settings.chart_lifecycle,
            max_steps=settings.max_steps,
            convergence=settings.convergence,
            resume=settings.resume,
            core_valence_exponential=settings.core_valence_exponential,
            backtransform_continuation_step=settings.backtransform_continuation_step,
            backtransform_max_substeps=settings.backtransform_max_substeps,
            line_search_reductions=settings.line_search_reductions,
            gradient_mode=settings.gradient_mode,
            numerical_gradient_step_bohr=settings.numerical_gradient_step_bohr,
            numerical_gradient_stencil=settings.numerical_gradient_stencil,
            backend_workers=settings.backend_workers,
            fd_parallel_workers=settings.fd_parallel_workers,
            backend_memory_gb=settings.backend_memory_gb,
            backend_timeout=settings.backend_timeout,
            # The frozen initialization protocol currently misreads enriched
            # XYZ atom counts for some remote GDV jobs (0 atoms versus a valid
            # Cartesian Hessian).  Use LINK's standard model Hessian here;
            # production minima are still validated by explicit QM Hessians
            # in the referee campaign's subsequent stage.
            initialization_protocol=False,
            initialization_method_class=_initialization_method_class(settings),
            initial_geometry_source_kind=(
                "smiles" if self.state.source_kind == "smiles" else "enriched_xyz"
            ),
            initial_geometry_quality=settings.initial_geometry_quality,
            xtb_available=xtb_available,
            xtb_executable=("" if xtb_program is None else str(xtb_program.executable)),
            canonical_qm_request=settings.canonical_qm_request or None,
            canonical_qm_run_sha256=settings.canonical_qm_run_sha256,
            composite_protocol_id=settings.composite_protocol_id,
            composite_protocol_sha256=settings.composite_protocol_sha256,
            initial_hessian_seed_executable=(
                str(seed_local.executable)
                if settings.execution == "local" and seed_local is not None
                else seed_backend
            ),
            qm_region_atoms=settings.qm_region_atoms,
            qm2_region_atoms=settings.qm2_region_atoms,
            mm_region_atoms=settings.mm_region_atoms,
            oniom_atom_types=settings.oniom_atom_types,
            oniom_low_backend=settings.oniom_low_backend,
            topology_bonds=settings.topology_bonds,
            electrostatic_embedding=settings.electrostatic_embedding,
            link_atom_scale=settings.link_atom_scale,
        )

    def prepare_qm_settings(
        self,
        settings: LinkOptimizationSettings,
        *,
        download_basis: bool = True,
    ) -> LinkOptimizationSettings:
        """Resolve an automatic backend and preserve the requested BSE basis.

        This method is safe to call before the costly-calculation confirmation;
        it performs only capability inspection and, when requested, one
        read-only HTTPS acquisition from Basis Set Exchange.
        """

        if settings.canonical_qm_request.strip():
            return self._prepare_canonical_qm_settings(settings)
        from matrix_link import (
            COMPOSITE_PROTOCOL_SELECTORS,
            composite_protocol_gradient_contract,
            load_composite_protocol,
            resolve_composite_protocol_selector,
        )

        backend_request = settings.backend.strip().casefold().replace("_", "-")
        method_request = settings.method.strip().casefold().replace("_", "-")
        if backend_request in COMPOSITE_PROTOCOL_SELECTORS or method_request in {
            "pcs2",
            "ppcs2",
            "jun-chs",
            "junchs",
            "jun-cheap",
            "juncheap",
            "fpa-q5/t+cv",
            "fpa-q5-t-cv",
            "fpaq5tcv",
            "fpa-haq5/hat+cv",
            "fpa-haq5-hat-cv",
            "fpahaq5hatcv",
            "l2",
            "pl2",
            "fast",
        }:
            selector = resolve_composite_protocol_selector(settings.method, settings.backend)
            protocol = load_composite_protocol(selector)
            gradient_contract = composite_protocol_gradient_contract(protocol)
            shape_overrides = {
                "coordinate_kind": settings.coordinate_kind != "sonic",
                "stationary_point": settings.stationary_point != "minimum",
                "coordinates": settings.coordinates,
                "variables": settings.variables,
                "fixed_atoms": settings.fixed_atoms,
            }
            changed_shape = [
                name for name, value in shape_overrides.items() if value
            ]
            if changed_shape:
                raise ValueError(
                    f"frozen {protocol.protocol_id} requires an unconstrained "
                    "symmetry-preserving SONIC minimum and rejects overrides: "
                    + ", ".join(changed_shape)
                )
            forbidden = {
                "route": settings.route,
                "extra_args": settings.extra_args,
                "engine_command": settings.engine_command,
                "force_field": settings.force_field,
                "zaff_library": settings.zaff_library,
                "basis_file": settings.basis_file,
                "basis_manifest": settings.basis_manifest,
                "freeze_core": settings.freeze_core,
            }
            changed = [name for name, value in forbidden.items() if value]
            requested_basis = settings.basis.strip()
            if requested_basis and requested_basis.casefold() not in {
                "def2-svp",
                str(protocol.payload["orbital_basis"]["name"]).casefold(),
            }:
                changed.append("basis")
            if changed:
                raise ValueError(
                    f"frozen {protocol.protocol_id} rejects overrides: "
                    + ", ".join(changed)
                )
            environment = self._runtime_environment()
            combinations = discover_execution_combinations(environment).combinations_for(
                protocol.backend
            )
            local = next(
                (item for item in combinations if item.kind in {"local", "resident"}),
                None,
            )
            if settings.execution == "local" and local is None:
                raise ValueError(
                    f"backend {protocol.backend} required by {protocol.protocol_id} "
                    "is not available locally"
                )
            seed_backend = str(protocol.payload["initialization"]["backend"])
            seed_combinations = discover_execution_combinations(environment).combinations_for(
                seed_backend
            )
            seed_local = next(
                (item for item in seed_combinations if item.kind in {"local", "resident"}),
                None,
            )
            if settings.execution == "local" and seed_local is None:
                raise ValueError(
                    f"backend {seed_backend} required for the frozen B3LYP/6-31G* "
                    f"initial Hessian of {protocol.protocol_id} is not available locally"
                )
            return replace(
                settings,
                backend=protocol.selector,
                method=protocol.model,
                basis=str(protocol.payload["orbital_basis"]["name"]),
                route="",
                extra_args=(),
                executable=(
                    str(local.executable)
                    if settings.execution == "local" and local is not None
                    else settings.executable
                ),
                freeze_core=False,
                core_valence_exponential=(
                    protocol.payload["core_valence"].get("type")
                    == "oracle_cv_exponential_field"
                ),
                gradient_mode=gradient_contract.mode,
                numerical_gradient_step_bohr=gradient_contract.numerical_step_bohr,
                numerical_gradient_stencil=gradient_contract.numerical_stencil,
                composite_protocol_id=protocol.protocol_id,
                composite_protocol_sha256=protocol.sha256,
                backend_reason=(
                    f"KeyMaker selected frozen {protocol.protocol_id}; "
                    f"manifest sha256={protocol.sha256}."
                ),
            )
        backend = settings.backend.strip().casefold()
        if backend in {"external", "zaff"}:
            return settings
        environment = self._runtime_environment()
        recommendation = None
        if backend == "auto":
            recommendation = recommend_qm_backend(
                environment,
                method=settings.method,
                derivative=(
                    "energy"
                    if settings.gradient_mode in {"numerical", "cartesian-numerical"}
                    else "gradient"
                ),
                derivative_policy="analytic",
            )
            self._record_qm_recommendation(recommendation)
            self._reject_unconfirmed_qm_alternative(recommendation)
            settings = replace(
                settings,
                backend=recommendation.backend,
                backend_reason=recommendation.reason,
            )
            backend = recommendation.backend
        elif not settings.backend_reason:
            if backend in {"matrix-gfn2", "matrix_gfn2"}:
                # MATRIX-GFN2 is a resident autonomous MATRIX calculator rather than an
                # external executable.  Keep the explicit Keymaker choice
                # and bypass the external QM capability recommender.
                reason = (
                    "The user selected the autonomous resident MATRIX-GFN2 "
                    "calculator; Keymaker preserved the explicit choice."
                )
            elif settings.executable.strip():
                reason = (
                    f"The user selected {backend} and supplied its executable; "
                    "Keymaker preserved the explicit choice."
                )
            else:
                recommendation = recommend_qm_backend(
                    environment,
                    method=settings.method,
                    derivative=(
                        "energy"
                        if settings.gradient_mode in {"numerical", "cartesian-numerical"}
                        else "gradient"
                    ),
                    requested_backend=backend,
                    derivative_policy="analytic",
                )
                self._record_qm_recommendation(recommendation)
                self._reject_unconfirmed_qm_alternative(recommendation)
                reason = recommendation.reason
            settings = replace(settings, backend_reason=reason)
        combinations = discover_execution_combinations(environment).combinations_for(backend)
        local = next((item for item in combinations if item.kind in {"local", "resident"}), None)
        if settings.execution == "local" and local is None:
            raise ValueError(
                f"backend {backend} is not available locally in the matrix-build profile"
            )
        if settings.execution == "local" and local is not None:
            settings = replace(settings, executable=local.executable)
        if not download_basis or not settings.basis.strip() or backend in {
            "xtb",
            "matrix-gfn2",
            "matrix_gfn2",
        }:
            return settings
        if settings.basis_file:
            basis_path = Path(settings.basis_file).expanduser().resolve()
            if not basis_path.is_file():
                raise FileNotFoundError(f"explicit basis file does not exist: {basis_path}")
            return replace(settings, basis_file=str(basis_path))
        # Gaussian and GDV provide the Karlsruhe def2 families together with
        # their matching engine ECPs as native named bases.  Preserve that
        # complete contract instead of replacing it with an orbital-only BSE
        # serialization, which can change the core/valence partition for
        # heavy elements.  An explicit user basis file still takes precedence.
        compact_basis = settings.basis.casefold().replace("-", "").replace("_", "")
        if backend in {"gdv", "g16", "gaussian"} and compact_basis.startswith("def2"):
            note = f"Native {settings.basis} basis and matching engine ECP retained."
            reason = settings.backend_reason
            if note not in reason:
                reason = f"{reason} {note}".strip()
            return replace(settings, backend_reason=reason)
        try:
            packaged_basis = packaged_basis_set_path(settings.basis)
        except ValueError:
            packaged_basis = None
        if packaged_basis is not None:
            if backend not in {"gdv", "g16", "gaussian"}:
                raise ValueError(
                    f"packaged basis {settings.basis} is Gaussian94 and the exact "
                    f"KEYMAKER translation is not validated for {backend}"
                )
            basis_directory = self.project.workspace.inputs / "basis_sets"
            basis_directory.mkdir(parents=True, exist_ok=True)
            basis_target = basis_directory / packaged_basis.name
            shutil.copy2(packaged_basis, basis_target)
            digest = hashlib.sha256(basis_target.read_bytes()).hexdigest()
            manifest = basis_target.with_suffix(basis_target.suffix + ".json")
            atomic_json_write(
                manifest,
                {
                    "schema": "matrix.keymaker.packaged_basis.v1",
                    "name": settings.basis,
                    "backend": backend,
                    "format": "gaussian94",
                    "source": "matrix_qm packaged basis registry",
                    "content_path": str(basis_target),
                    "sha256": digest,
                },
            )
            return replace(
                settings,
                basis_file=str(basis_target),
                basis_manifest=str(manifest),
                backend_reason=(
                    f"{settings.backend_reason} Exact packaged {settings.basis} "
                    f"basis verified as {digest}."
                ).strip(),
            )
        # Backends without an advertised BSE serializer keep their native named
        # basis contract.  The UI reports that distinction instead of silently
        # applying a foreign syntax.
        from matrix_qm import basis_format_for_backend

        try:
            basis_format_for_backend(backend)
        except ValueError as exc:
            return replace(
                settings,
                backend_reason=f"{settings.backend_reason} Basis handling: {exc}",
            )
        geometry = read_xyzin_geometry(
            self._required_path(self.state.prepared_xyzin, "SMITH project")
        )
        artifact = acquire_basis_set(
            BasisSetRequest(settings.basis, backend, tuple(sorted(set(geometry.atoms)))),
            self.project.workspace.inputs / "basis_sets",
            confirmed=settings.basis_download_confirmed,
        )
        return replace(
            settings,
            basis_file=artifact.content_path,
            basis_manifest=artifact.manifest_path,
        )

    def _prepare_canonical_qm_settings(
        self, settings: LinkOptimizationSettings
    ) -> LinkOptimizationSettings:
        """Resolve the shared request; KEYMAKER owns no scientific defaults."""

        from matrix_link import plan_canonical_backend_adapter
        from matrix_qm import (
            BasisSetRequest,
            CanonicalBasisSetConfirmationRequired,
            acquire_basis_set,
            canonical_qm_request_from_dict,
            resolve_canonical_qm_run,
        )

        source = Path(settings.canonical_qm_request).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"canonical QM request not found: {source}")
        request = canonical_qm_request_from_dict(json.loads(source.read_text(encoding="utf-8")))
        geometry = read_xyzin_geometry(
            self._required_path(self.state.prepared_xyzin, "SMITH project")
        )
        from matrix_chem.topology.elements import atomic_number

        geometry_numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        if geometry_numbers != request.atomic_numbers:
            raise ValueError(
                "canonical QM request atomic numbers differ from the KEYMAKER geometry"
            )
        basis_file = settings.basis_file
        try:
            resolved = resolve_canonical_qm_run(request)
        except CanonicalBasisSetConfirmationRequired as exc:
            if not settings.basis_download_confirmed:
                raise
            artifact = acquire_basis_set(
                BasisSetRequest(
                    exc.basis,
                    exc.backend,
                    tuple(sorted(set(geometry.atoms))),
                ),
                self.project.workspace.inputs / "basis_sets",
                confirmed=True,
            )
            request = replace(
                request,
                basis_available=True,
                basis_source=(
                    f"BSE:{artifact.format}:{artifact.content_path}:sha256={artifact.sha256}"
                ),
            )
            source = self.project.workspace.inputs / "canonical_qm_request.json"
            atomic_json_write(source, request.to_dict())
            basis_file = artifact.content_path
            resolved = resolve_canonical_qm_run(request)
        expected = settings.canonical_qm_run_sha256.strip()
        if expected and expected != resolved.manifest_sha256:
            raise RuntimeError(
                "canonical request changed after KEYMAKER preflight; a new authorization is required"
            )
        plan = plan_canonical_backend_adapter(
            resolved.to_dict(),
            allow_uncertified_validation=request.validation_mode,
            basis_file=basis_file or None,
            processors=settings.backend_workers,
            memory_gb=settings.backend_memory_gb,
        )
        if not plan.executable or plan.backend_spec is None:
            blockers = ", ".join(plan.blockers) or "not certified"
            raise RuntimeError(f"canonical adapter {plan.capability_id} is unavailable: {blockers}")
        selection_path = self.project.workspace.state / "canonical-qm-selection.json"
        atomic_json_write(
            selection_path,
            {
                "schema": "matrix.keymaker.canonical_qm_selection.v1",
                "request": request.to_dict(),
                "resolved_run": resolved.to_dict(),
                "adapter": plan.to_dict(),
            },
        )
        spec = plan.backend_spec
        return replace(
            settings,
            backend=plan.backend,
            method=str(resolved.payload["scientific_model"]["method"]),
            basis=str(resolved.payload["scientific_model"]["basis"]),
            route="",
            extra_args=(),
            engine_command="",
            force_field="",
            zaff_library="",
            charge=spec.charge,
            multiplicity=spec.multiplicity,
            electronic_state=spec.electronic_state,
            excited_states=spec.excited_states,
            state_spin=spec.state_spin,
            freeze_core=spec.freeze_core,
            gradient_mode=spec.gradient_mode,
            basis_file=str(basis_file),
            canonical_qm_request=str(source),
            canonical_qm_run_sha256=resolved.manifest_sha256,
            backend_reason=(
                f"Canonical {resolved.payload['scientific_model']['level_or_profile']} "
                f"resolved exactly as {plan.capability_id}; manifest "
                f"{resolved.manifest_sha256}."
            ),
        )

    def _runtime_environment(self):
        environment_path = self.project.workspace.state / "matrix-environment.json"
        if environment_path.is_file():
            from matrix_core import MatrixEnvironment

            return MatrixEnvironment.from_dict(
                json.loads(environment_path.read_text(encoding="utf-8"))
            )
        from matrix_core import load_runtime_environment

        return load_runtime_environment(missing_ok=True)

    def _record_qm_recommendation(self, recommendation) -> None:
        selection_path = self.project.workspace.state / "qm-backend-selection.json"
        selection_path.write_text(
            json.dumps(recommendation.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._provenance().append(
            "qm.resolved",
            actor="keymaker",
            subject_id="link_optimize",
            payload={
                "selection": {
                    "path": str(selection_path.relative_to(self.project.workspace.root)),
                    "schema": recommendation.schema,
                    "sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                },
                "backend": recommendation.backend,
                "method": recommendation.method,
                "requires_confirmation": recommendation.requires_confirmation,
            },
        )

    @staticmethod
    def _reject_unconfirmed_qm_alternative(recommendation) -> None:
        if not recommendation.requires_confirmation:
            return
        alternatives = "; ".join(
            f"{item.method} on {item.backend} ({item.derivative_support})"
            for item in recommendation.alternatives[:3]
        )
        raise RuntimeError(
            f"{recommendation.reason} Candidate alternatives: {alternatives}. "
            "Select one explicitly before authorizing execution."
        )

    def poll(self) -> GeometryOptimizationState:
        if not self.active:
            return self.state
        try:
            record = self.runner.record(self.state.active_job_id)
        except KeyError:
            return self._fail_active_step(
                "the recorded subprocess is no longer attached; restart this workflow step"
            )
        if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            detail = record.progress_detail.strip()
            message = f"{self.state.active_step}: {record.status.value}"
            if record.progress_total:
                message += f" ({record.progress_current}/{record.progress_total})"
            if detail:
                message += f" — {detail}"
            self._set_state(message=message)
            return self.state
        if record.status != JobStatus.COMPLETE:
            return self._fail_active_step(record.message or f"job ended as {record.status.value}")
        try:
            if self.state.active_step == "oracle_perception":
                return self._finish_oracle()
            if self.state.active_step == "smith_sonic":
                return self._finish_smith()
            if self.state.active_step == "link_optimize":
                return self._finish_link()
            if self.state.active_step == "oracle_reanalyze":
                return self._finish_reanalysis()
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            return self._fail_active_step(str(exc))
        return self._fail_active_step(f"unknown active step {self.state.active_step!r}")

    def deny_link(self, reason: str = "user declined authorization") -> None:
        if not self.awaiting_confirmation:
            raise RuntimeError("LINK authorization is not currently pending")
        self._provenance().append(
            "authorization.denied",
            actor="user",
            subject_id="link_optimize",
            payload={"reason": str(reason)},
        )

    def wait_for_idle(
        self,
        *,
        timeout: float = 300.0,
        interval: float = 0.05,
    ) -> GeometryOptimizationState:
        deadline = time.monotonic() + float(timeout)
        while self.active and time.monotonic() < deadline:
            self.poll()
            if self.active:
                time.sleep(max(float(interval), 0.01))
        if self.active:
            raise TimeoutError(f"geometry workflow did not become idle within {timeout:g} s")
        return self.state

    def recover_completed_link(self) -> GeometryOptimizationState:
        """Resume after transport failure using a complete, authorized LINK result."""

        if self.active:
            raise RuntimeError("cannot recover LINK while another workflow job is active")
        resuming_recovery = self.state.phase == "link_recovery"
        if self.state.phase not in {"failed", "link_recovery"}:
            raise RuntimeError("LINK recovery requires a failed Keymaker workflow")
        expected_status = "running" if resuming_recovery else "failed"
        if workflow_step(self.plan, "link_optimize").status != expected_status:
            raise RuntimeError("the failed workflow step is not LINK optimization")
        run_directory = Path(self.state.link_run_directory)
        delegated_authorization = self._required_path(
            run_directory / "remote-calculation-authorization.json",
            "remote LINK authorization",
        )
        authorization = self._required_path(
            self.project.workspace.state / "link-calculation-authorization.json",
            "Keymaker LINK authorization",
        )
        authorized_plan, _authorization = read_calculation_authorization_bundle(authorization)
        prepared = self._required_path(self.state.prepared_xyzin, "authorized LINK input")
        prepared_digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
        if authorized_plan.input_sha256 != prepared_digest:
            raise RuntimeError("recovered LINK input differs from its authorized launch plan")
        recovered_remote_host = str(self.state.settings.get("remote_host", ""))
        if authorized_plan.host != recovered_remote_host:
            raise RuntimeError("recovered LINK host differs from its authorized launch plan")
        link_log = self._required_path(run_directory / "link.log", "remote LINK log")
        if "converged: 1" not in link_log.read_text(encoding="utf-8").splitlines():
            raise RuntimeError("remote LINK log does not certify convergence")
        optimized = self._required_path(self.state.optimized_xyzin, "LINK optimized structure")
        summary_path = self._required_path(self.state.link_summary, "LINK optimizer summary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _validate_link_optimizer_summary(
            summary,
            expected_stationary_point=self.state.stationary_point,
            summary_path=summary_path,
        )
        digest = hashlib.sha256(optimized.read_bytes()).hexdigest()
        if not resuming_recovery:
            self.plan = restart_workflow_step(self.plan, "link_optimize")
            self.plan = start_workflow_step(
                self.plan,
                "link_optimize",
                run_id=f"recovered-{digest[:12]}",
            )
            write_workflow_plan(self.plan, self.project.workspace)
            self._set_state(
                phase="link_recovery",
                active_step="link_optimize",
                active_job_id="",
                last_error="",
                message="Recovering a completed authorized LINK result after transport failure.",
            )
        self._provenance().append(
            "job.restarted",
            actor="keymaker",
            subject_id="link_optimize",
            payload={
                "authorization": str(authorization.relative_to(self.project.workspace.root)),
                "delegated_authorization": str(
                    delegated_authorization.relative_to(self.project.workspace.root)
                ),
                "launch_plan_sha256": authorized_plan.sha256,
                "optimized_structure_sha256": digest,
                "optimizer_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            },
        )
        return self._finish_link()

    def close(self) -> None:
        if self._owns_runner:
            if self.active:
                try:
                    self.runner.cancel(self.state.active_job_id)
                except KeyError:
                    pass
            self.runner.shutdown(wait=False)

    def _start_oracle(
        self,
        source_kind: str,
        source: Path | str,
        *,
        stationary_point: str,
    ) -> JobRecord:
        if self.active:
            raise RuntimeError("a geometry workflow job is already active")
        self.plan = build_workflow_plan(
            "geometry_optimization",
            objective=self.plan.objective,
            project_id=self.plan.project_id,
            present_artifacts=(STRUCTURE_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        paths = self._output_paths()
        scientific_path = str(stationary_point).strip().casefold().replace("-", "_")
        if scientific_path not in {"minimum", "transition_state"}:
            raise ValueError("stationary point must be minimum or transition_state")
        if source_kind == "smiles":
            action = oracle_smiles_import_action(
                self.project,
                str(source),
                paths["prepared_xyzin"],
                title=self.plan.project_id,
                report=paths["oracle_report"],
                human_report=paths["oracle_human_report"],
                topology_snapshot=paths["topology_snapshot"],
                cartesian_symmetrization="apply",
                stationary_point=scientific_path,
            )
            preserved_source = str(action.request.parameters["source"])
        else:
            preserved_source = str(Path(source).resolve())
            action = oracle_import_action(
                self.project,
                preserved_source,
                paths["prepared_xyzin"],
                source_kind="auto",
                report=paths["oracle_report"],
                human_report=paths["oracle_human_report"],
                topology_snapshot=paths["topology_snapshot"],
                cartesian_symmetrization="apply",
                stationary_point=scientific_path,
            )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "oracle_perception", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        self.state = GeometryOptimizationState(
            project_root=str(self.project_root),
            phase="oracle_running",
            source_kind=source_kind,
            source=preserved_source,
            stationary_point=scientific_path,
            prepared_xyzin=str(paths["prepared_xyzin"]),
            optimized_xyzin=str(paths["optimized_xyzin"]),
            oracle_report=str(paths["oracle_report"]),
            oracle_human_report=str(paths["oracle_human_report"]),
            topology_snapshot=str(paths["topology_snapshot"]),
            diagnostics_directory=str(paths["diagnostics_directory"]),
            diagnostics_manifest=str(paths["diagnostics_manifest"]),
            coordinate_report=str(paths["coordinate_report"]),
            link_run_directory=str(paths["link_run_directory"]),
            link_summary=str(paths["link_summary"]),
            active_step="oracle_perception",
            active_job_id=record.job_id,
            message="ORACLE is perceiving the molecular state for LINK.",
            restart_count=int(self.state.restart_count),
            restart_reason=str(self.state.restart_reason),
            settings=dict(self.state.settings),
        )
        self._write_state()
        return record

    def _finish_oracle(self) -> GeometryOptimizationState:
        xyzin = self._required_path(self.state.prepared_xyzin, "ORACLE enriched structure")
        for value, label in (
            (self.state.oracle_report, "ORACLE JSON report"),
            (self.state.oracle_human_report, "ORACLE human report"),
            (self.state.topology_snapshot, "ORACLE topology snapshot"),
        ):
            self._required_path(value, label)
        project = open_matrix_project(xyzin, workdir=self.project_root)
        required = {
            "BASIC",
            "SYMMETRY",
            "TOPOLOGY",
            "SYNTHONS",
            "PRIMITIVES",
            "ORACLE_SONIC_CONTRACT",
        }
        missing = sorted(required - set(project.sections))
        snapshot = inspect_oracle(xyzin)
        if missing:
            return self._fail_active_step(f"ORACLE output lacks sections: {', '.join(missing)}")
        if snapshot.atoms < 1 or not snapshot.point_group or not snapshot.primitives:
            return self._fail_active_step("ORACLE output failed the topology/PIC gate")
        self.plan = complete_workflow_step(
            self.plan,
            "oracle_perception",
            produced_sections=project.sections,
            produced_artifacts=(ORACLE_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        action = smith_build_action(
            project,
            symmetrize=True,
            sycart=True,
            onic_orientation="SONIC",
            oracle_contract=True,
            diagnostics_directory=self.state.diagnostics_directory,
            stationary_point=self.state.stationary_point,
        )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "smith_sonic", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="smith_running",
            active_step="smith_sonic",
            active_job_id=record.job_id,
            message=f"ORACLE verified {snapshot.atoms} atoms. SMITH is constructing SONICs.",
        )
        return self.state

    def _finish_smith(self) -> GeometryOptimizationState:
        xyzin = self._required_path(self.state.prepared_xyzin, "SMITH enriched structure")
        diagnostics = self._required_path(
            self.state.diagnostics_manifest,
            "SMITH diagnostics manifest",
        )
        self._required_path(self.state.coordinate_report, "SMITH coordinate report")
        payload = json.loads(diagnostics.read_text(encoding="utf-8"))
        snapshot = inspect_smith(xyzin)
        project = open_matrix_project(xyzin, workdir=self.project_root)
        if not snapshot.ready or snapshot.rank != snapshot.target_rank:
            return self._fail_active_step(
                f"SMITH rank gate failed: rank={snapshot.rank}, target={snapshot.target_rank}"
            )
        if not {"GIC", "SYCART"}.issubset(project.sections):
            return self._fail_active_step("SMITH output lacks GIC or SYCART")
        if int(payload.get("coordinate_count", -1)) != len(snapshot.gics):
            return self._fail_active_step("SMITH diagnostics do not cover every SONIC")
        self.plan = complete_workflow_step(
            self.plan,
            "smith_sonic",
            produced_sections=project.sections,
            produced_artifacts=(SMITH_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="awaiting_link_confirmation",
            active_step="",
            active_job_id="",
            message=(
                f"SMITH verified {len(snapshot.gics)} SONICs at rank "
                f"{snapshot.rank}/{snapshot.target_rank}. Choose the E/G/H backend and "
                "authorize the potentially costly LINK optimization."
            ),
        )
        self._provenance().append(
            "authorization.requested",
            actor="keymaker",
            subject_id="link_optimize",
            payload={"reason": "potentially costly electronic-structure calculation"},
        )
        return self.state

    def _finish_link(self) -> GeometryOptimizationState:
        optimized = self._required_path(self.state.optimized_xyzin, "LINK optimized structure")
        summary_path = self._required_path(self.state.link_summary, "LINK optimizer summary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            not bool(summary.get("converged"))
            and str(summary.get("status", ""))
            == "stalled_energy_plateau_after_recovery"
        ):
            return self._restart_after_plateau(optimized, summary)
        prepared = self._required_path(self.state.prepared_xyzin, "SMITH project")
        point_group = read_molecular_symmetry(prepared).point_group
        _validate_link_optimizer_summary(
            summary,
            expected_stationary_point=self.state.stationary_point,
            expected_point_group=point_group,
            summary_path=summary_path,
        )
        self.plan = complete_workflow_step(
            self.plan,
            "link_optimize",
            produced_artifacts=(LINK_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        project = open_matrix_project(optimized, workdir=self.project_root)
        action = oracle_reanalyze_action(
            project,
            stationary_point=self.state.stationary_point,
        )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "oracle_reanalyze", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="oracle_reanalysis_running",
            active_step="oracle_reanalyze",
            active_job_id=record.job_id,
            message=(
                "LINK converged. ORACLE is rebuilding topology and symmetry at the "
                f"{self.state.stationary_point.replace('_', ' ')}."
            ),
        )
        return self.state

    def _restart_after_plateau(
        self,
        optimized: Path,
        summary: dict[str, Any],
    ) -> GeometryOptimizationState:
        """Restart the full ORACLE→SMITH→LINK cycle after a LINK plateau.

        A plateau is a geometry/topology diagnostic, not merely an optimizer
        checkpoint event.  The accepted geometry is therefore passed back to
        ORACLE, which can update fragments, bond orders, primitive families,
        symmetry and the subsequent SMITH chart before another costly LINK
        authorization is requested.
        """

        next_count = int(self.state.restart_count) + 1
        if next_count > AUTOMATIC_PLATEAU_RESTART_LIMIT:
            raise RuntimeError(
                "LINK plateau restart limit exhausted; ORACLE re-perception did not "
                "produce a converged minimum"
            )
        self._provenance().append(
            "workflow.plateau_restart_requested",
            actor="keymaker",
            subject_id="geometry_optimization",
            payload={
                "restart_count": next_count,
                "reason": "stalled_energy_plateau_after_recovery",
                "optimized_structure": str(optimized),
                "optimizer_status": str(summary.get("status", "")),
                "optimizer_steps": summary.get("optimization_steps"),
                "optimizer_energy_hartree": summary.get("final_energy_hartree"),
            },
        )
        self.state = replace(
            self.state,
            restart_count=next_count,
            restart_reason="stalled_energy_plateau_after_recovery",
        )
        return self._start_oracle(
            "file",
            optimized,
            stationary_point=self.state.stationary_point,
        )

    def _finish_reanalysis(self) -> GeometryOptimizationState:
        optimized = self._required_path(self.state.optimized_xyzin, "final optimized structure")
        project = open_matrix_project(optimized, workdir=self.project_root)
        snapshot = inspect_oracle(optimized)
        required = {
            "BASIC",
            "SYMMETRY",
            "TOPOLOGY",
            "SYNTHONS",
            "PRIMITIVES",
            "ORACLE_SONIC_CONTRACT",
        }
        missing = sorted(required - set(project.sections))
        if missing or snapshot.atoms < 1 or not snapshot.point_group:
            detail = ", ".join(missing) if missing else "failed ORACLE inspection"
            raise RuntimeError(f"final ORACLE reanalysis failed: {detail}")
        if self.state.stationary_point == "minimum":
            from matrix_chem import read_enriched_xyz, read_oracle_sonic_contract
            from matrix_chem.topology.elements import atomic_number
            from matrix_oracle.topology_domains import assess_topology_domains
            from matrix_smith import build_gic_b_matrix
            from matrix_smith.oracle_contract_consumer import write_gic_definition_from_oracle_contract

            geometry = read_enriched_xyz(optimized)
            xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
            domains = assess_topology_domains(
                tuple(atomic_number(atom) for atom in geometry.atoms),
                xyz,
                task_regime="MINIMUM",
            )
            if not domains.topology_well_defined:
                raise RuntimeError(
                    "the optimized minimum has no well-defined ORACLE topology for final SONIC analysis"
                )
            final_sonic = write_gic_definition_from_oracle_contract(
                optimized,
                symmetrize=snapshot.point_group.strip().upper() != "C1",
                sycart=False,
                orientation="SONIC",
                scientific_path="MINIMUM",
            )
            if any(gic.family == "SYCART" for gic in final_sonic.gics):
                raise RuntimeError("final minimum analysis retained SYCART coordinates")
            rows = np.asarray(build_gic_b_matrix(final_sonic, coordinates_angstrom=xyz).rows)
            singular = np.linalg.svd(rows / np.linalg.norm(rows, axis=1)[:, None], compute_uv=False)
            if len(final_sonic.gics) != final_sonic.target_rank or singular[-1] <= 1.0e-8:
                raise RuntimeError("final SONIC analysis did not reach exact vibrational rank")
            audit = {
                "schema": "matrix.keymaker.final_sonic_audit.v1",
                "source": str(optimized),
                "oracle_contract_schema": read_oracle_sonic_contract(optimized).schema,
                "topology_well_defined": True,
                "target_rank": final_sonic.target_rank,
                "sonic_count": len(final_sonic.gics),
                "sycart_count": 0,
                "normalized_wilson_b_condition_number": float(singular[0] / singular[-1]),
            }
            (self.project.workspace.reports / "final-sonic-audit.json").write_text(
                json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        self.plan = complete_workflow_step(
            self.plan,
            "oracle_reanalyze",
            produced_sections=project.sections,
            produced_artifacts=(FINAL_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        summary = json.loads(Path(self.state.link_summary).read_text(encoding="utf-8"))
        self._set_state(
            phase="completed",
            active_step="",
            active_job_id="",
            message=(
                f"LINK converged in {summary.get('optimization_steps', '?')} steps at "
                f"{summary.get('final_energy_hartree', '?')} hartree. ORACLE verified the "
                f"final {snapshot.point_group} structure."
            ),
        )
        self._provenance().append(
            "workflow.completed",
            actor="keymaker",
            subject_id=self.plan.recipe_key,
            payload={
                "final_structure": str(optimized.relative_to(self.project.workspace.root)),
                "point_group": snapshot.point_group,
            },
        )
        return self.state

    def _fail_active_step(self, error: str) -> GeometryOptimizationState:
        if self.state.active_step:
            try:
                self.plan = fail_workflow_step(self.plan, self.state.active_step, error=error)
                write_workflow_plan(self.plan, self.project.workspace)
            except ValueError:
                pass
        self._set_state(
            phase="failed",
            active_step="",
            active_job_id="",
            message=f"Workflow stopped: {error}",
            last_error=error,
        )
        self._provenance().append(
            "workflow.failed",
            actor="keymaker",
            subject_id=self.plan.recipe_key,
            payload={"error": error},
        )
        return self.state

    def _provenance(self) -> ProvenanceLedger:
        return ProvenanceLedger(self.project.workspace, project_id=self.plan.project_id)

    def _initial_state(self) -> GeometryOptimizationState:
        paths = self._output_paths()
        return GeometryOptimizationState(
            project_root=str(self.project_root),
            prepared_xyzin=str(paths["prepared_xyzin"]),
            optimized_xyzin=str(paths["optimized_xyzin"]),
            oracle_report=str(paths["oracle_report"]),
            oracle_human_report=str(paths["oracle_human_report"]),
            topology_snapshot=str(paths["topology_snapshot"]),
            diagnostics_directory=str(paths["diagnostics_directory"]),
            diagnostics_manifest=str(paths["diagnostics_manifest"]),
            coordinate_report=str(paths["coordinate_report"]),
            link_run_directory=str(paths["link_run_directory"]),
            link_summary=str(paths["link_summary"]),
        )

    def _output_paths(self) -> dict[str, Path]:
        stem = self.plan.project_id
        restart_count = int(getattr(getattr(self, "state", None), "restart_count", 0))
        suffix = (
            ""
            if restart_count <= 0
            else f"-restart-{restart_count}"
        )
        diagnostics = self.project.workspace.outputs / f"{stem}_sonic{suffix}"
        link_run = self.project.workspace.runs / f"link-optimization{suffix}"
        return {
            "prepared_xyzin": self.project.workspace.outputs / f"{stem}{suffix}.xyzin",
            "optimized_xyzin": self.project.workspace.outputs / f"{stem}{suffix}.optimized.xyzin",
            "oracle_report": self.project.workspace.reports / f"oracle-analysis{suffix}.json",
            "oracle_human_report": self.project.workspace.reports / f"oracle-analysis{suffix}.txt",
            "topology_snapshot": self.project.workspace.reports / f"oracle-topology{suffix}.json",
            "diagnostics_directory": diagnostics,
            "diagnostics_manifest": diagnostics / "sonic_diagnostics.json",
            "coordinate_report": diagnostics / "sonic_coordinates.txt",
            "link_run_directory": link_run,
            "link_summary": link_run / "optimizer_summary.json",
        }

    def _preserve_input(self, source: Path) -> Path:
        # A completed LINK stage naturally yields an enriched ``.xyzin``.
        # ORACLE must perceive the reached geometry afresh at a SYCART-to-SONIC
        # or accuracy-ladder handoff, rather than reusing the frozen source
        # topology.  Preserve that handoff as a plain XYZ molecular source so
        # it follows the same import path as every other fresh geometry.
        convert_xyzin = source.suffix.casefold() == ".xyzin"
        destination = self.project.workspace.inputs / (
            f"{source.stem}.xyz" if convert_xyzin else source.name
        )
        if destination == source:
            return source
        if destination.exists():
            index = 2
            while True:
                candidate = destination.with_name(f"{destination.stem}-{index}{destination.suffix}")
                if not candidate.exists():
                    destination = candidate
                    break
                index += 1
        if convert_xyzin:
            geometry = read_xyzin_geometry(source)
            write_xyz(
                destination,
                geometry.atoms,
                geometry.coordinates_angstrom,
                comment=(
                    f"KEYMAKER fresh ORACLE perception from {source.name}; "
                    f"{geometry.comment}"
                ).strip("; "),
                precision=16,
            )
        else:
            shutil.copy2(source, destination)
        return destination.resolve()

    def _read_state(self) -> GeometryOptimizationState:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("schema") != GEOMETRY_OPTIMIZATION_SCHEMA:
            raise ValueError("unsupported geometry-optimization state schema")
        return GeometryOptimizationState.from_dict(payload)

    def _set_state(self, **changes: object) -> None:
        self.state = replace(self.state, **changes)
        self._write_state()

    def _write_state(self) -> None:
        atomic_json_write(self.state_path, asdict(self.state))

    @staticmethod
    def _required_path(value: str, label: str) -> Path:
        path = Path(value)
        if not path.is_file():
            raise RuntimeError(f"{label} was not produced: {path}")
        return path
