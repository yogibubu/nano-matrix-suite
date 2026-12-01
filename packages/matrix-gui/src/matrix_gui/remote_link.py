"""Persistent SSH execution for a complete LINK optimization.

The local Keymaker job remains a monitor only.  The optimizer and its selected
backend run in the configured remote MATRIX checkout under ``nohup``; closing
the GUI therefore does not terminate the remote calculation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shlex
import subprocess
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
import uuid

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationLaunchError,
    authorized_parent_plan_from_environment,
    write_delegated_calculation_authorization_bundle,
)

from .atomic_io import atomic_json_write


SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]
REMOTE_LINK_SCHEMA = "matrix.link.remote_optimization.v1"
REMOTE_FETCH_ATTEMPTS = 3
REMOTE_FETCH_RETRY_SECONDS = 1.0


class RemoteLinkError(RuntimeError):
    """Raised when remote LINK submission, monitoring or retrieval fails."""


@dataclass(frozen=True)
class RemoteLinkResult:
    host: str
    job: str
    remote_root: str
    remote_job_dir: str
    local_run_dir: str
    optimized_xyzin: str
    exit_code: int
    schema: str = REMOTE_LINK_SCHEMA


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and monitor LINK on a remote MATRIX host")
    parser.add_argument("xyzin", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--optimized-xyzin", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--remote-root", default="~/matrix")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--max-wait-seconds", type=float, default=0.0)
    parser.add_argument(
        "--backend",
        required=True,
        choices=(
            "gaussian",
            "g16",
            "gdv",
            "l2-mp2-g16",
            "junchs-gdv",
            "junchs-cfour",
            "junchs-molpro",
            "l2-molpro",
            "pl2-orca",
            "pl2-mp2-orca",
            "pl2-f12-orca",
            "pl2-f12-molpro",
            "fast-molpro",
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
            "pl2f12-may-lite-molpro",
            "pfpa-lite-molpro",
            "l2fpa-lite-molpro",
            "cheap-lite-molpro",
            "fpa-q5-t-cv-molpro",
            "fpa-haq5-hat-cv-molpro",
            "sherrill-tq-dz-cv-molpro",
            "orca",
            "nwchem",
            "molpro",
            "mrcc",
            "pcs2-orca",
            "ppcs2-orca",
            "pcs2-molpro",
            "l2f12-may-molpro",
            "ppcs2-molpro",
            "pcs2-mrcc",
            "ppcs2-mrcc",
            "cfour",
            "xtb",
            "matrix-gfn2",
            "pyscf",
            "pyfock",
            "et",
            "zaff",
            "external",
        ),
    )
    parser.add_argument("--method", default="")
    parser.add_argument("--basis", default="")
    parser.add_argument("--basis-file", type=Path)
    parser.add_argument("--route", default="")
    parser.add_argument("--executable", default="")
    parser.add_argument("--backend-launcher-json", default="")
    parser.add_argument("--engine-command", default="")
    parser.add_argument("--canonical-qm-request", type=Path)
    parser.add_argument("--canonical-qm-run-sha256", default="")
    parser.add_argument("--composite-protocol-id", default="")
    parser.add_argument("--composite-protocol-sha256", default="")
    parser.add_argument("--allow-uncertified-validation", action="store_true")
    parser.add_argument("--force-field", type=Path)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--electronic-state", type=int, default=0)
    parser.add_argument("--excited-states", type=int)
    parser.add_argument("--state-spin", choices=("singlet", "triplet"), default="singlet")
    parser.add_argument("--freeze-core", action="store_true")
    parser.add_argument(
        "--coordinate-kind",
        choices=("cartesian", "sonic", "hybrid", "typed_onic"),
        default="sonic",
    )
    parser.add_argument("--coordinate", action="append", default=[])
    parser.add_argument("--variables", type=Path)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument(
        "--step-model",
        choices=("dense-rfo", "quadraticized-rfo", "lbfgs", "auto"),
        default="dense-rfo",
    )
    parser.add_argument("--lbfgs-history", type=int, default=8)
    parser.add_argument("--lbfgs-min-active-coordinates", type=int, default=512)
    parser.add_argument("--lbfgs-dense-memory-limit-mb", type=float, default=256.0)
    parser.add_argument("--optimizer-checkpoint-interval", type=int, default=10)
    parser.add_argument("--fixed-atom", type=int, action="append", default=[])
    parser.add_argument(
        "--stationary-point",
        choices=("minimum", "transition-state"),
        default="minimum",
    )
    parser.add_argument(
        "--convergence",
        choices=("normal", "tight", "geometry-seed"),
        default="normal",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--core-valence-exponential", action="store_true")
    parser.add_argument("--chart-lifecycle", action="store_true")
    parser.add_argument("--symmetry-reduction", action="store_true")
    parser.add_argument(
        "--reuse-density-projection",
        action="store_true",
        help="Reuse and project the previous electronic density between LINK points",
    )
    parser.add_argument(
        "--initial-hessian-mode",
        choices=("protocol_default", "optimizer_default", "seed", "file"),
        default="optimizer_default",
    )
    parser.add_argument(
        "--initial-hessian-model",
        choices=(
            "lindh_swart_special",
            "berny",
            "almloef",
            "hf_sto3g_fd",
            "lda_sto3g_fd",
            "gfn2_xtb",
        ),
        default="lindh_swart_special",
    )
    parser.add_argument("--initial-hessian-backend", default="")
    parser.add_argument("--initial-hessian-method", default="")
    parser.add_argument("--initial-hessian-basis", default="")
    parser.add_argument("--initial-hessian-route", default="")
    parser.add_argument("--initial-hessian-seed-executable", default="")
    parser.add_argument("--initial-hessian-engine", default="")
    parser.add_argument("--initial-hessian-file", type=Path)
    parser.add_argument(
        "--initial-hessian-kind",
        choices=("qm", "force-field"),
        default="qm",
    )
    parser.add_argument("--backtransform-continuation-step", type=float, default=0.12)
    parser.add_argument("--backtransform-max-substeps", type=int, default=32)
    parser.add_argument(
        "--backtransform-method", choices=("hybrid", "geodesic"), default="hybrid"
    )
    parser.add_argument("--line-search-reductions", type=int, default=3)
    parser.add_argument(
        "--hessian-update",
        choices=("auto", "bfgs", "bofill", "bfgs_bofill", "sella_ts_bfgs", "sr1"),
        default="auto",
    )
    parser.add_argument("--gdiis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gdiis-start", type=int, default=3)
    parser.add_argument("--gdiis-history", type=int, default=6)
    parser.add_argument(
        "--excited-state-gap-control", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--excited-state-small-gap-hartree", type=float, default=0.015)
    parser.add_argument("--excited-state-gap-recovery-factor", type=float, default=1.5)
    parser.add_argument("--excited-state-small-gap-trust-scale", type=float, default=0.5)
    parser.add_argument("--trust-radius", type=float, default=0.3)
    parser.add_argument("--max-trust-radius", type=float, default=0.3)
    parser.add_argument(
        "--gradient-mode",
        choices=("analytic", "hybrid", "numerical", "cartesian-numerical"),
        default="analytic",
    )
    parser.add_argument("--numerical-gradient-step-bohr", type=float, default=1.0e-3)
    parser.add_argument(
        "--numerical-gradient-stencil", choices=("central", "forward"), default="forward"
    )
    parser.add_argument("--backend-workers", type=int, default=1)
    parser.add_argument("--fd-parallel-workers", type=int, default=1)
    parser.add_argument("--backend-memory-gb", type=int)
    parser.add_argument("--initialization-protocol", action="store_true")
    parser.add_argument(
        "--initialization-method-class",
        choices=("low_cost", "higher_level"),
        default="higher_level",
    )
    parser.add_argument("--initial-geometry-source-kind", default="enriched_xyz")
    parser.add_argument(
        "--initial-geometry-quality",
        choices=("auto", "good", "requires_preoptimization"),
        default="auto",
    )
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--scp", default="scp")
    return parser


def run_remote_link_optimization(
    xyzin: Path | str,
    *,
    run_dir: Path | str,
    optimized_xyzin: Path | str,
    host: str,
    remote_root: str,
    backend: str,
    method: str = "",
    basis: str = "",
    basis_file: Path | str | None = None,
    route: str = "",
    executable: str = "",
    backend_launcher: Mapping[str, object] | None = None,
    engine_command: str = "",
    canonical_qm_request: Path | str | None = None,
    canonical_qm_run_sha256: str = "",
    composite_protocol_id: str = "",
    composite_protocol_sha256: str = "",
    allow_uncertified_validation: bool = False,
    force_field: Path | str | None = None,
    extra_args: Sequence[str] = (),
    charge: int = 0,
    multiplicity: int = 1,
    electronic_state: int = 0,
    excited_states: int | None = None,
    state_spin: str = "singlet",
    state_tracking: str = "apoc",
    freeze_core: bool = False,
    coordinate_kind: str = "sonic",
    coordinates: Sequence[str] = (),
    variables: Path | str | None = None,
    max_steps: int = 50,
    step_model: str = "dense_rfo",
    lbfgs_history: int = 36,
    lbfgs_min_active_coordinates: int = 512,
    lbfgs_dense_memory_limit_mb: float = 256.0,
    optimizer_checkpoint_interval: int = 10,
    fixed_atoms: Sequence[int] = (),
    stationary_point: str = "minimum",
    convergence: str = "normal",
    resume: bool = False,
    core_valence_exponential: bool = False,
    chart_lifecycle: bool = False,
    symmetry_reduction: bool = False,
    reuse_density_projection: bool = False,
    initial_hessian_mode: str = "optimizer_default",
    initial_hessian_model: str = "lindh_swart_special",
    initial_hessian_backend: str = "",
    initial_hessian_method: str = "",
    initial_hessian_basis: str = "",
    initial_hessian_route: str = "",
    initial_hessian_seed_executable: str = "",
    initial_hessian_engine: str = "",
    initial_hessian_file: Path | str | None = None,
    initial_hessian_kind: str = "qm",
    backtransform_continuation_step: float = 0.12,
    backtransform_max_substeps: int = 32,
    backtransform_method: str = "hybrid",
    line_search_reductions: int = 3,
    hessian_update: str = "auto",
    enable_gdiis: bool = True,
    gdiis_start: int = 2,
    gdiis_history: int = 6,
    excited_state_gap_control: bool = True,
    excited_state_small_gap_hartree: float = 0.015,
    excited_state_gap_recovery_factor: float = 1.5,
    excited_state_small_gap_trust_scale: float = 0.5,
    trust_radius: float = 0.2,
    max_trust_radius: float = 0.3,
    gradient_mode: str = "analytic",
    numerical_gradient_step_bohr: float = 1.0e-3,
    numerical_gradient_stencil: str = "forward",
    backend_workers: int = 1,
    fd_parallel_workers: int = 1,
    backend_memory_gb: int | None = None,
    initialization_protocol: bool = False,
    initialization_method_class: str = "higher_level",
    initial_geometry_source_kind: str = "enriched_xyz",
    initial_geometry_quality: str = "auto",
    request_sonic_hessian: bool = False,
    hessian_property_source: str = "energy",
    hessian_stretch_step_angstrom: float = 0.01,
    hessian_angular_step_radian: float = 0.01,
    hessian_parallel_workers: int | None = None,
    hessian_displacement_basis: str = "sonic",
    normal_mode_source: Path | str | None = None,
    normal_mode_step_sqrt_amu_bohr: float = 0.10,
    generate_normal_modes_first: bool = False,
    normal_mode_reference_program: str = "gdv",
    normal_mode_reference_method: str = "B3LYP",
    normal_mode_reference_basis: str = "6-31+G(d)",
    poll_seconds: float = 60.0,
    max_wait_seconds: float = 0.0,
    ssh_executable: str = "ssh",
    scp_executable: str = "scp",
    runner: SubprocessRunner = subprocess.run,
    sleeper: Callable[[float], None] = time.sleep,
) -> RemoteLinkResult:
    source = Path(xyzin).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"LINK source project not found: {source}")
    parent_plan = authorized_parent_plan_from_environment()
    if parent_plan is None:
        raise CalculationLaunchError(
            "remote LINK requires a specifically authorized Keymaker launch plan"
        )
    if parent_plan.host != str(host).strip():
        raise CalculationLaunchError(
            "remote LINK host differs from the specifically authorized host"
        )
    if Path(parent_plan.input_path).expanduser().resolve() != source:
        raise CalculationLaunchError(
            "remote LINK input differs from the specifically authorized input"
        )
    target_run = Path(run_dir).expanduser().resolve()
    target_xyzin = Path(optimized_xyzin).expanduser().resolve()
    profile_enabled = bool(os.environ.get("MATRIX_INTERFACE_PROFILE", "").strip())
    profile_path = target_run / "interface-profile.jsonl"
    profile_started = time.perf_counter()

    def profile(stage: str) -> None:
        if not profile_enabled:
            return
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        with profile_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "schema": "matrix.link.interface_profile.v1",
                        "stage": stage,
                        "elapsed_s": round(time.perf_counter() - profile_started, 6),
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    if poll_seconds <= 0.0:
        raise ValueError("remote LINK polling interval must be positive")
    if initialization_protocol and str(step_model).replace("-", "_") != "dense_rfo":
        raise ValueError(
            "limited-memory/automatic LINK steps require direct frozen-chart startup; "
            "disable the dense-Hessian initialization protocol"
        )
    remote_checkout = _resolve_remote_root(
        host,
        remote_root,
        ssh_executable=ssh_executable,
        runner=runner,
    )
    profile("remote_root_resolved")
    job = f"link-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    remote_job = f"{remote_checkout.rstrip('/')}/one-link-jobs/{job}"
    parent_bundle = str(os.environ.get(CALCULATION_AUTHORIZATION_BUNDLE_ENV, "")).strip()
    target_run.mkdir(parents=True, exist_ok=True)
    delegated_bundle = write_delegated_calculation_authorization_bundle(
        target_run / "remote-calculation-authorization.json",
        parent_bundle,
        delegated_host=host,
        delegated_input_path=f"{remote_job}/input.xyzin",
    )
    _run_checked(
        _ssh(ssh_executable, host, f"mkdir -p {shlex.quote(remote_job)}"),
        runner=runner,
        context="create remote LINK job directory",
    )
    profile("remote_job_created")
    _copy_to_remote(
        source,
        host,
        f"{remote_job}/input.xyzin",
        scp_executable=scp_executable,
        runner=runner,
    )
    profile("input_uploaded")
    remote_authorization_bundle = f"{remote_job}/calculation-authorization.json"
    _copy_to_remote(
        delegated_bundle,
        host,
        remote_authorization_bundle,
        scp_executable=scp_executable,
        runner=runner,
    )
    profile("authorization_uploaded")
    remote_canonical_request = ""
    if canonical_qm_request is not None:
        local_canonical_request = Path(canonical_qm_request).expanduser().resolve()
        if not local_canonical_request.is_file():
            raise FileNotFoundError(f"canonical QM request not found: {local_canonical_request}")
        remote_canonical_request = f"{remote_job}/canonical-qm-request.json"
        _copy_to_remote(
            local_canonical_request,
            host,
            remote_canonical_request,
            scp_executable=scp_executable,
            runner=runner,
        )
    remote_normal_mode_source = ""
    if normal_mode_source is not None:
        local_modes = Path(normal_mode_source).expanduser().resolve()
        if not local_modes.is_file():
            raise FileNotFoundError(f"normal-mode source not found: {local_modes}")
        remote_normal_mode_source = f"{remote_job}/normal-mode-source.xyzin"
        _copy_to_remote(
            local_modes,
            host,
            remote_normal_mode_source,
            scp_executable=scp_executable,
            runner=runner,
        )
    remote_force_field = ""
    if force_field is not None:
        field = Path(force_field).expanduser().resolve()
        if not field.is_file():
            raise FileNotFoundError(f"ZAFF force field not found: {field}")
        remote_force_field = f"{remote_job}/force-field.json"
        _copy_to_remote(
            field,
            host,
            remote_force_field,
            scp_executable=scp_executable,
            runner=runner,
        )
    remote_variables = ""
    if variables is not None:
        variable_path = Path(variables).expanduser().resolve()
        if not variable_path.is_file():
            raise FileNotFoundError(f"LINK active-variable file not found: {variable_path}")
        remote_variables = f"{remote_job}/variables.json"
        _copy_to_remote(
            variable_path,
            host,
            remote_variables,
            scp_executable=scp_executable,
            runner=runner,
        )
    remote_basis_dir = ""
    remote_basis_file = ""
    effective_extra_args = list(extra_args)
    if basis_file is not None:
        basis_path = Path(basis_file).expanduser().resolve()
        if not basis_path.is_file():
            raise FileNotFoundError(f"atomic basis file not found: {basis_path}")
        remote_basis_dir = f"{remote_job}/basis"
        _run_checked(
            _ssh(ssh_executable, host, f"mkdir -p {shlex.quote(remote_basis_dir)}"),
            runner=runner,
            context="create remote eT basis directory",
        )
        _copy_to_remote(
            basis_path,
            host,
            f"{remote_basis_dir}/{basis_path.name}",
            scp_executable=scp_executable,
            runner=runner,
        )
        remote_basis_file = f"{remote_basis_dir}/{basis_path.name}"
        if str(backend).strip().casefold() == "et":
            effective_extra_args.extend(("-basis", remote_basis_dir))
        profile("basis_uploaded")
    remote_initial_hessian_file = ""
    if initial_hessian_file is not None:
        hessian_path = Path(initial_hessian_file).expanduser().resolve()
        if not hessian_path.is_file():
            raise FileNotFoundError(f"initial Hessian file not found: {hessian_path}")
        remote_initial_hessian_file = f"{remote_job}/initial-hessian{hessian_path.suffix}"
        _copy_to_remote(
            hessian_path,
            host,
            remote_initial_hessian_file,
            scp_executable=scp_executable,
            runner=runner,
        )
        profile("initial_hessian_uploaded")
    optimize_command = _remote_optimize_command(
        remote_job,
        backend=backend,
        method=method,
        basis=basis,
        basis_file=remote_basis_file,
        route=route,
        executable=executable,
        backend_launcher=backend_launcher,
        engine_command=engine_command,
        canonical_qm_request=remote_canonical_request,
        canonical_qm_run_sha256=canonical_qm_run_sha256,
        composite_protocol_id=composite_protocol_id,
        composite_protocol_sha256=composite_protocol_sha256,
        allow_uncertified_validation=allow_uncertified_validation,
        force_field=remote_force_field,
        extra_args=tuple(effective_extra_args),
        charge=charge,
        multiplicity=multiplicity,
        electronic_state=electronic_state,
        excited_states=excited_states,
        state_spin=state_spin,
        state_tracking=state_tracking,
        freeze_core=freeze_core,
        coordinate_kind=coordinate_kind,
        coordinates=coordinates,
        variables=remote_variables,
        max_steps=max_steps,
        step_model=step_model,
        lbfgs_history=lbfgs_history,
        lbfgs_min_active_coordinates=lbfgs_min_active_coordinates,
        lbfgs_dense_memory_limit_mb=lbfgs_dense_memory_limit_mb,
        optimizer_checkpoint_interval=optimizer_checkpoint_interval,
        fixed_atoms=fixed_atoms,
        stationary_point=stationary_point,
        convergence=convergence,
        resume=resume,
        core_valence_exponential=core_valence_exponential,
        chart_lifecycle=chart_lifecycle,
        symmetry_reduction=symmetry_reduction,
        reuse_density_projection=reuse_density_projection,
        initial_hessian_mode=initial_hessian_mode,
        initial_hessian_model=initial_hessian_model,
        initial_hessian_backend=initial_hessian_backend,
        initial_hessian_method=initial_hessian_method,
        initial_hessian_basis=initial_hessian_basis,
        initial_hessian_route=initial_hessian_route,
        initial_hessian_seed_executable=initial_hessian_seed_executable,
        initial_hessian_engine=initial_hessian_engine,
        initial_hessian_file=remote_initial_hessian_file,
        initial_hessian_kind=initial_hessian_kind,
        backtransform_continuation_step=backtransform_continuation_step,
        backtransform_max_substeps=backtransform_max_substeps,
        backtransform_method=backtransform_method,
        line_search_reductions=line_search_reductions,
        hessian_update=hessian_update,
        enable_gdiis=enable_gdiis,
        gdiis_start=gdiis_start,
        gdiis_history=gdiis_history,
        excited_state_gap_control=excited_state_gap_control,
        excited_state_small_gap_hartree=excited_state_small_gap_hartree,
        excited_state_gap_recovery_factor=excited_state_gap_recovery_factor,
        excited_state_small_gap_trust_scale=excited_state_small_gap_trust_scale,
        trust_radius=trust_radius,
        max_trust_radius=max_trust_radius,
        gradient_mode=gradient_mode,
        numerical_gradient_step_bohr=numerical_gradient_step_bohr,
        numerical_gradient_stencil=numerical_gradient_stencil,
        backend_workers=backend_workers,
        fd_parallel_workers=fd_parallel_workers,
        backend_memory_gb=backend_memory_gb,
    )
    if initialization_protocol:
        convergence_values = {
            "normal": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
            "tight": (1.0e-8, 1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5),
            "geometry-seed": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
        }[str(convergence).strip().lower()]
        target_run.mkdir(parents=True, exist_ok=True)
        local_request = target_run / "remote-initialization-request.json"
        atomic_json_write(
            local_request,
            {
                "schema": "matrix.link.initialization_workflow_request.v1",
                "method_class": str(initialization_method_class),
                "final_engine_command": str(engine_command),
                "source_kind": str(initial_geometry_source_kind),
                "geometry_quality_override": str(initial_geometry_quality),
                "xtb_available": "auto",
                "xtb_executable": None,
                "hf_sto3g_backend": "auto",
                "coordinate_kind": str(coordinate_kind),
                "chart_lifecycle": bool(chart_lifecycle),
                "coordinates": list(coordinates),
                "variables": remote_variables or None,
                "final_backend": {
                    "name": str(backend),
                    "route": str(route),
                    "method": str(method),
                    "basis": str(basis),
                    "basis_file": remote_basis_file or None,
                    "charge": int(charge),
                    "multiplicity": int(multiplicity),
                    "executable": str(executable).strip() or None,
                    "launcher": (
                        None if backend_launcher is None else dict(backend_launcher)
                    ),
                    "extra_args": list(effective_extra_args),
                    "processors": max(1, int(backend_workers)),
                    "memory_gb": backend_memory_gb,
                    "force_field": remote_force_field or None,
                    "gradient_mode": str(gradient_mode),
                    "numerical_gradient_step_bohr": float(numerical_gradient_step_bohr),
                    "numerical_gradient_stencil": str(numerical_gradient_stencil),
                    "electronic_state": int(electronic_state),
                    "excited_states": (None if excited_states is None else int(excited_states)),
                    "state_spin": str(state_spin),
                    "freeze_core": bool(freeze_core),
                },
                "optimizer_settings": {
                    "stationary_point": str(stationary_point).replace("-", "_"),
                    "compute_final_hessian": stationary_point == "transition-state",
                    "require_exact_final_hessian": False,
                    "verify_irc": False,
                    "convergence_profile": (
                        "geometry_seed"
                        if str(convergence).strip().lower() == "geometry-seed"
                        else "stationary"
                    ),
                    "initial_hessian_model": str(initial_hessian_model),
                    "max_steps": int(max_steps),
                    "energy_tolerance": convergence_values[0],
                    "max_force_tolerance": convergence_values[1],
                    "rms_force_tolerance": convergence_values[2],
                    "max_displacement_tolerance": convergence_values[3],
                    "rms_displacement_tolerance": convergence_values[4],
                    "backtransform_continuation_step": float(backtransform_continuation_step),
                    "backtransform_max_substeps": int(backtransform_max_substeps),
                    "backtransform_method": str(backtransform_method),
                    "line_search_reductions": int(line_search_reductions),
                    "fd_parallel_workers": max(1, int(fd_parallel_workers)),
                    "include_cv_exponential_field": bool(core_valence_exponential),
                    "step_model": str(step_model).replace("-", "_"),
                    "lbfgs_history": int(lbfgs_history),
                    "lbfgs_min_active_coordinates": int(lbfgs_min_active_coordinates),
                    "lbfgs_dense_memory_limit_mb": float(lbfgs_dense_memory_limit_mb),
                    "optimizer_checkpoint_interval": int(optimizer_checkpoint_interval),
                    "fixed_atoms": [int(index) - 1 for index in fixed_atoms],
                },
            },
        )
        remote_request = f"{remote_job}/initialization-request.json"
        _copy_to_remote(
            local_request,
            host,
            remote_request,
            scp_executable=scp_executable,
            runner=runner,
        )
        optimize_command = shlex.join(
            [
                "python3",
                "-m",
                "matrix_cli",
                "link",
                "initialization-run",
                f"{remote_job}/input.xyzin",
                "--run-dir",
                f"{remote_job}/run",
                "--request",
                remote_request,
                "--optimized-xyzin",
                f"{remote_job}/optimized.xyzin",
            ]
        )
    hessian_command = (
        _remote_hessian_command(
            remote_job,
            backend=backend,
            method=method,
            basis=basis,
            basis_file=remote_basis_file,
            route=route,
            executable=executable,
            backend_launcher=backend_launcher,
            force_field=remote_force_field,
            extra_args=tuple(effective_extra_args),
            charge=charge,
            multiplicity=multiplicity,
            electronic_state=electronic_state,
            excited_states=excited_states,
            state_spin=state_spin,
            freeze_core=freeze_core,
            backend_workers=backend_workers,
            backend_memory_gb=backend_memory_gb,
            property_source=hessian_property_source,
            stretch_step_angstrom=hessian_stretch_step_angstrom,
            angular_step_radian=hessian_angular_step_radian,
            parallel_workers=(
                fd_parallel_workers
                if hessian_parallel_workers is None
                else hessian_parallel_workers
            ),
            displacement_basis=hessian_displacement_basis,
            normal_mode_step=normal_mode_step_sqrt_amu_bohr,
        )
        if request_sonic_hessian
        else ""
    )
    reference_command = ""
    if generate_normal_modes_first:
        reference_arguments = [
            "python3",
            "-m",
            "matrix_cli",
            "link",
            "hessian-run",
            f"{remote_job}/input.xyzin",
            "--run-dir",
            f"{remote_job}/run/reference-normal-modes",
            "--backend",
            normal_mode_reference_program,
            "--method",
            normal_mode_reference_method,
            "--basis",
            normal_mode_reference_basis,
            "--property-source",
            "energy",
            "--displacement-basis",
            "sonic",
            "--backend-workers",
            str(backend_workers),
            "--parallel-workers",
            str(fd_parallel_workers),
            "--charge",
            str(charge),
            "--multiplicity",
            str(multiplicity),
            "--electronic-state",
            str(electronic_state),
        ]
        if normal_mode_reference_program == backend and backend_launcher:
            reference_arguments.extend(
                (
                    "--backend-launcher-json",
                    json.dumps(dict(backend_launcher), separators=(",", ":")),
                )
            )
        reference_command = shlex.join(reference_arguments)
    combine_modes = ""
    if hessian_command and hessian_displacement_basis == "normal-modes":
        mode_source = remote_normal_mode_source or f"{remote_job}/reference-normal-modes.xyzin"
        combined = f"{remote_job}/optimized-with-reference-normal-modes.xyzin"
        combine_script = (
            "import shutil; from matrix_qm import read_normal_modes_section, write_normal_modes_section; "
            f"shutil.copy2('{remote_job}/optimized.xyzin','{combined}'); "
            f"write_normal_modes_section('{combined}', read_normal_modes_section('{mode_source}'))"
        )
        combine_modes = f"python3 -c {shlex.quote(combine_script)}"
        hessian_command = hessian_command.replace(f"{remote_job}/optimized.xyzin", combined)
    script_lines = [
        f"cd {shlex.quote(remote_checkout)}",
        f"export MATRIX_HOME={shlex.quote(remote_checkout)}",
        f"export ORACLE_HOME={shlex.quote(remote_checkout)}",
        f"export MATRIX_CONFIG_DIR={shlex.quote(remote_job + '/.matrix-config')}",
        (
            f"export {CALCULATION_AUTHORIZATION_BUNDLE_ENV}="
            f"{shlex.quote(remote_authorization_bundle)}"
        ),
        f"export OMP_NUM_THREADS={max(1, int(backend_workers))}",
        f"export MKL_NUM_THREADS={max(1, int(backend_workers))}",
        f"export OPENBLAS_NUM_THREADS={max(1, int(backend_workers))}",
        "source scripts/matrix_env.sh",
        f"matrix-set > {shlex.quote(remote_job + '/environment.log')} 2>&1",
        "set +e",
    ]
    if reference_command:
        script_lines.extend(
            (
                f"{reference_command} > {shlex.quote(remote_job + '/reference-normal-modes.log')} 2>&1",
                "reference_code=$?",
                'if test "$reference_code" -ne 0; then printf \'%s\\n\' "$reference_code" > '
                + shlex.quote(remote_job + "/exitcode")
                + "; exit 0; fi",
            )
        )
        reference_script = (
            "import json,shutil; from matrix_qm import NormalModesSection, write_normal_modes_section; "
            f"r=json.load(open('{remote_job}/run/reference-normal-modes/sonic-hessian-gf.json')); "
            f"shutil.copy2('{remote_job}/input.xyzin','{remote_job}/reference-normal-modes.xyzin'); "
            f"write_normal_modes_section('{remote_job}/reference-normal-modes.xyzin', NormalModesSection(tuple(r['frequencies_cm-1']), r['cartesian_mass_weighted_normal_modes'], source='remote lower-level reference'))"
        )
        script_lines.append(f"python3 -c {shlex.quote(reference_script)}")
    script_lines.extend(
        (
            f"{optimize_command} > {shlex.quote(remote_job + '/link.log')} 2>&1",
            "code=$?",
        )
    )
    if combine_modes:
        script_lines.insert(-1, combine_modes)
    if hessian_command:
        script_lines.extend(
            (
                'if test "$code" -eq 0; then',
                f"  {hessian_command} > {shlex.quote(remote_job + '/hessian.log')} 2>&1",
                "  code=$?",
                "fi",
            )
        )
    script_lines.extend(
        (
            f"printf '%s\\n' \"$code\" > {shlex.quote(remote_job + '/exitcode')}",
            "exit 0",
        )
    )
    script = "\n".join(script_lines)
    submit = _run_checked(
        _ssh(
            ssh_executable,
            host,
            (
                f"nohup bash -lc {shlex.quote(script)} "
                f"> {shlex.quote(remote_job + '/supervisor.log')} 2>&1 < /dev/null & "
                "printf '%s\\n' \"$!\""
            ),
        ),
        runner=runner,
        context="submit remote LINK optimization",
    )
    profile("remote_submitted")
    pid = submit.stdout.strip().splitlines()[-1].strip()
    if not pid.isdigit():
        raise RemoteLinkError(f"remote LINK submission did not return a PID: {submit.stdout!r}")
    print(f"submitted: {job}", flush=True)
    print(f"host: {host}", flush=True)
    print(f"remote_job_dir: {remote_job}", flush=True)
    started = time.monotonic()
    last_status = ""
    while True:
        if max_wait_seconds > 0.0 and time.monotonic() - started > max_wait_seconds:
            raise RemoteLinkError(
                f"monitor timeout for {job}; the remote optimization was not cancelled"
            )
        try:
            status = _remote_status(
                host,
                remote_job,
                pid,
                ssh_executable=ssh_executable,
                runner=runner,
            )
        except RemoteLinkError as exc:
            print(f"status unavailable; will retry: {exc}", flush=True)
            sleeper(poll_seconds)
            continue
        if status != last_status:
            print(f"status: {status}", flush=True)
            last_status = status
            if status == "RUNNING":
                profile("remote_process_observed_running")
        if status.startswith("FINISHED"):
            exit_code = int(status.partition(" ")[2])
            profile("remote_process_finished")
            break
        if status == "LOST":
            raise RemoteLinkError(f"remote LINK process {pid} disappeared without exit status")
        sleeper(poll_seconds)
    target_run.mkdir(parents=True, exist_ok=True)
    if exit_code != 0:
        # Preserve any backend point, generated input, and native log that
        # existed before failure.  A failed initial point often has no
        # optimizer summary, but its run directory contains the decisive
        # electronic-structure diagnostic.
        runner(
            (scp_executable, "-r", f"{host}:{remote_job}/run/.", str(target_run)),
            capture_output=True,
            text=True,
            check=False,
        )
        retrieved_logs: list[str] = []
        for name in ("link.log", "hessian.log", "environment.log", "supervisor.log"):
            completed = runner(
                (scp_executable, f"{host}:{remote_job}/{name}", str(target_run / name)),
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0:
                retrieved_logs.append(name)
        detail = (
            f"; inspect {target_run / 'link.log'}"
            if "link.log" in retrieved_logs
            else f"; remote diagnostics remain in {remote_job}"
        )
        raise RemoteLinkError(f"remote LINK optimization exited with status {exit_code}{detail}")
    _run_checked_with_retries(
        (scp_executable, "-r", f"{host}:{remote_job}/run/.", str(target_run)),
        runner=runner,
        context="fetch remote LINK run directory",
        sleeper=sleeper,
    )
    profile("run_directory_fetched")
    target_xyzin.parent.mkdir(parents=True, exist_ok=True)
    _run_checked_with_retries(
        (scp_executable, f"{host}:{remote_job}/optimized.xyzin", str(target_xyzin)),
        runner=runner,
        context="fetch remote optimized xyzin",
        sleeper=sleeper,
    )
    profile("optimized_geometry_fetched")
    log_names = ["link.log", "environment.log", "supervisor.log"]
    if request_sonic_hessian:
        log_names.append("hessian.log")
    for name in log_names:
        _run_checked_with_retries(
            (scp_executable, f"{host}:{remote_job}/{name}", str(target_run / name)),
            runner=runner,
            context=f"fetch remote {name}",
            sleeper=sleeper,
        )
    profile("logs_fetched")
    if not target_xyzin.is_file():
        raise RemoteLinkError(f"remote LINK did not produce {target_xyzin}")
    summary = target_run / "optimizer_summary.json"
    if not summary.is_file():
        # The automatic SYCART-to-SONIC controller stores the final LINK
        # summary in its terminal SONIC sub-run.  Promote that canonical
        # artifact to the run root so KeyMaker sees the same contract as a
        # direct LINK optimization.
        terminal_summary = target_run / "final_sonic" / "optimizer_summary.json"
        if terminal_summary.is_file():
            shutil.copy2(terminal_summary, summary)
        else:
            raise RemoteLinkError("remote LINK run lacks optimizer_summary.json")
    result = RemoteLinkResult(
        host=host,
        job=job,
        remote_root=remote_checkout,
        remote_job_dir=remote_job,
        local_run_dir=str(target_run),
        optimized_xyzin=str(target_xyzin),
        exit_code=exit_code,
    )
    atomic_json_write(target_run / "remote-link.json", asdict(result))
    print(f"fetched: {target_xyzin}", flush=True)
    return result


def _remote_optimize_command(remote_job: str, **options: object) -> str:
    requested_coordinate_kind = str(options["coordinate_kind"]).strip().lower()
    # KeyMaker's public ``hybrid`` route is realized by LINK's native
    # automatic SYCART-to-SONIC controller.  The remote LINK parser consumes
    # the SONIC coordinate contract plus the explicit handoff switch.
    coordinate_kind = "sonic" if requested_coordinate_kind == "hybrid" else requested_coordinate_kind
    command = [
        "python3",
        "-m",
        "matrix_cli",
        "link",
        "optimize",
        f"{remote_job}/input.xyzin",
        "--run-dir",
        f"{remote_job}/run",
        "--optimized-xyzin",
        f"{remote_job}/optimized.xyzin",
        "--coordinate-kind",
        coordinate_kind,
        "--max-steps",
        str(options["max_steps"]),
        "--step-model",
        str(options["step_model"]).replace("_", "-"),
        "--lbfgs-history",
        str(options["lbfgs_history"]),
        "--lbfgs-min-active-coordinates",
        str(options["lbfgs_min_active_coordinates"]),
        "--lbfgs-dense-memory-limit-mb",
        str(options["lbfgs_dense_memory_limit_mb"]),
        "--optimizer-checkpoint-interval",
        str(options["optimizer_checkpoint_interval"]),
        "--stationary-point",
        str(options["stationary_point"]),
        "--convergence",
        str(options["convergence"]),
        "--backtransform-continuation-step",
        str(options["backtransform_continuation_step"]),
        "--backtransform-max-substeps",
        str(options["backtransform_max_substeps"]),
        "--backtransform-method",
        str(options["backtransform_method"]),
        "--line-search-reductions",
        str(options["line_search_reductions"]),
        "--initial-hessian-model",
        str(options["initial_hessian_model"]),
        "--hessian-update",
        str(options["hessian_update"]),
        "--gdiis-start",
        str(options["gdiis_start"]),
        "--gdiis-history",
        str(options["gdiis_history"]),
        "--excited-state-small-gap-hartree",
        str(options["excited_state_small_gap_hartree"]),
        "--excited-state-gap-recovery-factor",
        str(options["excited_state_gap_recovery_factor"]),
        "--excited-state-small-gap-trust-scale",
        str(options["excited_state_small_gap_trust_scale"]),
        "--trust-radius",
        str(options["trust_radius"]),
        "--max-trust-radius",
        str(options["max_trust_radius"]),
        "--backend-workers",
        str(options["backend_workers"]),
        "--fd-parallel-workers",
        str(options["fd_parallel_workers"]),
    ]
    if not bool(options["enable_gdiis"]):
        command.append("--no-gdiis")
    if requested_coordinate_kind == "hybrid":
        command.append("--automatic-sycarts")
    if not bool(options["excited_state_gap_control"]):
        command.append("--no-excited-state-gap-control")
    if options["backend_memory_gb"] is not None:
        command.extend(("--backend-memory-gb", str(options["backend_memory_gb"])))
    if options["stationary_point"] == "transition-state":
        command.append("--compute-final-hessian")
    canonical_request = str(options.get("canonical_qm_request", "")).strip()
    if canonical_request:
        command.extend(("--canonical-qm-request", canonical_request))
        expected = str(options.get("canonical_qm_run_sha256", "")).strip()
        if expected:
            command.extend(("--canonical-qm-run-sha256", expected))
        if options.get("allow_uncertified_validation"):
            command.append("--allow-uncertified-validation")
    else:
        command.extend(
            (
                "--charge",
                str(options["charge"]),
                "--multiplicity",
                str(options["multiplicity"]),
                "--electronic-state",
                str(options["electronic_state"]),
                "--state-spin",
                str(options["state_spin"]),
                "--state-tracking",
                str(options["state_tracking"]).replace("_", "-"),
                "--gradient-mode",
                str(options["gradient_mode"]),
                "--numerical-gradient-step-bohr",
                str(options["numerical_gradient_step_bohr"]),
                "--numerical-gradient-stencil",
                str(options["numerical_gradient_stencil"]),
            )
        )
        if options["excited_states"] is not None:
            command.extend(("--excited-states", str(options["excited_states"])))
        if options["backend"] != "external":
            command.extend(("--backend", str(options["backend"])))
        composite_id = str(options.get("composite_protocol_id", "")).strip()
        composite_hash = str(options.get("composite_protocol_sha256", "")).strip()
        if composite_id or composite_hash:
            if not composite_id or not composite_hash:
                raise ValueError("remote composite protocol requires both identifier and hash")
            command.extend(
                (
                    "--composite-protocol-id",
                    composite_id,
                    "--composite-protocol-sha256",
                    composite_hash,
                )
            )
    common_options = (
        ("--basis-file", options["basis_file"]),
        ("--executable", options["executable"]),
        ("--variables", options["variables"]),
    )
    scientific_options = (
        ()
        if canonical_request or str(options.get("composite_protocol_id", "")).strip()
        else (
            ("--method", options["method"]),
            ("--basis", options["basis"]),
            ("--route", options["route"]),
            ("--engine-command", options["engine_command"]),
            ("--force-field", options["force_field"]),
        )
    )
    for option, value in (*scientific_options, *common_options):
        if str(value).strip():
            command.extend((option, str(value)))
    backend_launcher = options.get("backend_launcher")
    if isinstance(backend_launcher, Mapping) and backend_launcher:
        command.extend(
            (
                "--backend-launcher-json",
                json.dumps(dict(backend_launcher), separators=(",", ":")),
            )
        )
    if not canonical_request:
        for value in options["extra_args"]:
            command.append(f"--extra-arg={value}")
    for value in options["coordinates"]:
        command.extend(("--coordinate", str(value)))
    for value in options["fixed_atoms"]:
        command.extend(("--fixed-atom", str(value)))
    if options["resume"]:
        command.append("--resume")
    if options["freeze_core"] and not canonical_request:
        command.append("--freeze-core")
    if options["core_valence_exponential"]:
        command.append("--core-valence-exponential")
    if options["chart_lifecycle"]:
        command.append("--chart-lifecycle")
    if options["symmetry_reduction"]:
        command.append("--symmetry-reduction")
    if options["reuse_density_projection"]:
        command.append("--reuse-density-projection")
    hessian_mode = str(options["initial_hessian_mode"])
    if hessian_mode in {"protocol_default", "seed"}:
        backend = str(options["initial_hessian_backend"]).strip()
        if not backend:
            raise ValueError(f"{hessian_mode} initial Hessian requires a seed backend")
        command.extend(("--initial-hessian-seed-backend", backend))
        for flag, key in (
            ("--initial-hessian-seed-method", "initial_hessian_method"),
            ("--initial-hessian-seed-basis", "initial_hessian_basis"),
        ):
            value = str(options[key]).strip()
            if value:
                command.extend((flag, value))
        seed_route = str(options["initial_hessian_route"]).strip()
        if seed_route:
            command.append(f"--initial-hessian-seed-route={seed_route}")
        seed_executable = str(options.get("initial_hessian_seed_executable", "")).strip()
        if seed_executable:
            command.extend(("--initial-hessian-seed-executable", seed_executable))
    elif hessian_mode == "file":
        engine = str(options["initial_hessian_engine"]).strip()
        source = str(options["initial_hessian_file"]).strip()
        if not engine or not source:
            raise ValueError("file initial Hessian requires an engine and an input file")
        command.extend(
            (
                "--initial-hessian-engine",
                engine,
                "--initial-hessian-file",
                source,
                "--initial-hessian-kind",
                str(options["initial_hessian_kind"]),
            )
        )
    return shlex.join(command)


def _remote_hessian_command(remote_job: str, **options: object) -> str:
    command = [
        "python3",
        "-m",
        "matrix_cli",
        "link",
        "hessian-run",
        f"{remote_job}/optimized.xyzin",
        "--run-dir",
        f"{remote_job}/run/sonic-hessian",
        "--backend",
        str(options["backend"]),
        "--charge",
        str(options["charge"]),
        "--multiplicity",
        str(options["multiplicity"]),
        "--electronic-state",
        str(options["electronic_state"]),
        "--state-spin",
        str(options["state_spin"]),
        "--backend-workers",
        str(options["backend_workers"]),
        "--parallel-workers",
        str(options["parallel_workers"]),
        "--property-source",
        str(options["property_source"]),
        "--displacement-basis",
        str(options.get("displacement_basis", "sonic")),
        "--stretch-step-angstrom",
        str(options["stretch_step_angstrom"]),
        "--angular-step-radian",
        str(options["angular_step_radian"]),
    ]
    if options["backend_memory_gb"] is not None:
        command.extend(("--backend-memory-gb", str(options["backend_memory_gb"])))
    if options["excited_states"] is not None:
        command.extend(("--excited-states", str(options["excited_states"])))
    if str(options.get("displacement_basis", "sonic")) == "normal-modes":
        command.extend(
            ("--normal-mode-step-sqrt-amu-bohr", str(options.get("normal_mode_step", 0.10)))
        )
    for option, value in (
        ("--method", options["method"]),
        ("--basis", options["basis"]),
        ("--basis-file", options["basis_file"]),
        ("--route", options["route"]),
        ("--executable", options["executable"]),
        ("--force-field", options["force_field"]),
    ):
        if str(value).strip():
            command.extend((option, str(value)))
    backend_launcher = options.get("backend_launcher")
    if isinstance(backend_launcher, Mapping) and backend_launcher:
        command.extend(
            (
                "--backend-launcher-json",
                json.dumps(dict(backend_launcher), separators=(",", ":")),
            )
        )
    for value in options["extra_args"]:
        command.append(f"--extra-arg={value}")
    if options["freeze_core"]:
        command.append("--freeze-core")
    return shlex.join(command)


def _resolve_remote_root(
    host: str,
    remote_root: str,
    *,
    ssh_executable: str,
    runner: SubprocessRunner,
) -> str:
    root_expression = _shell_path(remote_root)
    completed = _run_checked(
        _ssh(ssh_executable, host, f"cd {root_expression} && pwd"),
        runner=runner,
        context="resolve remote MATRIX checkout",
    )
    resolved = completed.stdout.strip().splitlines()[-1].strip()
    if not resolved.startswith("/"):
        raise RemoteLinkError(f"remote MATRIX root did not resolve to an absolute path: {resolved}")
    return resolved


def _remote_status(
    host: str,
    remote_job: str,
    pid: str,
    *,
    ssh_executable: str,
    runner: SubprocessRunner,
) -> str:
    exitcode = shlex.quote(f"{remote_job}/exitcode")
    script = (
        f"if test -f {exitcode}; then printf 'FINISHED '; cat {exitcode}; "
        f"elif kill -0 {shlex.quote(pid)} 2>/dev/null; then printf 'RUNNING\\n'; "
        "else printf 'LOST\\n'; fi"
    )
    completed = _run_checked(
        _ssh(ssh_executable, host, script),
        runner=runner,
        context="inspect remote LINK status",
    )
    return completed.stdout.strip()


def _copy_to_remote(
    source: Path,
    host: str,
    destination: str,
    *,
    scp_executable: str,
    runner: SubprocessRunner,
) -> None:
    _run_checked(
        (scp_executable, str(source), f"{host}:{destination}"),
        runner=runner,
        context=f"copy {source.name} to remote LINK job",
    )


def _run_checked(
    command: Sequence[str],
    *,
    runner: SubprocessRunner,
    context: str,
) -> subprocess.CompletedProcess[str]:
    try:
        completed = runner(tuple(command), text=True, capture_output=True, check=False)
    except OSError as exc:
        raise RemoteLinkError(f"{context}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RemoteLinkError(f"{context} failed: {detail or completed.returncode}")
    return completed


def _run_checked_with_retries(
    command: Sequence[str],
    *,
    runner: SubprocessRunner,
    context: str,
    sleeper: Callable[[float], None],
    attempts: int = REMOTE_FETCH_ATTEMPTS,
    retry_seconds: float = REMOTE_FETCH_RETRY_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Retry a completed job's idempotent artifact transfer after transport errors."""

    if attempts < 1:
        raise ValueError("remote fetch attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            return _run_checked(command, runner=runner, context=context)
        except RemoteLinkError as exc:
            if attempt == attempts:
                raise
            print(
                f"{context} unavailable; retry {attempt + 1}/{attempts}: {exc}",
                flush=True,
            )
            sleeper(max(0.0, float(retry_seconds)))
    raise AssertionError("unreachable remote fetch retry state")


def _ssh(executable: str, host: str, script: str) -> tuple[str, ...]:
    return (executable, host, f"bash -lc {shlex.quote(script)}")


def _shell_path(value: str) -> str:
    text = str(value).strip()
    if text == "~":
        return '"$HOME"'
    if text.startswith("~/"):
        return f'"$HOME"/{shlex.quote(text[2:])}'
    return shlex.quote(text)


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_remote_link_optimization(
            args.xyzin,
            run_dir=args.run_dir,
            optimized_xyzin=args.optimized_xyzin,
            host=args.host,
            remote_root=args.remote_root,
            backend=args.backend,
            method=args.method,
            basis=args.basis,
            basis_file=args.basis_file,
            route=args.route,
            executable=args.executable,
            backend_launcher=(
                json.loads(args.backend_launcher_json)
                if args.backend_launcher_json.strip()
                else None
            ),
            engine_command=args.engine_command,
            canonical_qm_request=args.canonical_qm_request,
            canonical_qm_run_sha256=args.canonical_qm_run_sha256,
            composite_protocol_id=args.composite_protocol_id,
            composite_protocol_sha256=args.composite_protocol_sha256,
            allow_uncertified_validation=args.allow_uncertified_validation,
            force_field=args.force_field,
            extra_args=tuple(args.extra_arg),
            charge=args.charge,
            multiplicity=args.multiplicity,
            electronic_state=args.electronic_state,
            excited_states=args.excited_states,
            state_spin=args.state_spin,
            freeze_core=args.freeze_core,
            coordinate_kind=args.coordinate_kind,
            coordinates=tuple(args.coordinate),
            variables=args.variables,
            max_steps=args.max_steps,
            step_model=args.step_model,
            lbfgs_history=args.lbfgs_history,
            lbfgs_min_active_coordinates=args.lbfgs_min_active_coordinates,
            lbfgs_dense_memory_limit_mb=args.lbfgs_dense_memory_limit_mb,
            optimizer_checkpoint_interval=args.optimizer_checkpoint_interval,
            fixed_atoms=tuple(args.fixed_atom),
            stationary_point=args.stationary_point,
            convergence=args.convergence,
            resume=args.resume,
            core_valence_exponential=args.core_valence_exponential,
            chart_lifecycle=args.chart_lifecycle,
            symmetry_reduction=args.symmetry_reduction,
            reuse_density_projection=args.reuse_density_projection,
            initial_hessian_mode=args.initial_hessian_mode,
            initial_hessian_model=args.initial_hessian_model,
            initial_hessian_backend=args.initial_hessian_backend,
            initial_hessian_method=args.initial_hessian_method,
            initial_hessian_basis=args.initial_hessian_basis,
            initial_hessian_route=args.initial_hessian_route,
            initial_hessian_seed_executable=args.initial_hessian_seed_executable,
            initial_hessian_engine=args.initial_hessian_engine,
            initial_hessian_file=args.initial_hessian_file,
            initial_hessian_kind=args.initial_hessian_kind,
            backtransform_continuation_step=args.backtransform_continuation_step,
            backtransform_max_substeps=args.backtransform_max_substeps,
            backtransform_method=args.backtransform_method,
            line_search_reductions=args.line_search_reductions,
            hessian_update=args.hessian_update,
            enable_gdiis=args.gdiis,
            gdiis_start=args.gdiis_start,
            gdiis_history=args.gdiis_history,
            excited_state_gap_control=args.excited_state_gap_control,
            excited_state_small_gap_hartree=args.excited_state_small_gap_hartree,
            excited_state_gap_recovery_factor=args.excited_state_gap_recovery_factor,
            excited_state_small_gap_trust_scale=args.excited_state_small_gap_trust_scale,
            trust_radius=args.trust_radius,
            max_trust_radius=args.max_trust_radius,
            gradient_mode=args.gradient_mode,
            numerical_gradient_step_bohr=args.numerical_gradient_step_bohr,
            numerical_gradient_stencil=args.numerical_gradient_stencil,
            backend_workers=args.backend_workers,
            fd_parallel_workers=args.fd_parallel_workers,
            backend_memory_gb=args.backend_memory_gb,
            initialization_protocol=args.initialization_protocol,
            initialization_method_class=args.initialization_method_class,
            initial_geometry_source_kind=args.initial_geometry_source_kind,
            initial_geometry_quality=args.initial_geometry_quality,
            poll_seconds=args.poll_seconds,
            max_wait_seconds=args.max_wait_seconds,
            ssh_executable=args.ssh,
            scp_executable=args.scp,
        )
    except (OSError, RemoteLinkError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
