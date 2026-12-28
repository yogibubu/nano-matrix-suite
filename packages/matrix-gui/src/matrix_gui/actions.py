from __future__ import annotations

from dataclasses import dataclass
import re
import json
import os
from pathlib import Path
import shlex
import sys
from collections.abc import Sequence

from matrix_core.entrypoints import matrix_command
from matrix_qm import GDV_L1_BASIS, GDV_L1_ROUTE
from matrix_morpheus.msr_import import msr_geometry_policy

from .jobs import JobRequest
from .project import MatrixProjectState
from .atomic_io import atomic_json_write


GUI_JOB_DIR_TOKEN = "{gui_job_dir}"


@dataclass(frozen=True)
class ToolAction:
    """A validated GUI action ready for the shared subprocess runner."""

    label: str
    request: JobRequest
    target_xyzin: Path | None = None


def apoc_analyze_action(
    project: MatrixProjectState,
    source: Path | str,
    *,
    source_format: str = "auto",
    output: Path | str | None = None,
    grid_level: int = 4,
    charge: int | None = None,
) -> ToolAction:
    """Analyze a QM source with APOC and attach the normalized population contract."""
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"APOC source not found: {source_path}")
    if source_format not in {"auto", "gaussian", "gaussian-fchk", "orca", "molden", "pyscf-output"}:
        raise ValueError(f"unsupported APOC source format: {source_format}")
    if int(grid_level) < 1:
        raise ValueError("APOC grid level must be positive")
    command = [
        *matrix_command(),
        "apoc",
        "analyze",
        str(source_path),
        "--format",
        source_format,
        "--grid-level",
        str(int(grid_level)),
    ]
    if output is not None:
        command.extend(("--output", str(Path(output).expanduser().resolve())))
    if project.xyzin is not None:
        command.extend(("--xyzin", str(project.xyzin)))
    if charge is not None:
        command.extend(("--charge", str(int(charge))))
    return ToolAction(
        label="Analyze electronic structure with APOC",
        request=_request(
            project,
            "apoc",
            tuple(command),
            action="analyze",
            source=str(source_path),
            source_format=source_format,
            grid_level=int(grid_level),
            charge=charge,
        ),
        target_xyzin=project.xyzin,
    )


def fragments_contract_action(
    project: MatrixProjectState,
    operation: str,
    *,
    electronic_states: Sequence[str] = (),
) -> ToolAction:
    """Plan, build, annotate or add interaction centres to #FRAGMENTS."""
    xyzin = _require_xyzin(project, "FRAGMENTS contract update")
    normalized = operation.strip().lower()
    if normalized not in {"plan", "build", "centers", "set-state"}:
        raise ValueError(f"unsupported FRAGMENTS operation: {operation}")
    if normalized in {"build", "centers", "set-state"}:
        _require_sections(project, "FRAGMENTS contract update", ("TOPOLOGY", "SYNTHONS"))
    states = tuple(item.strip() for item in electronic_states if item.strip())
    if normalized == "set-state" and not states:
        raise ValueError("set-state requires at least one ID:CHARGE:MULTIPLICITY record")
    command = [*matrix_command(), "fragments", normalized, str(xyzin)]
    command.extend(states)
    return ToolAction(
        label=f"FRAGMENTS {normalized}",
        request=_request(
            project,
            "fragments",
            tuple(command),
            action=normalized,
            electronic_states=list(states),
        ),
        target_xyzin=xyzin,
    )


def fragments_assemble_action(
    project: MatrixProjectState,
    target_smiles: str,
    output: Path | str,
    *,
    fragments: Sequence[Path | str],
    workers: int = 0,
    beam_width: int = 64,
    strict_quality: bool = False,
    extract_common_subgraphs: bool = False,
) -> ToolAction:
    """Assemble a target from overlapping fragment geometries."""
    smiles = target_smiles.strip()
    if not smiles:
        raise ValueError("a target SMILES is required")
    sources = tuple(Path(item).expanduser().resolve() for item in fragments)
    if not sources:
        raise ValueError("at least one fragment geometry is required")
    missing = tuple(path for path in sources if not path.is_file())
    if missing:
        raise FileNotFoundError(f"fragment geometry not found: {missing[0]}")
    if int(workers) < 0 or int(beam_width) < 1:
        raise ValueError("workers cannot be negative and beam width must be positive")
    target = Path(output).expanduser().resolve()
    command = [
        *matrix_command(),
        "fragments",
        "assemble-overlap",
        smiles,
        str(target),
        "--beam-width",
        str(int(beam_width)),
    ]
    for source in sources:
        command.extend(("--fragment", str(source)))
    if workers:
        command.extend(("--workers", str(int(workers))))
    _flag(command, "--strict-quality", strict_quality)
    _flag(command, "--extract-common-subgraphs", extract_common_subgraphs)
    return ToolAction(
        label="Assemble overlapping molecular fragments",
        request=_request(
            project,
            "fragments",
            tuple(command),
            action="assemble-overlap",
            target_smiles=smiles,
            output=str(target),
            fragments=[str(path) for path in sources],
        ),
    )


def sentinel_cycle_action(
    project: MatrixProjectState,
    request: Path | str,
    response: Path | str,
    config: Path | str,
    *,
    state_dir: Path | str | None = None,
    calculator_id: str = "link-default",
) -> ToolAction:
    """Run one restartable LINK–SENTINEL v1 sampling cycle."""
    request_path = Path(request).expanduser().resolve()
    config_path = Path(config).expanduser().resolve()
    if not request_path.is_file():
        raise FileNotFoundError(f"SENTINEL request not found: {request_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"SENTINEL configuration not found: {config_path}")
    response_path = Path(response).expanduser().resolve()
    command = [
        *matrix_command(),
        "sentinel",
        "run",
        str(request_path),
        str(response_path),
        "--config",
        str(config_path),
        "--calculator-id",
        calculator_id.strip() or "link-default",
    ]
    if state_dir is not None:
        command.extend(("--state-dir", str(Path(state_dir).expanduser().resolve())))
    return ToolAction(
        label="Run SENTINEL sampling cycle",
        request=_request(
            project,
            "sentinel",
            tuple(command),
            action="run",
            request=str(request_path),
            response=str(response_path),
            config=str(config_path),
            calculator_id=calculator_id.strip() or "link-default",
        ),
    )


def architect_library_action(
    project: MatrixProjectState,
    operation: str,
    *,
    library: Path | str,
    force_field: Path | str | None = None,
    geometry: Path | str | None = None,
    entry_id: str = "",
    charge: int = 0,
    multiplicity: int = 1,
    priority: int = 0,
) -> ToolAction:
    """Create, populate, list or resolve the shared ZAFF library."""
    normalized = operation.strip().lower()
    if normalized not in {"create", "add", "list", "resolve"}:
        raise ValueError(f"unsupported ZAFF library operation: {operation}")
    library_path = Path(library).expanduser().resolve()
    command = [sys.executable, "-m", "matrix_architect.cli", "library", normalized]
    parameters: dict[str, object] = {
        "action": f"library-{normalized}",
        "library": str(library_path),
    }
    if normalized == "create":
        command.append(str(library_path))
    elif normalized == "add":
        if force_field is None:
            raise ValueError("adding a ZAFF library entry requires a force field")
        field_path = Path(force_field).expanduser().resolve()
        if not field_path.is_file():
            raise FileNotFoundError(f"ZAFF force field not found: {field_path}")
        command.extend((str(field_path), "--library", str(library_path)))
        if entry_id.strip():
            command.extend(("--id", entry_id.strip()))
        command.extend(("--charge", str(int(charge)), "--multiplicity", str(int(multiplicity))))
        command.extend(("--priority", str(int(priority))))
        parameters["force_field"] = str(field_path)
    elif normalized == "list":
        if not library_path.is_file():
            raise FileNotFoundError(f"ZAFF library not found: {library_path}")
        command.extend(("--library", str(library_path)))
    else:
        if geometry is None:
            raise ValueError("resolving a ZAFF library requires a molecular geometry")
        geometry_path = Path(geometry).expanduser().resolve()
        if not geometry_path.is_file():
            raise FileNotFoundError(f"geometry not found: {geometry_path}")
        if not library_path.is_file():
            raise FileNotFoundError(f"ZAFF library not found: {library_path}")
        command.extend(
            (
                str(geometry_path),
                "--library",
                str(library_path),
                "--charge",
                str(int(charge)),
                "--multiplicity",
                str(int(multiplicity)),
            )
        )
        parameters["geometry"] = str(geometry_path)
    return ToolAction(
        label=f"ZAFF library {normalized}",
        request=_request(project, "architect", tuple(command), **parameters),
    )


def hybrid_vibrations_action(
    project: MatrixProjectState,
    *,
    fchk: Path | str,
    path_pairs: Sequence[tuple[Path | str, Path | str]],
    report: Path | str,
    csv_output: Path | str | None = None,
    anharmonic_log: Path | str | None = None,
    dvr_levels: Path | str | None = None,
    gaussian_input: Path | str | None = None,
    checkpoint: str = "",
    route: str = "",
    processors: int | None = None,
    memory: str = "",
    minimum_principal_overlap: float = 0.90,
    minimum_projection_gap: float = 0.10,
    maximum_active_projection: float = 0.20,
    minimum_tangent_singular_value: float = 1.0e-6,
    maximum_mode_orthogonality_error: float = 1.0e-5,
) -> ToolAction:
    """Build the restartable TRINITY hybrid spectroscopy backend action."""
    harmonic = Path(fchk).expanduser().resolve()
    if not harmonic.is_file():
        raise FileNotFoundError(f"harmonic FCHK not found: {harmonic}")
    pairs = tuple(
        (Path(lower).expanduser().resolve(), Path(upper).expanduser().resolve())
        for lower, upper in path_pairs
    )
    if not pairs:
        raise ValueError("at least one flanking path pair is required")
    for lower, upper in pairs:
        if not lower.is_file() or not upper.is_file():
            raise FileNotFoundError(f"path pair is incomplete: {lower}, {upper}")
    target = Path(report).expanduser().resolve()
    command = [
        *matrix_command(),
        "hybrid-vibrations",
        "--fchk",
        str(harmonic),
    ]
    for lower, upper in pairs:
        command.extend(("--path-pair", str(lower), str(upper)))
    command.extend(
        (
            "--minimum-principal-overlap",
            str(float(minimum_principal_overlap)),
            "--minimum-projection-gap",
            str(float(minimum_projection_gap)),
            "--maximum-active-projection",
            str(float(maximum_active_projection)),
            "--minimum-tangent-singular-value",
            str(float(minimum_tangent_singular_value)),
            "--maximum-mode-orthogonality-error",
            str(float(maximum_mode_orthogonality_error)),
            "--report",
            str(target),
        )
    )
    optional_paths = (
        ("--anharmonic-log", anharmonic_log),
        ("--dvr-levels", dvr_levels),
        ("--csv", csv_output),
    )
    for flag, value in optional_paths:
        if value is not None:
            resolved = Path(value).expanduser().resolve()
            if flag != "--csv" and not resolved.is_file():
                raise FileNotFoundError(f"hybrid input not found: {resolved}")
            command.extend((flag, str(resolved)))
    if gaussian_input is not None:
        if not checkpoint or not route:
            raise ValueError("Gaussian preparation requires checkpoint and route")
        command.extend(
            (
                "--gaussian-input",
                str(Path(gaussian_input).expanduser().resolve()),
                "--checkpoint",
                checkpoint,
                "--route",
                route,
            )
        )
        if processors is not None:
            command.extend(("--processors", str(int(processors))))
        if memory:
            command.extend(("--memory", memory))
    return ToolAction(
        label="Run hybrid DVR/GVPT2 spectroscopy",
        request=_request(
            project,
            "vpt2_vci",
            tuple(command),
            action="hybrid-vibrations",
            fchk=str(harmonic),
            path_pairs=[[str(lower), str(upper)] for lower, upper in pairs],
            report=str(target),
        ),
    )


def architect_build_action(
    project: MatrixProjectState,
    output: Path | str,
    *,
    coupling_policy: str = "hybrid",
    workers: int = 0,
    subtract_electrostatic: bool = True,
    subtract_uff_vdw: bool = True,
    allow_inexact_equilibrium: bool = False,
    protected_mixing_threshold: float = 1.0,
    protected_second_order_threshold: float = 0.10,
    protected_gap_floor: float = 0.10,
    apoc_source: Path | str | None = None,
    apoc_format: str = "auto",
    apoc_grid_level: int = 4,
    nonbonded_cutoff: float = 12.0,
    fmm_precision: float = 1.0e-10,
    fmm_minimum_atoms: int = 256,
    electrostatic_width_scale: float = 1.0,
) -> ToolAction:
    """Compile a ZAFF force field from the open ORACLE/SMITH project."""
    xyzin = _require_xyzin(project, "ARCHITECT ZAFF build")
    _require_sections(
        project,
        "ARCHITECT ZAFF build",
        ("PRIMITIVES", "SYNTHONS", "CARTESIAN_HESSIAN"),
    )
    policy = str(coupling_policy).strip().lower()
    if policy not in {"hybrid", "exact", "refitted"}:
        raise ValueError("ARCHITECT coupling policy must be hybrid, exact or refitted")
    if int(workers) < 0:
        raise ValueError("ARCHITECT worker count cannot be negative")
    thresholds = (
        float(protected_mixing_threshold),
        float(protected_second_order_threshold),
        float(protected_gap_floor),
    )
    if any(value <= 0.0 for value in thresholds):
        raise ValueError("ARCHITECT protection thresholds must be positive")
    if apoc_format not in {"auto", "gaussian", "gaussian-fchk", "orca", "molden", "pyscf-output"}:
        raise ValueError(f"unsupported APOC source format: {apoc_format}")
    if (
        int(apoc_grid_level) < 1
        or float(nonbonded_cutoff) <= 0.0
        or float(fmm_precision) <= 0.0
        or int(fmm_minimum_atoms) < 1
        or float(electrostatic_width_scale) <= 0.0
    ):
        raise ValueError("ARCHITECT APOC, non-bonded and FMM controls must be positive")
    target = Path(output).expanduser().resolve()
    command = [
        sys.executable,
        "-m",
        "matrix_architect.cli",
        "build",
        str(xyzin),
        "--output",
        str(target),
        "--workers",
        str(int(workers)),
        "--coupling-policy",
        policy,
        "--protected-mixing-threshold",
        str(thresholds[0]),
        "--protected-second-order-threshold",
        str(thresholds[1]),
        "--protected-gap-floor",
        str(thresholds[2]),
        "--nonbonded-cutoff",
        str(float(nonbonded_cutoff)),
        "--fmm-precision",
        str(float(fmm_precision)),
        "--fmm-minimum-atoms",
        str(int(fmm_minimum_atoms)),
        "--electrostatic-width-scale",
        str(float(electrostatic_width_scale)),
    ]
    apoc_path = None
    if apoc_source is not None:
        apoc_path = Path(apoc_source).expanduser().resolve()
        if not apoc_path.is_file():
            raise FileNotFoundError(f"ARCHITECT APOC source not found: {apoc_path}")
        command.extend(
            (
                "--apoc-source",
                str(apoc_path),
                "--apoc-format",
                apoc_format,
                "--apoc-grid-level",
                str(int(apoc_grid_level)),
            )
        )
    _flag(command, "--no-electrostatic", not subtract_electrostatic)
    _flag(command, "--no-uff-vdw", not subtract_uff_vdw)
    _flag(command, "--allow-inexact-equilibrium", allow_inexact_equilibrium)
    return ToolAction(
        label="Build ARCHITECT/ZAFF force field",
        request=_request(
            project,
            "architect",
            tuple(command),
            action="build-zaff",
            output=str(target),
            coupling_policy=policy,
            workers=int(workers),
            subtract_electrostatic=bool(subtract_electrostatic),
            subtract_uff_vdw=bool(subtract_uff_vdw),
            allow_inexact_equilibrium=bool(allow_inexact_equilibrium),
            protected_mixing_threshold=thresholds[0],
            protected_second_order_threshold=thresholds[1],
            protected_gap_floor=thresholds[2],
            apoc_source=str(apoc_path) if apoc_path is not None else "",
            apoc_format=apoc_format,
            apoc_grid_level=int(apoc_grid_level),
            nonbonded_cutoff=float(nonbonded_cutoff),
            fmm_precision=float(fmm_precision),
            fmm_minimum_atoms=int(fmm_minimum_atoms),
            electrostatic_width_scale=float(electrostatic_width_scale),
        ),
    )


def architect_surface_fit_action(
    project: MatrixProjectState,
    problem: Path | str,
    output: Path | str,
    *,
    property_surface: bool = False,
) -> ToolAction:
    """Fit an energy/residual or multi-component property surface."""
    source = Path(problem).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"ARCHITECT surface problem not found: {source}")
    target = Path(output).expanduser().resolve()
    command_name = "fit-property-surface" if property_surface else "fit-surface"
    command = (
        sys.executable,
        "-m",
        "matrix_architect.cli",
        command_name,
        str(source),
        "--output",
        str(target),
    )
    return ToolAction(
        label=(
            "Fit ARCHITECT property surface"
            if property_surface
            else "Fit ARCHITECT energy/residual surface"
        ),
        request=_request(
            project,
            "architect",
            command,
            action=command_name,
            problem=str(source),
            output=str(target),
            property_surface=bool(property_surface),
        ),
    )


def architect_inspect_action(
    project: MatrixProjectState,
    force_field: Path | str,
) -> ToolAction:
    """Validate and summarize a serialized ZAFF force field in the job log."""
    source = Path(force_field).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"ZAFF force field not found: {source}")
    command = (
        sys.executable,
        "-m",
        "matrix_architect.cli",
        "inspect",
        str(source),
        "--json",
    )
    return ToolAction(
        label="Inspect ARCHITECT/ZAFF force field",
        request=_request(
            project,
            "architect",
            command,
            action="inspect-zaff",
            force_field=str(source),
        ),
    )


def oracle_import_action(
    project: MatrixProjectState,
    source: Path | str,
    output: Path | str,
    *,
    source_kind: str = "auto",
    report: Path | str | None = None,
    human_report: Path | str | None = None,
    topology_snapshot: Path | str | None = None,
    symmetry_distance: float = 1.0e-3,
    symmetry_inertia: float = 1.0e-3,
    max_rotation_order: int = 6,
    cartesian_symmetrization: str = "inspect",
    stationary_point: str = "minimum",
    population_method: str = "auto",
    population_basis: str | None = None,
    population_density_solver: str | None = None,
    population_temperature: float | None = None,
    population_solvent: str | None = None,
    population_spin_profile: str | Path | None = None,
    population_stability: bool = False,
    population_follow_instability: bool = False,
    population_recover_scf: bool = False,
    population_checkpoint_directory: Path | None = None,
    charge: int | None = None,
    multiplicity: int | None = None,
) -> ToolAction:
    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"ORACLE source not found: {source_path}")
    if output_path == source_path:
        raise ValueError("ORACLE output must differ from the source file")
    scientific_path = str(stationary_point).strip().casefold().replace("_", "-")
    if scientific_path not in {"minimum", "transition-state"}:
        raise ValueError("ORACLE stationary point must be minimum or transition-state")
    command = [
        sys.executable,
        "-m",
        "matrix_oracle.cli",
        "analyze",
        str(source_path),
        "-o",
        str(output_path),
        "--source-kind",
        str(source_kind),
        "--symmetry-distance",
        str(float(symmetry_distance)),
        "--symmetry-inertia",
        str(float(symmetry_inertia)),
        "--max-rotation-order",
        str(int(max_rotation_order)),
        "--cartesian-symmetrization",
        str(cartesian_symmetrization),
        "--freeze-onic-contract",
        "--stationary-point",
        scientific_path,
    ]
    command.extend(("--population-method", population_method))
    if population_stability:
        command.append("--population-stability")
    if population_follow_instability:
        command.append("--population-follow-instability")
    if population_recover_scf:
        command.append("--population-recover-scf")
    for flag, value in (("--population-basis", population_basis),
                        ("--charge", charge), ("--multiplicity", multiplicity),
                        ("--population-density-solver", population_density_solver),
                        ("--population-temperature", population_temperature),
                        ("--population-solvent", population_solvent),
                        ("--population-checkpoint-directory", population_checkpoint_directory),
                        ("--population-spin-profile", population_spin_profile)):
        if value is not None:
            command.extend((flag, str(value)))
    report_path = Path(report).expanduser().resolve() if report is not None else None
    human_report_path = (
        Path(human_report).expanduser().resolve() if human_report is not None else None
    )
    snapshot_path = (
        Path(topology_snapshot).expanduser().resolve() if topology_snapshot is not None else None
    )
    for option, path in (
        ("--report", report_path),
        ("--human-report", human_report_path),
        ("--snapshot", snapshot_path),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            command.extend((option, str(path)))
    return ToolAction(
        label="Import and perceive molecule",
        request=_request(
            project,
            "oracle",
            tuple(command),
            action="import-perceive",
            source=str(source_path),
            source_kind=source_kind,
            report=str(report_path or ""),
            human_report=str(human_report_path or ""),
            topology_snapshot=str(snapshot_path or ""),
            freeze_onic_contract=True,
            stationary_point=scientific_path,
        ),
        target_xyzin=output_path,
    )


def oracle_smiles_import_action(
    project: MatrixProjectState,
    smiles: str,
    output: Path | str,
    *,
    title: str = "Molecule generated from SMILES",
    report: Path | str | None = None,
    human_report: Path | str | None = None,
    topology_snapshot: Path | str | None = None,
    symmetry_distance: float = 5.0e-2,
    symmetry_inertia: float = 1.0e-3,
    max_rotation_order: int = 6,
    cartesian_symmetrization: str = "inspect",
    stationary_point: str = "minimum",
    population_method: str = "auto",
    population_basis: str | None = None,
    population_density_solver: str | None = None,
    population_temperature: float | None = None,
    population_solvent: str | None = None,
    population_spin_profile: str | Path | None = None,
    population_stability: bool = False,
    population_follow_instability: bool = False,
    population_recover_scf: bool = False,
    population_checkpoint_directory: Path | None = None,
    charge: int | None = None,
    multiplicity: int | None = None,
) -> ToolAction:
    """Materialize a SMILES source and build the normal ORACLE import job."""
    value = str(smiles).strip()
    if not value:
        raise ValueError("ORACLE SMILES input cannot be empty")
    source_dir = project.workspace.root / "inputs"
    source_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(output).expanduser().resolve()
    source_path = source_dir / f"{output_path.stem}.smi"
    source_path.write_text(f"{value} {title.strip() or output_path.stem}\n", encoding="utf-8")
    return oracle_import_action(
        project,
        source_path,
        output_path,
        source_kind="smiles",
        report=report,
        human_report=human_report,
        topology_snapshot=topology_snapshot,
        symmetry_distance=symmetry_distance,
        symmetry_inertia=symmetry_inertia,
        max_rotation_order=max_rotation_order,
        cartesian_symmetrization=cartesian_symmetrization,
        stationary_point=stationary_point,
        population_method=population_method, population_basis=population_basis,
        population_density_solver=population_density_solver,
        population_temperature=population_temperature, population_solvent=population_solvent,
        population_spin_profile=population_spin_profile,
        population_stability=population_stability,
        population_follow_instability=population_follow_instability,
        population_recover_scf=population_recover_scf,
        population_checkpoint_directory=population_checkpoint_directory,
        charge=charge, multiplicity=multiplicity,
    )


def oracle_reanalyze_action(
    project: MatrixProjectState,
    geometry_source: Path | str | None = None,
    *,
    symmetry_distance: float = 1.0e-3,
    symmetry_inertia: float = 1.0e-3,
    max_rotation_order: int = 6,
    stationary_point: str = "minimum",
    population_method: str = "auto",
    population_basis: str | None = None,
    population_density_solver: str | None = None,
    population_temperature: float | None = None,
    population_solvent: str | None = None,
    population_spin_profile: str | Path | None = None,
    population_stability: bool = False,
    population_follow_instability: bool = False,
    population_recover_scf: bool = False,
    population_checkpoint_directory: Path | None = None,
    charge: int | None = None,
    multiplicity: int | None = None,
) -> ToolAction:
    """Reimport Cartesian coordinates and rebuild the complete ORACLE state."""
    xyzin = _require_xyzin(project, "ORACLE topology reanalysis")
    if charge is None or multiplicity is None:
        from matrix_chem import read_geometry_with_kind

        saved_state = read_geometry_with_kind(xyzin, "enriched_xyz")
        charge = saved_state.charge if charge is None else charge
        multiplicity = saved_state.multiplicity if multiplicity is None else multiplicity

    if geometry_source is None:
        from .molecule_viewer import clean_xyz_for_avogadro

        source = project.workspace.root / "inputs" / f"{xyzin.stem}.reanalyze.xyz"
        clean_xyz_for_avogadro(xyzin, source)
    else:
        source = Path(geometry_source).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"optimized Avogadro geometry not found: {source}")
    action = oracle_import_action(
        project,
        source,
        xyzin,
        source_kind="xyz",
        symmetry_distance=symmetry_distance,
        symmetry_inertia=symmetry_inertia,
        max_rotation_order=max_rotation_order,
        stationary_point=stationary_point,
        population_method=population_method, population_basis=population_basis,
        population_density_solver=population_density_solver,
        population_temperature=population_temperature, population_solvent=population_solvent,
        population_spin_profile=population_spin_profile,
        population_stability=population_stability,
        population_follow_instability=population_follow_instability,
        population_recover_scf=population_recover_scf,
        population_checkpoint_directory=population_checkpoint_directory,
        charge=charge, multiplicity=multiplicity,
    )
    return ToolAction(
        label="Save geometry and rebuild ORACLE topology",
        request=action.request,
        target_xyzin=xyzin,
    )


def oracle_validate_action(project: MatrixProjectState) -> ToolAction:
    xyzin = _require_xyzin(project, "ORACLE validation")
    return ToolAction(
        label="Validate ORACLE state",
        request=_request(
            project,
            "oracle",
            (*matrix_command(), "validate", str(xyzin)),
            action="validate",
        ),
        target_xyzin=xyzin,
    )


def oracle_complete_report_action(
    project: MatrixProjectState, output: Path | str | None = None
) -> ToolAction:
    """Write the complete, frozen ORACLE state in human and JSON forms."""
    xyzin = _require_xyzin(project, "complete ORACLE report")
    target = (
        Path(output).expanduser().resolve()
        if output is not None
        else project.workspace.reports / f"{xyzin.stem}.oracle.txt"
    )
    json_target = target.with_suffix(".json")
    return ToolAction(
        label="Write complete ORACLE report",
        request=_request(
            project,
            "oracle",
            (
                *matrix_command(),
                "oracle",
                "report",
                str(xyzin),
                "--human-output",
                str(target),
                "--json-output",
                str(json_target),
            ),
            action="complete-report",
            output=str(target),
            json_output=str(json_target),
        ),
    )


def oracle_topology_report_action(
    project: MatrixProjectState, output: Path | str | None = None
) -> ToolAction:
    """Deprecated GUI alias for the complete ORACLE report."""
    return oracle_complete_report_action(project, output)


def oracle_refine_l1_action(
    project: MatrixProjectState,
    output: Path | str,
    *,
    include_core_valence: bool = True,
    include_conjugation: bool = True,
    include_hydrogen_bonds: bool = True,
    cv_weight_threshold: float = 0.9,
    tolerance: float = 1.0e-8,
    max_iterations: int = 50,
) -> ToolAction:
    """Build an ORACLE primitive-space structural-improvement job.

    ``refine-l1`` remains the stable CLI spelling for the current calibrated
    L1-to-PL1 model; it does not narrow the scientific scope of ORACLE.
    """
    xyzin = _require_xyzin(project, "ORACLE structural improvement")
    _require_sections(project, "ORACLE structural improvement", ("PRIMITIVES", "SYNTHONS"))
    target = Path(output).expanduser().resolve()
    if target == xyzin:
        raise ValueError("ORACLE PL1 output must differ from the L1 input")
    if not 0.0 <= float(cv_weight_threshold) <= 1.0:
        raise ValueError("CV locality threshold must lie between zero and one")
    if float(tolerance) <= 0.0 or int(max_iterations) <= 0:
        raise ValueError("ORACLE refinement tolerance and iteration limit must be positive")
    command = [
        *matrix_command(),
        "oracle",
        "refine-l1",
        str(xyzin),
        "-o",
        str(target),
        "--cv-weight-threshold",
        str(float(cv_weight_threshold)),
        "--tolerance",
        str(float(tolerance)),
        "--max-iterations",
        str(int(max_iterations)),
    ]
    _flag(command, "--no-core-valence", not include_core_valence)
    _flag(command, "--no-conjugation", not include_conjugation)
    _flag(command, "--no-hydrogen-bonds", not include_hydrogen_bonds)
    return ToolAction(
        label="Improve structure with ORACLE (L1→PL1 model)",
        request=_request(
            project,
            "oracle",
            tuple(command),
            action="refine-l1-pl1",
            output=str(target),
            core_valence=include_core_valence,
            conjugation=include_conjugation,
            hydrogen_bonds=include_hydrogen_bonds,
            cv_weight_threshold=cv_weight_threshold,
            tolerance=tolerance,
            max_iterations=max_iterations,
        ),
        target_xyzin=target,
    )


def oracle_remote_qm_monitor_action(
    project: MatrixProjectState,
    input_path: Path | str,
    *,
    engine: str,
    host: str = "",
    destination: Path | str | None = None,
    poll_seconds: float = 60.0,
    promote: str = "none",
) -> ToolAction:
    """Submit a persistent remote QM job and monitor it from the GUI runner."""
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"remote QM input not found: {source}")
    normalized_engine = str(engine).strip().lower()
    if normalized_engine not in {"gdv32", "g16", "orca"}:
        raise ValueError("ORACLE remote optimization supports GDV32, g16 or ORCA")
    target = (
        Path(destination).expanduser().resolve()
        if destination is not None
        else project.workspace.root / "remote_qm_runs"
    )
    if float(poll_seconds) <= 0:
        raise ValueError("remote polling interval must be positive")
    selected_machine = str(host).strip()
    command = [
        *matrix_command(),
        "qm",
        "remote-run-monitor",
        str(source),
        "--engine",
        normalized_engine,
        "--dest",
        str(target),
        "--poll-seconds",
        str(float(poll_seconds)),
        "--promote",
        str(promote),
    ]
    if selected_machine:
        command.extend(("--machine", selected_machine))
    xyzin = project.xyzin if promote != "none" else None
    if xyzin is not None:
        command.extend(("--xyzin", str(xyzin)))
    return ToolAction(
        label=f"Run and monitor {normalized_engine} on {selected_machine or 'profile-selected remote'}",
        request=_request(
            project,
            "oracle",
            tuple(command),
            action="remote-qm-monitor",
            engine=normalized_engine,
            host=selected_machine,
            input=str(source),
            destination=str(target),
            poll_seconds=float(poll_seconds),
            promote=promote,
        ),
        target_xyzin=xyzin,
    )


def smith_build_action(
    project: MatrixProjectState,
    *,
    symmetrize: bool = True,
    sycart: bool = True,
    onic_orientation: str = "SONIC",
    oracle_contract: bool | None = None,
    fragment_mode: str = "special-coordinates",
    xh_stretch_policy: str = "symmetrize",
    local_salc: bool = False,
    local_zeff_tolerance: float = 5.0e-4,
    local_distance_tolerance: float = 1.0e-3,
    local_template_rms_threshold: float = 0.12,
    local_template_margin: float = 0.02,
    local_angle_class_tolerance: float = 0.02,
    diagnostics_directory: Path | str | None = None,
    diagnostics: bool = True,
    stationary_point: str = "minimum",
    symmetry_group: str | None = None,
) -> ToolAction:
    xyzin = _require_xyzin(project, "SMITH build")
    use_oracle_contract = (
        "ORACLE_SONIC_CONTRACT" in project.sections
        if oracle_contract is None
        else bool(oracle_contract)
    )
    required_sections = ["SYMMETRY", "TOPOLOGY", "SYNTHONS"]
    if use_oracle_contract:
        required_sections.append("ORACLE_SONIC_CONTRACT")
    _require_sections(project, "SMITH build", tuple(required_sections))
    orientation = str(onic_orientation).strip().upper()
    if orientation not in {"TONIC", "CONIC", "SONIC"}:
        raise ValueError("SMITH ONIC orientation must be TONIC, CONIC, or SONIC")
    scientific_path = str(stationary_point).strip().casefold().replace("_", "-")
    if scientific_path not in {"minimum", "transition-state"}:
        raise ValueError("SMITH stationary point must be minimum or transition-state")
    command = [*matrix_command(), "gicforge", "build", str(xyzin)]
    command.extend(("--stationary-point", scientific_path))
    if use_oracle_contract:
        command.extend(("--oracle-contract", "--onic-orientation", orientation))
    _flag(command, "--symmetrize", symmetrize)
    _flag(command, "--sycart", sycart)
    if symmetry_group:
        command.extend(("--symmetry-group", str(symmetry_group).strip()))
    if not diagnostics:
        command.append("--no-diagnostics")
    if not use_oracle_contract:
        _flag(command, "--local-salc", local_salc)
        if local_salc:
            command.extend(("--local-zeff-tolerance", str(float(local_zeff_tolerance))))
            command.extend(("--local-distance-tolerance", str(float(local_distance_tolerance))))
            command.extend(
                ("--local-template-rms-threshold", str(float(local_template_rms_threshold)))
            )
            command.extend(("--local-template-margin", str(float(local_template_margin))))
            command.extend(
                ("--local-angle-class-tolerance", str(float(local_angle_class_tolerance)))
            )
        command.extend(("--fragment-mode", fragment_mode))
        command.extend(("--xh-stretch-policy", xh_stretch_policy))
    diagnostics_path = (
        Path(diagnostics_directory).expanduser().resolve()
        if diagnostics_directory is not None
        else None
    )
    if diagnostics_path is not None:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        command.extend(("--diagnostics-dir", str(diagnostics_path)))
    return ToolAction(
        label="Build frozen SONIC coordinates",
        request=_request(
            project,
            "smith",
            tuple(command),
            action="build-sonic",
            symmetrize=symmetrize,
            sycart=sycart,
            coordinate_contract=(
                "ORACLE_FROZEN_ONIC" if use_oracle_contract else "NATIVE_OUT_OF_PLANE"
            ),
            oracle_contract=use_oracle_contract,
            stationary_point=scientific_path,
            onic_orientation=orientation,
            diagnostics=bool(diagnostics),
            diagnostics_directory=str(diagnostics_path or ""),
        ),
        target_xyzin=xyzin,
    )


def smith_gaussian_input_action(
    project: MatrixProjectState,
    output: Path | str,
    *,
    route: str,
    g16: bool = False,
) -> ToolAction:
    xyzin = _require_xyzin(project, "SMITH Gaussian export")
    _require_sections(project, "SMITH Gaussian export", ("GIC",))
    target = Path(output).expanduser().resolve()
    command = [
        *matrix_command(),
        "gicforge",
        "gaussian-input",
        str(xyzin),
        str(target),
        "--route",
        route,
        "--g16" if g16 else "--no-g16",
    ]
    return ToolAction(
        label="Write Gaussian coordinate input",
        request=_request(
            project,
            "smith",
            tuple(command),
            action="gaussian-input",
            output=str(target),
            g16=g16,
        ),
    )


def smith_motions_action(
    project: MatrixProjectState,
    *,
    output_directory: Path | str | None = None,
    cartesian_metric: str = "euclidean",
    mass_source: str = "auto",
    isotopologue_label: str | None = None,
    topology_workers: int | str = "auto",
    use_topology_cache: bool = True,
) -> ToolAction:
    """Regenerate the human-readable definitions and Cartesian motion files."""
    xyzin = _require_xyzin(project, "SMITH motion diagnostics")
    _require_sections(project, "SMITH motion diagnostics", ("GIC",))
    command = [*matrix_command(), "smith", "motions", str(xyzin)]
    if output_directory is not None:
        command.append(str(Path(output_directory).expanduser().resolve()))
    command.extend(("--metric", str(cartesian_metric), "--mass-source", str(mass_source)))
    command.extend(("--topology-workers", str(topology_workers)))
    if not use_topology_cache:
        command.append("--no-topology-cache")
    if isotopologue_label:
        command.extend(("--isotopologue-label", str(isotopologue_label)))
    return ToolAction(
        label="Regenerate SONIC motion diagnostics",
        request=_request(
            project,
            "smith",
            tuple(command),
            action="sonic-motions",
            cartesian_metric=str(cartesian_metric),
            mass_source=str(mass_source),
            isotopologue_label=str(isotopologue_label or ""),
            topology_workers=topology_workers,
            use_topology_cache=bool(use_topology_cache),
        ),
        target_xyzin=xyzin,
    )


def link_mock_action(
    project: MatrixProjectState,
    *,
    mode: str = "scan-1d",
    variables: Path | str | None = None,
    coordinates: Sequence[str] = (),
    requested_properties: Sequence[str] = ("energy",),
    batch_workers: int = 2,
    max_cycles: int = 10,
    resume: bool = False,
    workflow_run_dir: Path | str | None = None,
    retained_group: str = "C1",
) -> ToolAction:
    xyzin = _require_xyzin(project, "LINK mock run")
    _require_sections(project, "LINK mock run", ("GIC",))
    if variables is not None and coordinates:
        raise ValueError("LINK accepts either an active-variable file or SONIC labels, not both")
    driver = (
        f"{shlex.join(matrix_command())} link mock-sentinel "
        "{request} {response} "
        f"--mode {shlex.quote(mode)} --driver-owned"
    )
    protocol_run_dir = (
        str(Path(workflow_run_dir).expanduser().resolve())
        if workflow_run_dir is not None
        else f"{GUI_JOB_DIR_TOKEN}/link-sentinel"
    )
    command = [
        *matrix_command(),
        "link",
        "driver-run",
        str(xyzin),
        "--run-dir",
        protocol_run_dir,
        "--driver-command",
        driver,
        "--initial-evaluation-owner",
        "driver",
        "--batch-workers",
        str(int(batch_workers)),
        "--max-cycles",
        str(int(max_cycles)),
        "--retained-group",
        str(retained_group).strip() or "C1",
    ]
    if variables is not None:
        source = Path(variables).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"LINK active-variable file not found: {source}")
        command.extend(("--variables", str(source)))
    for coordinate in coordinates:
        if str(coordinate).strip():
            command.extend(("--coordinate", str(coordinate).strip()))
    for name in requested_properties:
        command.extend(("--property", str(name)))
    _flag(command, "--resume", resume)
    return ToolAction(
        label=f"Run LINK with deterministic SENTINEL mock ({mode})",
        request=_request(
            project,
            "link",
            tuple(command),
            action="sentinel-mock",
            mode=mode,
            variables=None if variables is None else str(variables),
            coordinates=list(coordinates),
            requested_properties=list(requested_properties),
            batch_workers=batch_workers,
            resume=resume,
            workflow_run_dir=protocol_run_dir,
            retained_group=str(retained_group).strip() or "C1",
        ),
    )


def link_optimize_action(
    project: MatrixProjectState,
    *,
    backend: str,
    run_dir: Path | str,
    optimized_xyzin: Path | str,
    method: str = "",
    basis: str = "",
    basis_file: Path | str | None = None,
    route: str = "",
    extra_args: Sequence[str] = (),
    engine_command: str = "",
    executable: str = "",
    force_field: Path | str | None = None,
    zaff_library: Path | str | None = None,
    execution: str = "local",
    remote_host: str = "",
    remote_root: str = "~/matrix",
    remote_poll_seconds: float = 60.0,
    charge: int = 0,
    multiplicity: int = 1,
    electronic_state: int = 0,
    excited_states: int | None = None,
    state_spin: str = "singlet",
    freeze_core: bool = False,
    coordinate_kind: str = "sonic",
    coordinates: Sequence[str] = (),
    variables: Path | str | None = None,
    fixed_atoms: Sequence[int] = (),
    step_model: str = "dense_rfo",
    lbfgs_history: int = 36,
    lbfgs_min_active_coordinates: int = 512,
    lbfgs_dense_memory_limit_mb: float = 256.0,
    optimizer_checkpoint_interval: int = 10,
    max_steps: int = 50,
    convergence: str = "normal",
    resume: bool = False,
    core_valence_exponential: bool = False,
    backtransform_continuation_step: float = 0.12,
    backtransform_max_substeps: int = 32,
    line_search_reductions: int = 3,
    gradient_mode: str = "analytic",
    numerical_gradient_step_bohr: float = 1.0e-3,
    numerical_gradient_stencil: str = "forward",
    backend_workers: int = 1,
    fd_parallel_workers: int = 1,
    backend_memory_gb: int | None = None,
    backend_timeout: float | None = None,
    initialization_protocol: bool = True,
    initialization_method_class: str = "higher_level",
    initial_geometry_source_kind: str = "enriched_xyz",
    initial_geometry_quality: str = "auto",
    xtb_available: bool = True,
    xtb_executable: str = "",
    canonical_qm_request: Path | str | None = None,
    canonical_qm_run_sha256: str = "",
    composite_protocol_id: str = "",
    composite_protocol_sha256: str = "",
    initial_hessian_seed_executable: str = "",
    stationary_point: str = "minimum",
    chart_lifecycle: bool | None = None,
    qm_region_atoms: Sequence[int] = (),
    qm2_region_atoms: Sequence[int] = (),
    mm_region_atoms: Sequence[int] = (),
    oniom_atom_types: Sequence[str] = (),
    oniom_low_backend: str = "",
    topology_bonds: Sequence[tuple[int, int]] = (),
    electrostatic_embedding: bool = False,
    link_atom_scale: float = 0.723,
) -> ToolAction:
    """Build a real LINK geometry-optimization job for a QM backend."""
    from matrix_link.protocol_manifest import load_link_optimizer_protocol

    link_protocol = load_link_optimizer_protocol()
    finite_derivative_protocol = link_protocol.payload["finite_derivative_contract"]
    scientific_path = str(stationary_point).strip().casefold().replace("_", "-")
    if scientific_path not in {"minimum", "transition-state"}:
        raise ValueError("LINK stationary point must be minimum or transition-state")
    xyzin = _require_xyzin(project, "LINK optimization")
    normalized_coordinate_kind = str(coordinate_kind).strip().casefold().replace("-", "_")
    if normalized_coordinate_kind in {"sonic", "hybrid"}:
        _require_sections(project, "LINK SONIC optimization", ("GIC",))
    elif normalized_coordinate_kind == "typed_onic":
        _require_sections(
            project,
            "LINK typed-ONIC optimization",
            ("ONIC_BLOCKS", "TYPED_ONIC"),
        )
    elif normalized_coordinate_kind not in {"sycart", "cartesian"}:
        raise ValueError(f"unsupported LINK coordinate kind: {coordinate_kind}")
    normalized_step_model = str(step_model).strip().casefold().replace("-", "_")
    if normalized_step_model not in {"dense_rfo", "quadraticized_rfo", "lbfgs", "auto"}:
        raise ValueError(
            "LINK step model must be dense_rfo, quadraticized_rfo, lbfgs or auto"
        )
    fixed_atom_indices = tuple(int(index) for index in fixed_atoms)
    if any(index <= 0 for index in fixed_atom_indices) or len(set(fixed_atom_indices)) != len(
        fixed_atom_indices
    ):
        raise ValueError("LINK fixed atoms must be unique one-based indices")
    layered_qm = tuple(int(index) for index in qm_region_atoms)
    layered_qm2 = tuple(int(index) for index in qm2_region_atoms)
    layered_mm = tuple(int(index) for index in mm_region_atoms)
    if any(index <= 0 for index in (*layered_qm, *layered_qm2, *layered_mm)):
        raise ValueError("layered QM/MM atom indices are one-based positive integers")
    if len(set(layered_qm)) != len(layered_qm) or len(set(layered_qm2)) != len(layered_qm2):
        raise ValueError("layered QM regions must contain unique atom indices")
    if layered_qm2 and not layered_qm:
        raise ValueError("QM2 region requires a QM1 region")
    if electrostatic_embedding and not layered_qm:
        raise ValueError("electrostatic embedding requires an explicit QM1 region")
    if not 0.0 < float(link_atom_scale) < 1.0:
        raise ValueError("Gaussian link-atom scale must lie strictly between zero and one")
    lifecycle_enabled = (
        normalized_coordinate_kind == "sonic"
        and variables is None
        and not coordinates
        and normalized_step_model == "dense_rfo"
        if chart_lifecycle is None
        else bool(chart_lifecycle)
    )
    if lifecycle_enabled and normalized_coordinate_kind not in {"sonic", "hybrid"}:
        raise ValueError("LINK chart lifecycle is available only for SONIC coordinates")
    if lifecycle_enabled and (variables is not None or coordinates):
        raise ValueError("LINK chart lifecycle requires the complete SONIC coordinate set")
    if core_valence_exponential:
        _require_sections(project, "LINK CV exponential field", ("PRIMITIVES",))
    if variables is not None and coordinates:
        raise ValueError("LINK accepts either an active-variable file or SONIC labels, not both")
    canonical_request_path = (
        None if canonical_qm_request is None else Path(canonical_qm_request).expanduser().resolve()
    )
    canonical_resolved = None
    composite_protocol = None
    if canonical_request_path is not None:
        if not canonical_request_path.is_file():
            raise FileNotFoundError(f"canonical QM request not found: {canonical_request_path}")
        from matrix_qm import resolve_canonical_qm_run_from_dict

        canonical_payload = json.loads(canonical_request_path.read_text(encoding="utf-8"))
        canonical_resolved = resolve_canonical_qm_run_from_dict(canonical_payload)
        expected = str(canonical_qm_run_sha256).strip()
        if expected and expected != canonical_resolved.manifest_sha256:
            raise RuntimeError("KEYMAKER canonical request does not reproduce its preflight hash")
        resolved_backend = str(canonical_resolved.payload["capability"]["record"]["backend"])
        if str(backend).strip().casefold() not in {"auto", resolved_backend}:
            raise ValueError("canonical QM request conflicts with the selected backend")
        if route or tuple(extra_args) or engine_command or force_field or zaff_library:
            raise ValueError(
                "canonical QM requests reject route, extra-argument and alternate-engine overrides"
            )
        normalized_backend = resolved_backend
    else:
        normalized_backend = str(backend).strip().lower()
        from matrix_link import (
            COMPOSITE_PROTOCOL_SELECTORS,
            composite_protocol_gradient_contract,
            load_composite_protocol,
        )

        if normalized_backend in COMPOSITE_PROTOCOL_SELECTORS:
            composite_protocol = load_composite_protocol(normalized_backend)
            if str(composite_protocol_id).strip() != composite_protocol.protocol_id:
                raise RuntimeError("KeyMaker composite protocol identifier is absent or changed")
            if str(composite_protocol_sha256).strip() != composite_protocol.sha256:
                raise RuntimeError("KeyMaker composite protocol hash is absent or changed")
            allowed_method = {"", composite_protocol.model.casefold()}
            allowed_basis = {
                "",
                str(composite_protocol.payload["orbital_basis"]["name"]).casefold(),
            }
            forbidden = {
                "method": str(method).strip().casefold() not in allowed_method,
                "basis": str(basis).strip().casefold() not in allowed_basis,
                "basis_file": basis_file,
                "route": route,
                "extra_args": tuple(extra_args),
                "engine_command": engine_command,
                "force_field": force_field,
                "zaff_library": zaff_library,
                "freeze_core": freeze_core,
                "core_valence_exponential": bool(core_valence_exponential)
                != (
                    composite_protocol.payload["core_valence"].get("type")
                    == "oracle_cv_exponential_field"
                ),
            }
            changed = [name for name, value in forbidden.items() if value]
            if changed:
                raise ValueError(
                    f"frozen {composite_protocol.protocol_id} rejects overrides: "
                    + ", ".join(changed)
                )
            method = composite_protocol.model
            basis = str(composite_protocol.payload["orbital_basis"]["name"])
    if normalized_backend == "external":
        if not str(engine_command).strip():
            raise ValueError("external LINK backend needs an engine command")
    elif normalized_backend not in {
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
        "l2fpa-molpro",
        "l2f12-may-lite-molpro",
        "cheap-lite-molpro",
        "fpa-q5-t-cv-molpro",
        "fpa-haq5-hat-cv-molpro",
        "sherrill-tq-dz-cv-molpro",
        "orca",
        "nwchem",
        "turbomole",
        "molpro",
        "mrcc",
        "cfour",
        "xtb",
        "matrix-gfn2",
        "pyscf",
        "pyfock",
        "et",
        "zaff",
        "pcs2-orca",
        "ppcs2-orca",
        "pcs2-molpro",
        "l2f12-may-molpro",
        "ppcs2-molpro",
        "pcs2-mrcc",
        "ppcs2-mrcc",
    }:
        raise ValueError(f"unsupported LINK backend: {backend}")

    if composite_protocol is not None:
        gradient_contract = composite_protocol_gradient_contract(composite_protocol)
        composite_shape_overrides = {
            "coordinate_kind": normalized_coordinate_kind != "sonic",
            "stationary_point": scientific_path != "minimum",
            "coordinates": tuple(coordinates),
            "variables": variables,
            "fixed_atoms": fixed_atom_indices,
        }
        changed = [name for name, value in composite_shape_overrides.items() if value]
        if changed:
            raise ValueError(
                f"frozen {composite_protocol.protocol_id} requires an unconstrained "
                "symmetry-preserving SONIC minimum and rejects overrides: "
                + ", ".join(changed)
            )
        derivative_overrides = {
            "gradient_mode": str(gradient_mode).strip().casefold() != gradient_contract.mode,
            "numerical_gradient_step_bohr": float(numerical_gradient_step_bohr)
            != gradient_contract.numerical_step_bohr,
            "numerical_gradient_stencil": str(numerical_gradient_stencil).strip().casefold()
            != gradient_contract.numerical_stencil,
        }
        changed = [name for name, value in derivative_overrides.items() if value]
        if changed:
            raise ValueError(
                f"frozen {composite_protocol.protocol_id} rejects derivative overrides: "
                + ", ".join(changed)
            )

    normalized_execution = str(execution).strip().lower()
    if normalized_execution not in {"local", "remote"}:
        raise ValueError("LINK execution must be local or remote")
    if normalized_execution == "remote" and not str(remote_host).strip():
        raise ValueError("remote LINK execution needs an SSH host")
    if float(remote_poll_seconds) <= 0.0:
        raise ValueError("remote LINK polling interval must be positive")
    force_field_path = Path(force_field).expanduser().resolve() if force_field is not None else None
    if force_field_path is not None and not force_field_path.is_file():
        raise FileNotFoundError(f"ZAFF force field not found: {force_field_path}")
    zaff_library_path = (
        Path(zaff_library).expanduser().resolve() if zaff_library is not None else None
    )
    if zaff_library_path is not None and not zaff_library_path.exists():
        raise FileNotFoundError(f"ZAFF library not found: {zaff_library_path}")
    if normalized_execution == "remote" and zaff_library_path is not None:
        raise ValueError(
            "remote ARCHITECT/ZAFF uses MATRIX_ZAFF_LIBRARY on the remote host; "
            "do not pass a local --zaff-library path"
        )
    target_run_dir = Path(run_dir).expanduser().resolve()
    target_xyzin = Path(optimized_xyzin).expanduser().resolve()
    basis_path = (
        Path(basis_file).expanduser().resolve()
        if basis_file is not None and str(basis_file).strip()
        else None
    )
    if basis_path is not None and not basis_path.is_file():
        raise FileNotFoundError(f"atomic basis file not found: {basis_path}")
    effective_route = str(route).strip()
    is_gdv_l1 = (
        normalized_backend in {"gaussian", "g16", "gdv"}
        and str(method).strip().casefold() == "revdsdpbep86d3"
        and str(basis).strip() == GDV_L1_BASIS
    )
    if is_gdv_l1:
        if basis_path is None:
            raise ValueError("GDV L1 requires the packaged 3F12- Gen/GenECP basis file")
        if not effective_route:
            effective_route = GDV_L1_ROUTE
        route_lower = effective_route.casefold().replace(" ", "")
        if "gen" not in route_lower or "pseudo=read" not in route_lower:
            raise ValueError("GDV L1 route must contain both Gen and Pseudo=Read")
    command = [
        *matrix_command(),
        "link",
        "optimize",
        str(xyzin),
        "--run-dir",
        str(target_run_dir),
        "--optimized-xyzin",
        str(target_xyzin),
        "--coordinate-kind",
        "sonic" if normalized_coordinate_kind == "hybrid" else normalized_coordinate_kind,
        "--max-steps",
        str(int(max_steps)),
        "--convergence",
        str(convergence),
        "--stationary-point",
        scientific_path,
        "--backtransform-continuation-step",
        str(float(backtransform_continuation_step)),
        "--backtransform-max-substeps",
        str(int(backtransform_max_substeps)),
        "--line-search-reductions",
        str(int(line_search_reductions)),
        "--backend-workers",
        str(max(1, int(backend_workers))),
        "--fd-parallel-workers",
        str(max(1, int(fd_parallel_workers))),
        "--step-model",
        normalized_step_model.replace("_", "-"),
        "--lbfgs-history",
        str(int(lbfgs_history)),
        "--lbfgs-min-active-coordinates",
        str(int(lbfgs_min_active_coordinates)),
        "--lbfgs-dense-memory-limit-mb",
        str(float(lbfgs_dense_memory_limit_mb)),
        "--optimizer-checkpoint-interval",
        str(int(optimizer_checkpoint_interval)),
    ]
    for atom_index in layered_qm:
        command.extend(("--qm-region-atom", str(atom_index)))
    for atom_index in layered_qm2:
        command.extend(("--qm2-region-atom", str(atom_index)))
    for atom_index in layered_mm:
        command.extend(("--mm-region-atom", str(atom_index)))
    for atom_type in oniom_atom_types:
        if str(atom_type).strip():
            command.extend(("--oniom-atom-type", str(atom_type).strip()))
    if str(oniom_low_backend).strip():
        command.extend(("--oniom-low-backend", str(oniom_low_backend).strip()))
    for left, right in topology_bonds:
        command.extend(("--topology-bond", f"{int(left)}-{int(right)}"))
    if electrostatic_embedding:
        command.append("--electrostatic-embedding")
    command.extend(("--link-atom-scale", str(float(link_atom_scale))))
    for atom_index in fixed_atom_indices:
        command.extend(("--fixed-atom", str(atom_index)))
    if backend_memory_gb is not None:
        command.extend(("--backend-memory-gb", str(int(backend_memory_gb))))
    if backend_timeout is not None:
        if float(backend_timeout) <= 0.0:
            raise ValueError("LINK backend timeout must be positive")
        command.extend(("--timeout", str(float(backend_timeout))))
    if canonical_resolved is not None:
        target_run_dir.mkdir(parents=True, exist_ok=True)
        canonical_request_copy = target_run_dir / "canonical_qm_request.json"
        canonical_run_copy = target_run_dir / "canonical_qm_run.json"
        atomic_json_write(canonical_request_copy, canonical_payload)
        atomic_json_write(canonical_run_copy, canonical_resolved.to_dict())
        command.extend(
            (
                "--canonical-qm-request",
                str(canonical_request_copy),
                "--canonical-qm-run-sha256",
                canonical_resolved.manifest_sha256,
            )
        )
        if canonical_resolved.payload["request"]["validation_mode"]:
            command.append("--allow-uncertified-validation")
    elif normalized_backend == "external":
        command.extend(("--engine-command", str(engine_command).strip()))
    else:
        command.extend(("--backend", normalized_backend))
        if composite_protocol is not None:
            command.extend(
                (
                    "--composite-protocol-id",
                    composite_protocol.protocol_id,
                    "--composite-protocol-sha256",
                    composite_protocol.sha256,
                )
            )
    if canonical_resolved is None:
        command.extend(
            (
                "--charge",
                str(int(charge)),
                "--multiplicity",
                str(int(multiplicity)),
                "--electronic-state",
                str(int(electronic_state)),
                "--state-spin",
                str(state_spin),
                "--gradient-mode",
                str(gradient_mode),
                "--numerical-gradient-step-bohr",
                str(float(numerical_gradient_step_bohr)),
                "--numerical-gradient-stencil",
                str(numerical_gradient_stencil),
            )
        )
        if excited_states is not None:
            command.extend(("--excited-states", str(int(excited_states))))
    backend_runtime_options = (
        ("--basis-file", basis_path),
        ("--executable", executable),
    )
    scientific_options = (
        ()
        if canonical_resolved is not None or composite_protocol is not None
        else (
            ("--method", method),
            ("--basis", basis),
            ("--route", effective_route),
        )
    )
    for option, value in (*scientific_options, *backend_runtime_options):
        if value is not None and str(value).strip():
            command.extend((option, str(value).strip()))
    if force_field_path is not None:
        command.extend(("--force-field", str(force_field_path)))
    if zaff_library_path is not None:
        command.extend(("--zaff-library", str(zaff_library_path)))
    effective_extra_args = [] if canonical_resolved is not None or composite_protocol is not None else list(extra_args)
    if canonical_resolved is None and normalized_backend == "et" and basis_path is not None:
        effective_extra_args.extend(("-basis", str(basis_path.parent)))
    for value in effective_extra_args:
        if str(value).strip():
            command.append(f"--extra-arg={str(value).strip()}")
    if variables is not None:
        source = Path(variables).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"LINK active-variable file not found: {source}")
        command.extend(("--variables", str(source)))
    for coordinate in coordinates:
        if str(coordinate).strip():
            command.extend(("--coordinate", str(coordinate).strip()))
    if composite_protocol is not None:
        initialization = composite_protocol.payload["initialization"]
        command.extend(
            (
                "--initial-hessian-seed-backend",
                str(initialization["backend"]),
                f"--initial-hessian-seed-route={initialization['route']}",
            )
        )
        if str(initial_hessian_seed_executable).strip():
            command.extend(
                ("--initial-hessian-seed-executable", str(initial_hessian_seed_executable).strip())
            )
    _flag(command, "--resume", resume)
    if normalized_coordinate_kind == "hybrid":
        command.extend(
            (
                "--automatic-sycarts",
                "--sycart-probe-interval",
                "10",
                "--sycart-max-steps",
                "36",
            )
        )
    _flag(command, "--freeze-core", freeze_core and canonical_resolved is None)
    _flag(command, "--core-valence-exponential", core_valence_exponential)
    _flag(command, "--chart-lifecycle", lifecycle_enabled)
    _flag(
        command,
        "--symmetry-reduction",
        normalized_coordinate_kind in {"sonic", "hybrid"} and scientific_path == "minimum",
    )
    _flag(
        command,
        "--require-frozen-symmetry-contract",
        normalized_coordinate_kind == "sonic",
    )
    _flag(command, "--compute-final-hessian", scientific_path == "transition-state")
    initialization_request_path = target_run_dir / "initialization_request.json"
    use_legacy_initialization = bool(
        initialization_protocol
        and canonical_resolved is None
        and composite_protocol is None
        and normalized_step_model == "dense_rfo"
    )
    if use_legacy_initialization and normalized_execution == "local":
        convergence_values = {
            "normal": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
            "tight": (1.0e-8, 1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5),
            "geometry-seed": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
        }[str(convergence).strip().lower()]
        target_run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            initialization_request_path,
            {
                "schema": "matrix.link.initialization_workflow_request.v1",
                "method_class": str(initialization_method_class),
                "final_engine_command": str(engine_command),
                "source_kind": str(initial_geometry_source_kind),
                "geometry_quality_override": str(initial_geometry_quality),
                "xtb_available": bool(xtb_available),
                "xtb_executable": str(xtb_executable).strip() or None,
                "hf_sto3g_backend": "auto",
                "coordinate_kind": normalized_coordinate_kind,
                "chart_lifecycle": lifecycle_enabled,
                "coordinates": list(coordinates),
                "variables": None if variables is None else str(variables),
                "final_backend": {
                    "name": normalized_backend,
                    "route": effective_route,
                    "method": str(method),
                    "basis": str(basis),
                    "basis_file": None if basis_path is None else str(basis_path),
                    "charge": int(charge),
                    "multiplicity": int(multiplicity),
                    "executable": str(executable).strip() or None,
                    "extra_args": list(effective_extra_args),
                    "processors": max(1, int(backend_workers)),
                    "memory_gb": backend_memory_gb,
                    "force_field": (None if force_field_path is None else str(force_field_path)),
                    "zaff_library": (None if zaff_library_path is None else str(zaff_library_path)),
                    "gradient_mode": str(gradient_mode),
                    "numerical_gradient_step_bohr": float(numerical_gradient_step_bohr),
                    "numerical_gradient_stencil": str(numerical_gradient_stencil),
                    "electronic_state": int(electronic_state),
                    "excited_states": (None if excited_states is None else int(excited_states)),
                    "state_spin": str(state_spin),
                    "freeze_core": bool(freeze_core),
                },
                "optimizer_settings": {
                    "stationary_point": scientific_path.replace("-", "_"),
                    "compute_final_hessian": scientific_path == "transition-state",
                    "require_exact_final_hessian": False,
                    "verify_irc": False,
                    "convergence_profile": (
                        "geometry_seed"
                        if str(convergence).strip().lower() == "geometry-seed"
                        else "stationary"
                    ),
                    "initial_hessian_model": "lindh_swart_special",
                    "max_steps": int(max_steps),
                    "energy_tolerance": convergence_values[0],
                    "max_force_tolerance": convergence_values[1],
                    "rms_force_tolerance": convergence_values[2],
                    "max_displacement_tolerance": convergence_values[3],
                    "rms_displacement_tolerance": convergence_values[4],
                    "backtransform_continuation_step": float(backtransform_continuation_step),
                    "backtransform_max_substeps": int(backtransform_max_substeps),
                    "line_search_reductions": int(line_search_reductions),
                    "fd_parallel_workers": max(1, int(fd_parallel_workers)),
                    "fd_totally_symmetric_only": (
                        normalized_coordinate_kind == "sonic"
                        and scientific_path == "minimum"
                    ),
                    "symmetry_reduction": (
                        normalized_coordinate_kind == "sonic"
                        and scientific_path == "minimum"
                    ),
                    "symmetrize_analytic_gradients": True,
                    "include_cv_exponential_field": bool(core_valence_exponential),
                    "step_model": normalized_step_model,
                    "lbfgs_history": int(lbfgs_history),
                    "lbfgs_min_active_coordinates": int(lbfgs_min_active_coordinates),
                    "lbfgs_dense_memory_limit_mb": float(lbfgs_dense_memory_limit_mb),
                    "optimizer_checkpoint_interval": int(optimizer_checkpoint_interval),
                    "fixed_atoms": [index - 1 for index in fixed_atom_indices],
                },
            },
        )
        command = [
            *matrix_command(),
            "link",
            "initialization-run",
            str(xyzin),
            "--run-dir",
            str(target_run_dir),
            "--request",
            str(initialization_request_path),
            "--optimized-xyzin",
            str(target_xyzin),
        ]
    if normalized_execution == "remote":
        remote_command = [
            sys.executable,
            "-m",
            "matrix_gui.remote_link",
            str(xyzin),
            "--run-dir",
            str(target_run_dir),
            "--optimized-xyzin",
            str(target_xyzin),
            "--host",
            str(remote_host).strip(),
            "--remote-root",
            str(remote_root).strip() or "~/matrix",
            "--poll-seconds",
            str(float(remote_poll_seconds)),
        ]
        remote_command.extend(("--backend", normalized_backend))
        if canonical_resolved is not None:
            remote_command.extend(
                (
                    "--canonical-qm-request",
                    str(canonical_request_copy),
                    "--canonical-qm-run-sha256",
                    canonical_resolved.manifest_sha256,
                )
            )
            if canonical_resolved.payload["request"]["validation_mode"]:
                remote_command.append("--allow-uncertified-validation")
        remote_runtime_options = (
            ("--basis-file", basis_path),
            ("--executable", executable),
            ("--variables", variables),
        )
        remote_scientific_options = (
            ()
            if canonical_resolved is not None or composite_protocol is not None
            else (
                ("--method", method),
                ("--basis", basis),
                ("--route", effective_route),
                ("--engine-command", engine_command),
                ("--force-field", force_field_path),
            )
        )
        for option, value in (*remote_scientific_options, *remote_runtime_options):
            if value is not None and str(value).strip():
                remote_command.extend((option, str(value).strip()))
        if composite_protocol is not None:
            initialization = composite_protocol.payload["initialization"]
            remote_command.extend(
                (
                    "--composite-protocol-id",
                    composite_protocol.protocol_id,
                    "--composite-protocol-sha256",
                    composite_protocol.sha256,
                    "--initial-hessian-mode",
                    "seed",
                    "--initial-hessian-backend",
                    str(initialization["backend"]),
                    f"--initial-hessian-route={initialization['route']}",
                    "--initial-hessian-seed-executable",
                    str(initial_hessian_seed_executable).strip()
                    or str(initialization["backend"]),
                )
            )
        remote_command.extend(
            (
                "--charge",
                str(int(charge)),
                "--multiplicity",
                str(int(multiplicity)),
                "--electronic-state",
                str(int(electronic_state)),
                "--state-spin",
                str(state_spin),
                "--coordinate-kind",
                normalized_coordinate_kind,
                "--max-steps",
                str(int(max_steps)),
                "--stationary-point",
                scientific_path,
                "--convergence",
                str(convergence),
                "--backtransform-continuation-step",
                str(float(backtransform_continuation_step)),
                "--backtransform-max-substeps",
                str(int(backtransform_max_substeps)),
                "--line-search-reductions",
                str(int(line_search_reductions)),
                "--gradient-mode",
                str(gradient_mode),
                "--numerical-gradient-step-bohr",
                str(float(numerical_gradient_step_bohr)),
                "--numerical-gradient-stencil",
                str(numerical_gradient_stencil),
                "--backend-workers",
                str(max(1, int(backend_workers))),
                "--fd-parallel-workers",
                str(max(1, int(fd_parallel_workers))),
                "--step-model",
                normalized_step_model.replace("_", "-"),
                "--lbfgs-history",
                str(int(lbfgs_history)),
                "--lbfgs-min-active-coordinates",
                str(int(lbfgs_min_active_coordinates)),
                "--lbfgs-dense-memory-limit-mb",
                str(float(lbfgs_dense_memory_limit_mb)),
                "--optimizer-checkpoint-interval",
                str(int(optimizer_checkpoint_interval)),
            )
        )
        for atom_index in fixed_atom_indices:
            remote_command.extend(("--fixed-atom", str(atom_index)))
        if backend_memory_gb is not None:
            remote_command.extend(("--backend-memory-gb", str(int(backend_memory_gb))))
        if excited_states is not None:
            remote_command.extend(("--excited-states", str(int(excited_states))))
        if canonical_resolved is None:
            for value in extra_args:
                if str(value).strip():
                    remote_command.append(f"--extra-arg={str(value).strip()}")
        for coordinate in coordinates:
            if str(coordinate).strip():
                remote_command.extend(("--coordinate", str(coordinate).strip()))
        _flag(remote_command, "--resume", resume)
        _flag(
            remote_command,
            "--freeze-core",
            freeze_core and canonical_resolved is None,
        )
        _flag(remote_command, "--core-valence-exponential", core_valence_exponential)
        _flag(remote_command, "--chart-lifecycle", lifecycle_enabled)
        _flag(
            remote_command,
            "--symmetry-reduction",
            normalized_coordinate_kind == "sonic" and scientific_path == "minimum",
        )
        if use_legacy_initialization:
            remote_command.extend(
                (
                    "--initialization-protocol",
                    "--initialization-method-class",
                    str(initialization_method_class),
                    "--initial-geometry-source-kind",
                    str(initial_geometry_source_kind),
                    "--initial-geometry-quality",
                    str(initial_geometry_quality),
                )
            )
        command = remote_command
    return ToolAction(
        label=f"Optimize geometry with LINK/{normalized_backend} ({normalized_execution})",
        request=_request(
            project,
            "link",
            tuple(command),
            action="optimize",
            backend=normalized_backend,
            execution=normalized_execution,
            remote_host=str(remote_host).strip(),
            remote_root=str(remote_root).strip(),
            remote_poll_seconds=float(remote_poll_seconds),
            method=method,
            basis=basis,
            route=effective_route,
            electronic_state=int(electronic_state),
            excited_states=None if excited_states is None else int(excited_states),
            state_spin=str(state_spin),
            freeze_core=bool(freeze_core),
            extra_args=list(effective_extra_args),
            basis_file=str(basis_path or ""),
            coordinate_kind=normalized_coordinate_kind,
            chart_lifecycle=lifecycle_enabled,
            coordinates=list(coordinates),
            variables=None if variables is None else str(variables),
            max_steps=max_steps,
            stationary_point=scientific_path,
            convergence=convergence,
            resume=resume,
            core_valence_exponential=core_valence_exponential,
            backtransform_policy="finite-soft-predictor-constrained-hard-corrector",
            backtransform_continuation_step=float(backtransform_continuation_step),
            backtransform_max_substeps=int(backtransform_max_substeps),
            gradient_mode=str(gradient_mode),
            numerical_gradient_step_bohr=float(numerical_gradient_step_bohr),
            numerical_gradient_stencil=str(numerical_gradient_stencil),
            backend_workers=max(1, int(backend_workers)),
            fd_parallel_workers=max(1, int(fd_parallel_workers)),
            fixed_atoms=list(fixed_atom_indices),
            step_model=normalized_step_model,
            lbfgs_history=int(lbfgs_history),
            lbfgs_min_active_coordinates=int(lbfgs_min_active_coordinates),
            lbfgs_dense_memory_limit_mb=float(lbfgs_dense_memory_limit_mb),
            optimizer_checkpoint_interval=int(optimizer_checkpoint_interval),
            backend_memory_gb=backend_memory_gb,
            optimized_xyzin=str(target_xyzin),
            force_field=str(force_field_path or ""),
            initialization_protocol=use_legacy_initialization,
            composite_protocol_id=(
                "" if composite_protocol is None else composite_protocol.protocol_id
            ),
            composite_protocol_sha256=(
                "" if composite_protocol is None else composite_protocol.sha256
            ),
            initialization_method_class=str(initialization_method_class),
            initial_geometry_source_kind=str(initial_geometry_source_kind),
            initial_geometry_quality=str(initial_geometry_quality),
            initialization_request=str(
                initialization_request_path if use_legacy_initialization else ""
            ),
            canonical_qm_request=(
                "" if canonical_request_path is None else str(canonical_request_path)
            ),
            canonical_qm_run_sha256=(
                "" if canonical_resolved is None else canonical_resolved.manifest_sha256
            ),
            xtb_available=bool(xtb_available),
            xtb_executable=str(xtb_executable),
            link_optimizer_protocol_id=link_protocol.protocol_id,
            link_optimizer_protocol_version=link_protocol.manifest_version,
            link_optimizer_protocol_sha256=link_protocol.sha256,
            finite_derivative_protocol_id=finite_derivative_protocol["protocol_id"],
            finite_derivative_protocol_status=finite_derivative_protocol["status"],
            finite_derivative_protocol_sha256=link_protocol.sha256,
        ),
        target_xyzin=target_xyzin,
    )


def morpheus_fit_action(
    project: MatrixProjectState,
    *,
    outdir: Path | str,
    observations: Path | str | None = None,
    coordinate_model: str = "gic",
    robust_loss: str = "none",
    fixed: str = "",
    fix_hydrogens: bool = False,
    leave_one_out: bool = False,
    final_validation: bool = False,
) -> ToolAction:
    xyzin = _require_xyzin(project, "MORPHEUS fit")
    observations_path = None
    if observations is None or not str(observations).strip():
        _require_sections(project, "MORPHEUS fit", ("ISOTOPOLOGUES",))
    else:
        observations_path = Path(observations).expanduser().resolve()
        if not observations_path.is_file():
            raise FileNotFoundError(f"MORPHEUS observations not found: {observations_path}")
    if coordinate_model == "gic":
        _require_sections(project, "MORPHEUS GIC fit", ("GIC",))
    target = Path(outdir).expanduser().resolve()
    command = [
        *matrix_command(),
        "semiexp",
        "--xyzin",
        str(xyzin),
        "--outdir",
        str(target),
        "--backend",
        "python",
        "--coordinate-model",
        coordinate_model,
        "--robust-loss",
        robust_loss,
    ]
    if observations_path is not None:
        command.extend(("--observations", str(observations_path)))
    if fixed.strip():
        command.extend(("--fixed", fixed.strip()))
    _flag(command, "--fix-hydrogens", fix_hydrogens)
    _flag(command, "--leave-one-out", leave_one_out)
    _flag(command, "--final-validation", final_validation)
    return ToolAction(
        label="Run MORPHEUS semiexperimental fit",
        request=_request(
            project,
            "morpheus",
            tuple(command),
            action="semiexp-fit",
            outdir=str(target),
            observations=None if observations_path is None else str(observations_path),
            coordinate_model=coordinate_model,
            robust_loss=robust_loss,
            fixed=fixed,
            fix_hydrogens=fix_hydrogens,
            leave_one_out=leave_one_out,
            final_validation=final_validation,
        ),
        target_xyzin=xyzin,
    )


def morpheus_msr_action(
    project: MatrixProjectState,
    *,
    msr: Path | str,
    outdir: Path | str,
    xyzin: Path | str,
    fit_regularization_scale: float = 0.0,
    excluded_rotational_constants: tuple[str, ...] = (),
    explicit_model: bool = False,
    source_method: str = "",
) -> ToolAction:
    """Build Keymaker's complete automatic MSR-to-delivery MORPHEUS action."""

    source = Path(msr).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"MSR input not found: {source}")
    target = Path(outdir).expanduser().resolve()
    target_xyzin = Path(xyzin).expanduser().resolve()
    if float(fit_regularization_scale) < 0.0:
        raise ValueError("MSR fit regularization scale cannot be negative")
    command = [
        *matrix_command(),
        "semiexp",
        "--job",
        str(source),
        "--xyzin",
        str(target_xyzin),
        "--outdir",
        str(target),
        "--backend",
        "python",
        "--compare-free-fit",
        "--max-iter",
        "500",
    ]
    geometry_policy = msr_geometry_policy(source_method)
    strict_geometry = geometry_policy == "aligned_atom_0.003_A"
    if strict_geometry:
        command.extend(("--max-atom-displacement", "0.003"))
    else:
        command.append("--geometry-review-required")
    if explicit_model:
        command.append("--preserve-explicit-model")
    if float(fit_regularization_scale) > 0.0:
        command.extend(
            (
                "--sensitivity-fit-regularization-scale",
                f"{float(fit_regularization_scale):.12g}",
            )
        )
    for exclusion in excluded_rotational_constants:
        command.extend(("--exclude-rotational-constant", str(exclusion)))
    return ToolAction(
        label="Run MORPHEUS MSR refinement and geometry review",
        request=_request(
            project,
            "morpheus",
            tuple(command),
            action="msr-semiexp-delivery",
            msr=str(source),
            outdir=str(target),
            xyzin=str(target_xyzin),
            fit_regularization_scale=float(fit_regularization_scale),
            excluded_rotational_constants=tuple(excluded_rotational_constants),
            explicit_model=bool(explicit_model),
            source_method=source_method,
            geometry_policy=geometry_policy,
            delivery_policy=(
                "reliable_result_minimal" if strict_geometry else "parameter_review_required"
            ),
        ),
        target_xyzin=target_xyzin,
    )


def trinity_gf_action(
    project: MatrixProjectState,
    *,
    report: Path | str,
    csv_dir: Path | str,
    scale_file: Path | str | None = None,
    local: bool = False,
    symmetry_blocks: bool = True,
    scale_preview: bool = False,
) -> ToolAction:
    xyzin = _require_xyzin(project, "TRINITY harmonic analysis")
    _require_sections(project, "TRINITY harmonic analysis", ("GIC", "CARTESIAN_HESSIAN"))
    report_path = Path(report).expanduser().resolve()
    csv_path = Path(csv_dir).expanduser().resolve()
    command = [
        *matrix_command(),
        "gf",
        "--xyzin",
        str(xyzin),
        "--out",
        str(report_path),
        "--csv-dir",
        str(csv_path),
    ]
    if scale_file is not None and str(scale_file).strip():
        source = Path(scale_file).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"TRINITY scale file not found: {source}")
        command.extend(("--scale-file", str(source)))
    _flag(command, "--local", local)
    _flag(command, "--symmetry-blocks", symmetry_blocks)
    _flag(command, "--scale-preview", scale_preview)
    return ToolAction(
        label="Run TRINITY harmonic GF/PED",
        request=_request(
            project,
            "trinity",
            tuple(command),
            action="gf-ped",
            report=str(report_path),
            csv_dir=str(csv_path),
            local=local,
            symmetry_blocks=symmetry_blocks,
            scale_preview=scale_preview,
        ),
        target_xyzin=xyzin,
    )


def trinity_vpt2_vci_action(
    project: MatrixProjectState,
    *,
    run_dir: Path | str,
    max_quanta: int = 4,
    roots: int = 20,
    method: str = "davidson",
) -> ToolAction:
    xyzin = _require_xyzin(project, "TRINITY VPT2/VCI")
    _require_sections(project, "TRINITY VPT2/VCI", ("QFF",))
    target = Path(run_dir).expanduser().resolve()
    command = (
        *matrix_command(),
        "vpt2-vci",
        "--xyzin",
        str(xyzin),
        "--run-dir",
        str(target),
        "--max-quanta",
        str(int(max_quanta)),
        "--roots",
        str(int(roots)),
        "--vci-method",
        method,
    )
    return ToolAction(
        label="Run TRINITY VPT2/VCI",
        request=_request(
            project,
            "trinity",
            command,
            action="vpt2-vci",
            run_dir=str(target),
            max_quanta=max_quanta,
            roots=roots,
            method=method,
        ),
        target_xyzin=xyzin,
    )


def rotational_analysis_action(
    project: MatrixProjectState,
    *,
    report: Path | str,
    vibrational_analysis: bool = True,
    coriolis_threshold_cm1: float = 1.0,
) -> ToolAction:
    xyzin = _require_xyzin(project, "rotational analysis")
    _require_sections(project, "rotational analysis", ("BASIC",))
    target = Path(report).expanduser().resolve()
    command = [
        *matrix_command(),
        "rovib",
        "rotational",
        str(xyzin),
        "--out",
        str(target),
        "--coriolis-threshold-cm1",
        str(float(coriolis_threshold_cm1)),
    ]
    _flag(command, "--no-vibrational-analysis", not vibrational_analysis)
    return ToolAction(
        label="Compute rotational constants",
        request=_request(
            project,
            "rotational_spectroscopy",
            tuple(command),
            action="rotational-analysis",
            report=str(target),
            vibrational_analysis=vibrational_analysis,
        ),
        target_xyzin=xyzin,
    )


def rotational_spectrum_action(
    project: MatrixProjectState,
    *,
    csv: Path | str,
    plot: Path | str,
    table: Path | str | None = None,
    j_min: int = 0,
    j_max: int = 30,
    fwhm_mhz: float = 0.0,
) -> ToolAction:
    xyzin = _require_xyzin(project, "rotational spectrum")
    _require_sections(project, "rotational spectrum", ("ROTATIONAL",))
    csv_path = Path(csv).expanduser().resolve()
    plot_path = Path(plot).expanduser().resolve()
    table_path = None if table is None else Path(table).expanduser().resolve()
    if int(j_min) < 0 or int(j_max) < int(j_min):
        raise ValueError("rotational spectrum requires 0 <= J min <= J max")
    command = [
        *matrix_command(),
        "lock",
        "rotor-spectrum",
        str(xyzin),
        "--out",
        str(csv_path),
        "--plot",
        str(plot_path),
        "--j-min",
        str(int(j_min)),
        "--j-max",
        str(int(j_max)),
        "--fwhm-mhz",
        str(float(fwhm_mhz)),
    ]
    if table_path is not None:
        command.extend(("--table", str(table_path)))
    return ToolAction(
        label="Simulate rotational spectrum",
        request=_request(
            project,
            "rotational_spectroscopy",
            tuple(command),
            action="rotational-spectrum",
            csv=str(csv_path),
            plot=str(plot_path),
            table=None if table_path is None else str(table_path),
        ),
        target_xyzin=xyzin,
    )


def lock_operator_manifest_action(
    project: MatrixProjectState,
    *,
    manifest: Path | str,
    audit: Path | str,
    reference_j: int = 4,
) -> ToolAction:
    """Derive the LOCK Studio model tree from the active MATRIX project."""

    xyzin = _require_xyzin(project, "LOCK operator manifest")
    _require_sections(project, "LOCK operator manifest", ("ROTATIONAL",))
    if int(reference_j) < 0:
        raise ValueError("the operator-audit reference J must be nonnegative")
    manifest_path = Path(manifest).expanduser().resolve()
    audit_path = Path(audit).expanduser().resolve()
    command = (
        *matrix_command(),
        "lock",
        "operator-manifest",
        str(xyzin),
        "--out",
        str(manifest_path),
        "--audit",
        str(audit_path),
        "--reference-j",
        str(int(reference_j)),
    )
    return ToolAction(
        label="Compile LOCK operator manifest",
        request=_request(
            project,
            "rotational_spectroscopy",
            command,
            action="lock-operator-manifest",
            manifest=str(manifest_path),
            audit=str(audit_path),
            reference_j=int(reference_j),
        ),
        target_xyzin=xyzin,
    )


def lock_morpheus_handoff_action(
    project: MatrixProjectState,
    *,
    request: Path | str,
    observations: Path | str,
) -> ToolAction:
    """Convert LOCK isotopologue fits into MORPHEUS observations."""

    request_path = Path(request).expanduser().resolve()
    if not request_path.is_file():
        raise FileNotFoundError(f"LOCK-to-MORPHEUS request not found: {request_path}")
    observations_path = Path(observations).expanduser().resolve()
    command = (
        *matrix_command(),
        "lock",
        "morpheus-handoff",
        str(request_path),
        "--out",
        str(observations_path),
    )
    return ToolAction(
        label="Build MORPHEUS observations from LOCK fits",
        request=_request(
            project,
            "rotational_spectroscopy",
            command,
            action="lock-morpheus-handoff",
            handoff_request=str(request_path),
            observations=str(observations_path),
        ),
        target_xyzin=project.xyzin,
    )


def lock_spectral_fit_action(
    project: MatrixProjectState,
    *,
    lines: Path | str,
    vary: str,
    result: Path | str,
    fitted_xyzin: Path | str,
    catalog: Path | str | None = None,
    plot: Path | str | None = None,
    model: Path | str | None = None,
    robust: bool = False,
) -> ToolAction:
    """Run the concise LOCK fit assembled by the KEYMAKER panel."""
    xyzin = _require_xyzin(project, "LOCK spectral fit")
    _require_sections(project, "LOCK spectral fit", ("ROTATIONAL",))
    lines_path = Path(lines).expanduser().resolve()
    if not lines_path.is_file():
        raise FileNotFoundError(f"assigned line table not found: {lines_path}")
    selected = [item for item in re.split(r"[,;\s]+", vary.strip()) if item]
    if not selected:
        raise ValueError("select at least one LOCK parameter to vary")
    result_path = Path(result).expanduser().resolve()
    fitted_path = Path(fitted_xyzin).expanduser().resolve()
    catalog_path = (
        result_path.with_name(f"{result_path.stem}_catalog.csv")
        if catalog is None
        else Path(catalog).expanduser().resolve()
    )


    plot_path = (
        result_path.with_name(f"{result_path.stem}_residuals.svg")
        if plot is None
        else Path(plot).expanduser().resolve()
    )
    command = [
        *matrix_command(),
        "lock",
        "fit",
        str(xyzin),
        str(lines_path),
        "--vary",
        *selected,
        "--out",
        str(result_path),
        "--fitted-xyzin",
        str(fitted_path),
        "--catalog",
        str(catalog_path),
        "--plot",
        str(plot_path),
        "--loss",
        "soft_l1" if robust else "linear",
    ]
    if model is not None and str(model).strip():
        command.extend(("--model", str(Path(model).expanduser().resolve())))
    return ToolAction(
        label="Fit assigned LOCK spectrum",
        request=_request(
            project,
            "rotational_spectroscopy",
            tuple(command),
            action="lock-spectral-fit",
            lines=str(lines_path),
            vary=selected,
            result=str(result_path),
            fitted_xyzin=str(fitted_path),
            catalog=str(catalog_path),
            plot=str(plot_path),
            robust=robust,
        ),
        target_xyzin=fitted_path,
    )


def lock_lam_rotation_action(
    project: MatrixProjectState,
    *,
    surface: Path | str,
    result: Path | str,
    lines: Path | str | None = None,
    j_max: int = 10,
    lam_states: int = 12,
    levels_per_j: int = 128,
    workers: int = 1,
) -> ToolAction:
    """Run a one-to-four-coordinate LOCK surface from KEYMAKER."""
    surface_path = Path(surface).expanduser().resolve()
    if not surface_path.is_file():
        raise FileNotFoundError(f"LOCK LAM surface not found: {surface_path}")
    if min(j_max, lam_states, levels_per_j, workers) < 1:
        raise ValueError("J maximum, LAM states, retained levels, and workers must be positive")
    result_path = Path(result).expanduser().resolve()
    command = [
        *matrix_command(),
        "lock",
        "lam-rotation",
        str(surface_path),
        "--out",
        str(result_path),
        "--j-max",
        str(int(j_max)),
        "--lam-states",
        str(int(lam_states)),
        "--levels-per-j",
        str(int(levels_per_j)),
        "--workers",
        str(int(workers)),
    ]
    lines_path = None
    if lines is not None and str(lines).strip():
        lines_path = Path(lines).expanduser().resolve()
        command.extend(("--lines", str(lines_path)))
    return ToolAction(
        label="Solve LOCK multi-LAM rotation",
        request=_request(
            project,
            "rotational_spectroscopy",
            tuple(command),
            action="lock-lam-rotation",
            surface=str(surface_path),
            result=str(result_path),
            lines=None if lines_path is None else str(lines_path),
            j_max=int(j_max),
            lam_states=int(lam_states),
            levels_per_j=int(levels_per_j),
            workers=int(workers),
        ),
        target_xyzin=project.xyzin,
    )


def lock_qm_seed_action(
    project: MatrixProjectState,
    *,
    seed: Path | str,
    observations: Path | str,
    request: Path | str,
    lam_states: int = 24,
    validation_fraction: float = 0.2,
    workers: int = 1,
) -> ToolAction:
    """Build a predicate-aware LOCK fit request from QM information."""
    seed_path = Path(seed).expanduser().resolve()
    observations_path = Path(observations).expanduser().resolve()
    for label, path in (("QM seed", seed_path), ("assigned observations", observations_path)):
        if not path.is_file():
            raise FileNotFoundError(f"LOCK {label} not found: {path}")
    if lam_states < 1 or workers < 1 or not 0.0 <= validation_fraction < 1.0:
        raise ValueError("LOCK QM refinement needs positive sizes and validation fraction in [0,1)")
    request_path = Path(request).expanduser().resolve()
    command = [
        *matrix_command(), "lock", "qm-seed", str(seed_path), str(observations_path),
        "--out", str(request_path), "--lam-states", str(int(lam_states)),
        "--validation-fraction", str(float(validation_fraction)),
        "--workers", str(int(workers)),
    ]
    return ToolAction(
        label="Build predicate-aware LOCK QM refinement",
        request=_request(
            project, "rotational_spectroscopy", tuple(command), action="lock-qm-seed",
            seed=str(seed_path), observations=str(observations_path), request=str(request_path),
        ),
        target_xyzin=project.xyzin,
    )


def lock_predict_action(
    project: MatrixProjectState,
    *,
    fit_result: Path | str,
    result: Path | str,
    lines: Path | str,
    dipole_debye: Sequence[float],
    temperature_k: float = 300.0,
    n_max: int = 10,
) -> ToolAction:
    """Build an intensity and uncertainty annotated LOCK catalog."""
    source = Path(fit_result).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"LOCK fit result not found: {source}")
    dipole = tuple(float(value) for value in dipole_debye)
    if len(dipole) != 3:
        raise ValueError("LOCK prediction needs three dipole components")
    command = [
        *matrix_command(), "lock", "predict", str(source),
        "--out", str(Path(result).expanduser().resolve()),
        "--csv", str(Path(lines).expanduser().resolve()),
        "--n-max", str(int(n_max)), "--temperature-k", str(float(temperature_k)),
        "--dipole-debye", *(str(value) for value in dipole),
    ]
    return ToolAction(
        label="Build LOCK predictive catalog",
        request=_request(project, "rotational_spectroscopy", tuple(command),
                         action="lock-predict", fit_result=str(source)),
        target_xyzin=project.xyzin,
    )


def lock_fields_action(
    project: MatrixProjectState,
    *,
    result: Path | str,
    lines: Path | str,
    dipole_debye: Sequence[float],
    model: Path | str | None = None,
    electric_field_v_cm: float = 0.0,
    magnetic_field_t: float = 0.0,
    n_max: int = 5,
    temperature_k: float = 10.0,
) -> ToolAction:
    xyzin = _require_xyzin(project, "LOCK field calculation")
    _require_sections(project, "LOCK field calculation", ("ROTATIONAL",))
    dipole = tuple(float(value) for value in dipole_debye)
    if len(dipole) != 3:
        raise ValueError("LOCK field calculation needs three dipole components")
    command = [*matrix_command(), "lock", "fields", str(xyzin)]
    if model is not None and str(model).strip():
        command.append(str(Path(model).expanduser().resolve()))
    command.extend((
        "--out", str(Path(result).expanduser().resolve()),
        "--lines", str(Path(lines).expanduser().resolve()),
        "--dipole-debye", *(str(value) for value in dipole),
        "--electric-field-v-cm", str(float(electric_field_v_cm)),
        "--magnetic-field-t", str(float(magnetic_field_t)),
        "--n-max", str(int(n_max)), "--temperature-k", str(float(temperature_k)),
    ))
    return ToolAction(
        label="Solve LOCK Stark/Zeeman spectrum",
        request=_request(project, "rotational_spectroscopy", tuple(command),
                         action="lock-fields"),
        target_xyzin=xyzin,
    )


def lock_rovibronic_action(
    project: MatrixProjectState,
    *,
    model: Path | str,
    result: Path | str,
    lines: Path | str,
    j_max: float = 10.0,
    temperature_k: float = 100.0,
) -> ToolAction:
    model_path = Path(model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"LOCK rovibronic model not found: {model_path}")
    command = [
        *matrix_command(), "lock", "rovibronic", str(model_path),
        "--out", str(Path(result).expanduser().resolve()),
        "--lines", str(Path(lines).expanduser().resolve()),
        "--j-max", str(float(j_max)), "--temperature-k", str(float(temperature_k)),
    ]
    return ToolAction(
        label="Solve LOCK rovibronic spectrum",
        request=_request(project, "rotational_spectroscopy", tuple(command),
                         action="lock-rovibronic", model=str(model_path)),
        target_xyzin=project.xyzin,
    )


def lock_variational_rovibronic_action(
    project: MatrixProjectState,
    *,
    model: Path | str,
    result: Path | str,
    j_min: float,
    j_max: float,
    levels_per_block: int | None = None,
) -> ToolAction:
    """Build the KEYMAKER request for the common variational LOCK model."""
    model_path = Path(model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"LOCK variational rovibronic model not found: {model_path}")
    command = [
        *matrix_command(), "lock", "variational-rovibronic", str(model_path),
        "--out", str(Path(result).expanduser().resolve()),
        "--j-min", str(float(j_min)), "--j-max", str(float(j_max)),
    ]
    if levels_per_block is not None:
        if int(levels_per_block) < 1:
            raise ValueError("levels_per_block must be positive")
        command.extend(("--levels-per-block", str(int(levels_per_block))))
    return ToolAction(
        label="Solve variational LOCK rovibronic levels",
        request=_request(
            project,
            "rotational_spectroscopy",
            tuple(command),
            action="lock-variational-rovibronic",
            model=str(model_path),
        ),
        target_xyzin=project.xyzin,
    )


def lock_effective_fit_action(
    project: MatrixProjectState,
    *,
    model: Path | str,
    fit_request: Path | str,
    result: Path | str,
    fitted_model: Path | str,
) -> ToolAction:
    model_path = Path(model).expanduser().resolve()
    request_path = Path(fit_request).expanduser().resolve()
    for label, path in (("effective model", model_path), ("fit request", request_path)):
        if not path.is_file():
            raise FileNotFoundError(f"LOCK {label} not found: {path}")
    command = [
        *matrix_command(), "lock", "fit-effective", str(model_path), str(request_path),
        "--out", str(Path(result).expanduser().resolve()),
        "--fitted-model", str(Path(fitted_model).expanduser().resolve()),
    ]
    return ToolAction(
        label="Fit LOCK effective Hamiltonian",
        request=_request(project, "rotational_spectroscopy", tuple(command),
                         action="lock-effective-fit", model=str(model_path)),
        target_xyzin=project.xyzin,
    )


def vibrational_spectrum_action(
    project: MatrixProjectState,
    *,
    csv: Path | str,
    plot: Path | str,
    observable: str = "IR",
    source: str = "harmonic",
    fwhm_cm1: float = 10.0,
) -> ToolAction:
    xyzin = _require_xyzin(project, "vibrational spectrum")
    _require_sections(project, "vibrational spectrum", ("VIBRATIONAL",))
    csv_path = Path(csv).expanduser().resolve()
    plot_path = Path(plot).expanduser().resolve()
    command = (
        *matrix_command(),
        "rovib",
        "vib-spectrum",
        str(xyzin),
        "--observable",
        observable.upper(),
        "--source",
        source.lower(),
        "--csv",
        str(csv_path),
        "--plot",
        str(plot_path),
        "--fwhm-cm1",
        str(float(fwhm_cm1)),
    )
    return ToolAction(
        label="Build vibrational spectrum",
        request=_request(
            project,
            "vibrational_spectroscopy",
            command,
            action="vibrational-spectrum",
            csv=str(csv_path),
            plot=str(plot_path),
            observable=observable.upper(),
            source=source.lower(),
        ),
    )


def thermochemistry_action(project: MatrixProjectState, *, report: Path | str) -> ToolAction:
    xyzin = _require_xyzin(project, "thermochemistry")
    _require_sections(project, "thermochemistry", ("BASIC",))
    target = Path(report).expanduser().resolve()
    return ToolAction(
        label="Compute thermochemistry",
        request=_request(
            project,
            "thermochemistry_kinetics",
            (*matrix_command(), "thermo", str(xyzin), "--out", str(target)),
            action="thermochemistry",
            report=str(target),
        ),
        target_xyzin=xyzin,
    )


def vibrational_dos_action(
    project: MatrixProjectState,
    *,
    out: Path | str,
    q_out: Path | str,
    number_out: Path | str,
    vmax: int = 6,
    emax_cm1: float = 8000.0,
    bin_cm1: float = 50.0,
) -> ToolAction:
    xyzin = _require_xyzin(project, "vibrational state counting")
    _require_sections(project, "vibrational state counting", ("VIBRATIONAL",))
    paths = tuple(Path(value).expanduser().resolve() for value in (out, q_out, number_out))
    command = (
        *matrix_command(),
        "rovib",
        "dos",
        str(xyzin),
        "--out",
        str(paths[0]),
        "--q-out",
        str(paths[1]),
        "--number-out",
        str(paths[2]),
        "--vmax",
        str(int(vmax)),
        "--emax",
        str(float(emax_cm1)),
        "--bin-cm1",
        str(float(bin_cm1)),
    )
    return ToolAction(
        label="Count vibrational states",
        request=_request(project, "thermochemistry_kinetics", command, action="vibrational-dos"),
    )


def rovibrational_dos_action(
    project: MatrixProjectState,
    *,
    out: Path | str,
    rot_out: Path | str,
    q_out: Path | str,
    number_out: Path | str,
) -> ToolAction:
    xyzin = _require_xyzin(project, "rovibrational state counting")
    _require_sections(project, "rovibrational state counting", ("ROTATIONAL", "VIBRATIONAL"))
    paths = tuple(Path(value).expanduser().resolve() for value in (out, rot_out, q_out, number_out))
    command = (
        *matrix_command(),
        "rovib",
        "dos-rovib",
        str(xyzin),
        "--out",
        str(paths[0]),
        "--rot-out",
        str(paths[1]),
        "--q-out",
        str(paths[2]),
        "--number-out",
        str(paths[3]),
    )
    return ToolAction(
        label="Count rovibrational states",
        request=_request(project, "thermochemistry_kinetics", command, action="rovibrational-dos"),
    )


def single_reaction_kinetics_action(
    project: MatrixProjectState,
    *,
    transition_state_xyzin: Path | str,
    reactant_dos: Path | str,
    transition_state_dos: Path | str,
    barrier_cm1: float,
    rrkm_out: Path | str,
    manifest: Path | str,
    report: Path | str,
    path_degeneracy: float = 1.0,
    tunneling: str = "none",
    imaginary_frequency_cm1: float | None = None,
) -> ToolAction:
    reactant = _require_xyzin(project, "single-reaction TST/RRKM")
    _require_sections(project, "single-reaction TST/RRKM", ("VIBRATIONAL",))
    ts = Path(transition_state_xyzin).expanduser().resolve()
    reactant_dos_path = Path(reactant_dos).expanduser().resolve()
    ts_dos_path = Path(transition_state_dos).expanduser().resolve()
    for label, path in (
        ("transition-state xyzin", ts),
        ("reactant DOS", reactant_dos_path),
        ("transition-state DOS", ts_dos_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    command = [
        *matrix_command(),
        "kinetics",
        "single",
        str(reactant),
        str(ts),
        "--reactant-dos",
        str(reactant_dos_path),
        "--ts-dos",
        str(ts_dos_path),
        "--barrier-cm1",
        str(float(barrier_cm1)),
        "--path-degeneracy",
        str(float(path_degeneracy)),
        "--tunneling",
        tunneling,
        "--rrkm-out",
        str(Path(rrkm_out).expanduser().resolve()),
        "--manifest",
        str(Path(manifest).expanduser().resolve()),
        "--report",
        str(Path(report).expanduser().resolve()),
    ]
    if imaginary_frequency_cm1 is not None:
        command.extend(("--imaginary-frequency-cm1", str(float(imaginary_frequency_cm1))))
    return ToolAction(
        label="Run single-reaction TST/RRKM",
        request=_request(
            project,
            "thermochemistry_kinetics",
            tuple(command),
            action="single-reaction-tst-rrkm",
            transition_state=str(ts),
            barrier_cm1=barrier_cm1,
        ),
        target_xyzin=reactant,
    )


def bane_action(project: MatrixProjectState, *, branch: str, request, output) -> ToolAction:
    branch = str(branch).upper()
    if branch not in {"A", "B", "N"}:
        raise ValueError("BANE branch must be A, B or N")
    source = Path(request).expanduser().resolve()
    target = Path(output).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"BANE input not found: {source}")
    if source == target:
        raise ValueError("BANE requires a separate output")
    return ToolAction(
        label=f"Run BANE-{branch}",
        request=_request(project, "bane", (*matrix_command(), "bane", branch,
            str(source), str(target)), branch=branch, input_request=str(source)),
        target_xyzin=project.xyzin,
    )


def _request(
    project: MatrixProjectState,
    tool: str,
    command: tuple[str, ...],
    *,
    xyzin: Path | None = None,
    **parameters: object,
) -> JobRequest:
    return JobRequest(
        tool=tool,
        command=command,
        workspace=project.workspace,
        xyzin=xyzin or project.xyzin,
        cwd=Path.cwd(),
        environment=_checkout_environment(),
        parameters=parameters,
    )


def _require_xyzin(project: MatrixProjectState, action: str) -> Path:
    if project.xyzin is None:
        raise ValueError(f"{action} needs an open MATRIX xyzin project")
    return project.xyzin


def _require_sections(project: MatrixProjectState, action: str, required: Sequence[str]) -> None:
    missing = tuple(section for section in required if section not in project.sections)
    if missing:
        raise ValueError(f"{action} needs sections: {', '.join(missing)}")


def _flag(command: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        command.append(flag)


def _checkout_environment() -> dict[str, str]:
    """Keep nested GUI subprocesses importable when running from a source checkout."""

    candidate = Path(__file__).resolve().parents[4]
    if not (candidate / "packages").is_dir() or not (candidate / "VERSION").is_file():
        return {}
    sources = tuple(str(path) for path in sorted((candidate / "packages").glob("*/src")))
    existing = os.environ.get("PYTHONPATH", "")
    values = (*sources, *((existing,) if existing else ()))
    value = os.pathsep.join(values)
    return {"PYTHONPATH": value}


def lock_assignment_workflow_action(project, *, configuration, surface, output, mode="assign"):
    """Run native assignment/profile workflows through the normal job queue."""
    if mode not in {"assign", "profile-fit"}:
        raise ValueError("unsupported LOCK workflow")
    if not str(output).strip():raise ValueError("select an output artifact")
    config_path=Path(configuration).expanduser().resolve()
    surface_path=Path(surface).expanduser().resolve()
    if not config_path.is_file() or not surface_path.is_file():
        raise FileNotFoundError("existing workflow configuration and native surface required")
    output_path=Path(output).expanduser().resolve()
    if output_path in {config_path,surface_path}:raise ValueError("output must differ from workflow inputs")
    command=[*matrix_command(),"lock",mode,str(config_path),"--surface",str(surface_path),"--out",str(output_path)]
    if mode=="assign":command.extend(["--checkpoint",str(output_path.with_suffix(".checkpoint.npz"))])
    return ToolAction(label="LOCK " + mode, request=_request(project,"rotational_spectroscopy",tuple(command),
        action="lock-"+mode,configuration=str(config_path),surface=str(surface_path),result=str(output_path)))
