"""Run an existing MATRIX scientific workflow from a KEYMAKER request."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import numpy as np

from .actions import oracle_import_action, smith_build_action
from .atomic_io import atomic_json_write
from .inspectors import inspect_oracle, inspect_smith
from .jobs import JobStatus, MatrixJobRunner
from .project import open_matrix_project
from .keymaker_exploitation import run_exploitation
from .keymaker_check import run_check
from matrix_chem import read_xyz
from matrix_oracle import (
    propose_lcb26_geometry,
    propose_lcb26_perception,
)


def _input_path(inputs: list[dict[str, object]], role: str) -> Path | None:
    for item in inputs:
        if item.get("role") != role or not item.get("path"):
            continue
        path = Path(str(item["path"])).expanduser().resolve()
        if path.is_file():
            return path
    return None


def _write_result(
    result_path: Path,
    *,
    message: str,
    outputs: list[dict[str, str]],
    options: dict[str, object],
    status: str = "complete",
) -> None:
    atomic_json_write(
        result_path,
        {
            "schema": "matrix.keymaker.menu_result.v1",
            "menu": "perception",
            "status": status,
            "message": message,
            "outputs": outputs,
            "options": options,
        },
        ensure_ascii=False,
    )


def _run_action(action, *, timeout: float = 3600.0) -> None:
    runner = MatrixJobRunner(max_workers=1)
    try:
        record = runner.wait(runner.submit(action.request).job_id, timeout=timeout)
    finally:
        runner.shutdown()
    if record.status != JobStatus.COMPLETE:
        detail = record.log_path.read_text(encoding="utf-8", errors="replace").strip()
        raise RuntimeError(detail or record.message or f"{action.label} failed")


def _run_oracle(
    request_path: Path,
    result_path: Path,
    inputs: list[dict[str, object]],
    options: dict[str, object],
) -> int:
    source = _input_path(inputs, "system_geometry")
    if source is None:
        raise FileNotFoundError("KEYMAKER perception has no readable molecular geometry")

    project = open_matrix_project(workdir=request_path.parent / "oracle-project")
    stem = request_path.parent.name
    xyzin = project.workspace.outputs / f"{stem}.xyzin"
    oracle_report = project.workspace.reports / "oracle-analysis.json"
    human_report = project.workspace.reports / "oracle-analysis.txt"
    topology = project.workspace.reports / "oracle-topology.json"
    symmetry_distance = (
        5.0e-2
        if any(str(item.get("source_type", "")).strip().upper() == "SMILES" for item in inputs)
        else 1.0e-3
    )
    cartesian_decision = str(options.get("cartesian_symmetry_decision", "inspect")).strip().casefold()
    if cartesian_decision not in {"inspect", "apply", "retain"}:
        raise ValueError("invalid Cartesian symmetry decision")
    tank_outputs: list[dict[str, str]] = []
    tank_root = _resolve_lcb26_root(options)
    if tank_root is not None:
        tank_perception = project.workspace.reports / "tank-perception-proposal.json"
        perception_payload = propose_lcb26_perception(
            read_xyz(source),
            lcb26_root=tank_root,
        )
        atomic_json_write(tank_perception, perception_payload, ensure_ascii=False)
        tank_outputs.append({"role": "tank_perception", "path": str(tank_perception)})
        smiles = _constitutional_smiles(inputs)
        geometry_requested = bool(
            options.get("geometry_from_lcb26", options.get("propose_geometry", False))
        )
        if geometry_requested and smiles:
            tank_geometry = project.workspace.outputs / f"{stem}.tank.xyz"
            tank_geometry_report = project.workspace.reports / "tank-geometry-proposal.json"
            geometry_payload = propose_lcb26_geometry(
                smiles,
                tank_geometry,
                lcb26_root=tank_root,
            )
            atomic_json_write(tank_geometry_report, geometry_payload, ensure_ascii=False)
            tank_outputs.extend(
                [
                    {"role": "tank_geometry_proposal", "path": str(tank_geometry)},
                    {"role": "tank_geometry_report", "path": str(tank_geometry_report)},
                ]
            )
    _run_action(
        oracle_import_action(
            project,
            source,
            xyzin,
            source_kind="auto",
            report=oracle_report,
            human_report=human_report,
            topology_snapshot=topology,
            symmetry_distance=symmetry_distance,
            cartesian_symmetrization=cartesian_decision,
        )
    )
    snapshot = inspect_oracle(xyzin)
    verified = open_matrix_project(xyzin, workdir=project.workspace.root)
    required = {
        "BASIC",
        "SYMMETRY",
        "TOPOLOGY",
        "SYNTHONS",
        "PRIMITIVES",
        "ORACLE_SONIC_CONTRACT",
    }
    missing = sorted(required - set(verified.sections))
    if missing:
        raise RuntimeError(f"ORACLE output lacks sections: {', '.join(missing)}")
    if snapshot.atoms < 1 or not snapshot.point_group or not snapshot.primitives:
        raise RuntimeError("ORACLE output failed the topology/PIC inspection gate")

    report_payload = json.loads(oracle_report.read_text(encoding="utf-8"))
    geometry_report = dict(report_payload.get("geometry", {}))
    awaiting_confirmation = (
        geometry_report.get("projection_status") == "AWAITING_USER_CONFIRMATION"
    )
    required_threshold = geometry_report.get(
        "symmetrization_required_threshold_angstrom"
    )
    if awaiting_confirmation:
        message = (
            f"ORACLE found quasi-{snapshot.point_group} symmetry. Cartesian coordinates "
            f"require a threshold of {float(required_threshold):.6g} A for symmetrization. "
            "Choose whether to symmetrize them."
        )
    else:
        message = (
            f"ORACLE verified {snapshot.atoms} atoms, {len(snapshot.bonds)} bonds and "
            f"{len(snapshot.rings)} rings. Point group: {snapshot.point_group}. "
            "Choose whether SMITH should symmetrize the SONIC coordinates."
        )
    _write_result(
        result_path,
        message=message,
        outputs=[
            {"role": "oracle_geometry", "path": str(xyzin)},
            {"role": "oracle_report", "path": str(oracle_report)},
            {"role": "oracle_human_report", "path": str(human_report)},
            {"role": "oracle_topology", "path": str(topology)},
            *tank_outputs,
        ],
        options=options,
        status="blocked" if awaiting_confirmation else "complete",
    )
    return 0


def _resolve_lcb26_root(options: dict[str, object]) -> Path | None:
    candidates = []
    configured = str(options.get("lcb26_root", "")).strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    matrix_home = str(os.environ.get("MATRIX_HOME", "")).strip()
    if matrix_home:
        candidates.append(Path(matrix_home).expanduser() / "data" / "lcb26")
    candidates.append(Path.cwd() / "data" / "lcb26")
    candidates.append(Path(__file__).resolve().parents[4] / "data" / "lcb26")
    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / "enriched" / "index.json").is_file():
            return resolved
    return None


def _constitutional_smiles(inputs: list[dict[str, object]]) -> str | None:
    for item in inputs:
        if str(item.get("source_type", "")).strip().upper() != "SMILES":
            continue
        direct = str(item.get("constitutional_source", "")).strip()
        if direct:
            return direct
        source_path = str(item.get("source_path", "")).strip()
        if source_path:
            path = Path(source_path).expanduser()
            if path.is_file():
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    return text
    return None


def _run_smith(
    request_path: Path,
    result_path: Path,
    inputs: list[dict[str, object]],
    options: dict[str, object],
) -> int:
    oracle_geometry = _input_path(inputs, "oracle_geometry")
    if oracle_geometry is None:
        raise FileNotFoundError("SMITH requires the verified ORACLE geometry")
    oracle_report = _input_path(inputs, "oracle_report")
    if oracle_report is None:
        raise FileNotFoundError("SMITH requires the ORACLE Cartesian symmetry report")
    oracle_payload = json.loads(oracle_report.read_text(encoding="utf-8"))
    projection_status = str(
        dict(oracle_payload.get("geometry", {})).get("projection_status", "")
    )
    if projection_status == "AWAITING_USER_CONFIRMATION":
        raise RuntimeError(
            "SMITH cannot start before the Cartesian symmetry decision is recorded"
        )
    effective_point_group = str(
        dict(oracle_payload.get("geometry", {})).get("point_group", "C1")
    ).strip()

    project_root = request_path.parent / "smith-project"
    project = open_matrix_project(workdir=project_root)
    xyzin = project.workspace.outputs / f"{request_path.parent.name}.xyzin"
    shutil.copy2(oracle_geometry, xyzin)
    project = open_matrix_project(xyzin, workdir=project_root)
    if "ORACLE_SONIC_CONTRACT" not in project.sections:
        raise RuntimeError("SMITH requires the frozen ORACLE-owned ONIC contract")
    diagnostics = project.workspace.outputs / f"{xyzin.stem}_sonic"
    geometry_has_symmetry = effective_point_group.upper() not in {"", "C1", "UNKNOWN"}
    symmetrize = bool(options.get("symmetrize_sonic", False)) and geometry_has_symmetry
    orientation = str(options.get("onic_orientation", "SONIC")).strip().upper()
    _run_action(
        smith_build_action(
            project,
            symmetrize=symmetrize,
            sycart=True,
            onic_orientation=orientation,
            oracle_contract=True,
            diagnostics_directory=diagnostics,
        )
    )
    snapshot = inspect_smith(xyzin)
    diagnostics_manifest = diagnostics / "sonic_diagnostics.json"
    coordinate_report = diagnostics / "sonic_coordinates.txt"
    aggregate_trajectory = diagnostics / "sonic_motions.xyz"
    for path, label in (
        (diagnostics_manifest, "SMITH diagnostics manifest"),
        (coordinate_report, "SMITH coordinate report"),
        (aggregate_trajectory, "SMITH aggregate trajectory"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    diagnostics_payload = json.loads(diagnostics_manifest.read_text(encoding="utf-8"))
    if not snapshot.ready or snapshot.rank != snapshot.target_rank:
        raise RuntimeError(
            f"SMITH rank gate failed: rank={snapshot.rank}, target={snapshot.target_rank}"
        )
    if int(diagnostics_payload.get("coordinate_count", -1)) != len(snapshot.gics):
        raise RuntimeError("SMITH diagnostics do not cover every SONIC coordinate")
    if symmetrize and any(not row[3] or row[3] == "UNASSIGNED" for row in snapshot.gics):
        raise RuntimeError("SMITH did not assign a symmetry species to every SONIC coordinate")

    outputs = [{"role": "system_geometry", "path": str(xyzin)}]
    for role in ("oracle_report", "oracle_human_report", "oracle_topology"):
        path = _input_path(inputs, role)
        if path is not None:
            outputs.append({"role": role, "path": str(path)})
    outputs.extend(
        (
            {"role": "sonic_diagnostics", "path": str(diagnostics_manifest)},
            {"role": "sonic_coordinate_report", "path": str(coordinate_report)},
            {"role": "sonic_trajectory", "path": str(aggregate_trajectory)},
        )
    )
    qualifier = "symmetrized" if symmetrize else "non-symmetrized"
    _write_result(
        result_path,
        message=(
            f"SMITH verified {len(snapshot.gics)} {qualifier} independent SONIC coordinates "
            f"(rank {snapshot.rank}/{snapshot.target_rank})."
        ),
        outputs=outputs,
        options=options,
    )
    return 0


def _run_tunneling(request_path: Path) -> int:
    """Run the compact Meyer-Caminati request exposed by KEYMAKER."""

    from matrix_dvr import TunnelingRequest, run_tunneling_request

    request = json.loads(request_path.read_text(encoding="utf-8"))
    result_path = _resolve_request_path(request_path.parent, request["expected_result"])
    inputs = [dict(item) for item in request.get("inputs", [])]
    options = dict(request.get("options", {}))
    if str(options.get("scan_mode", "")).strip().casefold() in {"qim", "qim-link", "transition-vector"}:
        from matrix_chem.xyzin_geometry import read_xyzin_geometry
        from matrix_chem import atomic_mass
        from matrix_chem.topology.elements import atomic_number
        from matrix_link import (
            TransitionVectorContract,
            build_qim_contract_from_transition_state,
            convert_path_direction,
            create_resident_calculator,
            mass_weighted_path_distances,
            optimize_constrained_qim,
            qim_contract_from_link_transition_state_artifact,
            write_constrained_qim_result,
        )
        geometry_path = options.get("reference_xyzin") or next(
            (item.get("path") for item in inputs if item.get("role") in {"oracle_geometry", "oracle_xyzin", "reference_geometry"}), None
        )
        if not geometry_path:
            raise ValueError("KEYMAKER Q_im mode requires reference_xyzin")
        geometry_path = _resolve_request_path(request_path.parent, geometry_path)
        geometry = read_xyzin_geometry(geometry_path)
        masses = np.asarray([atomic_mass(atomic_number(atom)) for atom in geometry.atoms], dtype=float)
        from matrix_chem import cartesian_operation_matrix, read_molecular_symmetry
        oracle_symmetry = read_molecular_symmetry(geometry_path)
        oracle_actions = {
            operation.label: cartesian_operation_matrix(operation.rotation, tuple(int(atom) - 1 for atom in operation.permutation), natoms=len(geometry.atoms))
            for operation in oracle_symmetry.operations
        }
        output = _resolve_request_path(request_path.parent, options.get("output_directory", request_path.parent / "qim-results"))
        backend = str(options.get("backend", "matrix_gfn2"))
        session = create_resident_calculator(backend, geometry.atoms, geometry.coordinates_angstrom, charge=int(options.get("charge", 0)), multiplicity=int(options.get("multiplicity", 1)), processors=int(options.get("workers", 1)))
        q_values = tuple(float(value) for value in options.get("q_values", (-1.0, -0.5, 0.0, 0.5, 1.0)))
        transition_artifact = options.get("transition_state_handoff") or next(
            (item.get("path") for item in inputs if item.get("role") in {"link_transition_state", "link_transition_state_hessian"}), None
        )
        raw_vector = options.get("transition_vector")
        if transition_artifact:
            contract = qim_contract_from_link_transition_state_artifact(
                _resolve_request_path(request_path.parent, transition_artifact), masses, q_values,
                reference_coordinates_angstrom=geometry.coordinates_angstrom,
                oracle_point_group=oracle_symmetry.point_group, oracle_symmetry_actions=oracle_actions,
            )
        elif options.get("transition_hessian"):
            hessian = np.asarray(json.loads(_resolve_request_path(request_path.parent, options["transition_hessian"]).read_text(encoding="utf-8")), dtype=float)
            contract = build_qim_contract_from_transition_state(
                hessian, masses, q_values,
                reference_coordinates_angstrom=geometry.coordinates_angstrom,
                imaginary_frequency_cm1=(None if options.get("imaginary_frequency") is None else float(options["imaginary_frequency"])),
                oracle_point_group=oracle_symmetry.point_group, oracle_symmetry_actions=oracle_actions,
            )
        elif raw_vector is not None:
            vector = convert_path_direction(np.asarray(raw_vector, dtype=float), representation=str(options.get("coordinate_representation", "cartesian")), internal_to_cartesian=(np.asarray(options["internal_to_cartesian"], dtype=float) if options.get("internal_to_cartesian") is not None else None))
            contract = TransitionVectorContract(vector / np.linalg.norm(vector), float(options.get("imaginary_frequency", 0.0)))
        else:
            raise ValueError("KEYMAKER Q_im mode requires a LINK transition-state handoff")
        result = optimize_constrained_qim(
            session, geometry.coordinates_angstrom, contract, q_values,
            max_iterations=int(options.get("max_iterations", 200)), gradient_tolerance=float(options.get("gradient_tolerance", 1.0e-5)),
            trust_radius=float(options.get("trust_radius", 0.35)), checkpoint_path=output / "qim-checkpoint.json",
            sample_dipole=bool(options.get("sample_dipole", backend == "matrix_gfn2")),
            symmetry_actions=oracle_actions,
        )
        generated = write_constrained_qim_result(output / "qim_path_result.json", result)
        distances = mass_weighted_path_distances([point.coordinates_angstrom for point in result.points], masses)
        lock_surface = None
        if not isinstance(contract, TransitionVectorContract):
            from matrix_rovib import rectilinear_tunneling_surface_from_qim_result, write_lam_rotation_surface
            lock_surface = output / "qim_lock_surface.npz"
            write_lam_rotation_surface(lock_surface, rectilinear_tunneling_surface_from_qim_result(result))
        atomic_json_write(result_path, {"schema": "matrix.keymaker.tunneling_result.v4", "menu": "tunneling", "status": "complete", "scan_mode": "qim-link", "coordinate_representation": "mass_normalized_qim", "result": str(generated), "lock_surface": None if lock_surface is None else str(lock_surface), "mass_weighted_distances": distances.tolist()}, ensure_ascii=False)
        return 0
    if str(options.get("scan_mode", "")).strip().casefold() in {"esalc", "sonic"}:
        from matrix_dvr import ESALCScanRequest, run_esalc_scan

        oracle = options.get("oracle_xyzin") or next(
            (item.get("path") for item in inputs if item.get("role") in {"oracle_geometry", "oracle_xyzin"}),
            None,
        )
        coordinates = tuple(
            str(item)
            for item in options.get(
                "esalc_coordinates", options.get("sonic_coordinates", ())
            )
        )
        if not oracle or not coordinates:
            raise ValueError(
                "KEYMAKER ESALC tunneling requires oracle_xyzin and esalc_coordinates"
            )
        outdir = _resolve_request_path(
            request_path.parent,
            options.get("output_directory", request_path.parent / "tunneling-results"),
        )
        generated = run_esalc_scan(
            ESALCScanRequest(
                repo_root=Path(__file__).resolve().parents[4],
                oracle_xyzin=_resolve_request_path(request_path.parent, oracle),
                coordinates=coordinates,
                outdir=outdir,
                backend=str(options.get("backend", "matrix_gfn2")),
                charge=int(options.get("charge", 0)),
                multiplicity=int(options.get("multiplicity", 1)),
                step=float(options.get("step", 0.10)),
                points_each_side=int(options.get("points_each_side", 6)),
                workers=int(options.get("workers", 1)),
                execution_backend=str(options.get("execution_backend", "auto")),
                multimode=bool(options.get("multimode", False)),
                resume=bool(options.get("resume", True)),
                adaptive=bool(options.get("adaptive", False)),
                interpolation_factor=int(options.get("interpolation_factor", 1)),
                vibin=(
                    _resolve_request_path(request_path.parent, options["vibin"])
                    if options.get("vibin") else None
                ),
                remote_host=(str(options["remote_host"]) if options.get("remote_host") else None),
                multimode_surface=(
                    _resolve_request_path(request_path.parent, options["multimode_surface"])
                    if options.get("multimode_surface") else None
                ),
            )
        )
        atomic_json_write(
            result_path,
            {"schema": "matrix.keymaker.tunneling_result.v2", "menu": "tunneling",
             "status": "complete", "scan_mode": "sonic", "result": str(generated)},
            ensure_ascii=False,
        )
        return 0
    source = next(
        (
            _resolve_request_path(request_path.parent, item["path"])
            for item in inputs
            if item.get("role") in {"tunneling_path", "scan_path", "gaussian_log"}
            and item.get("path")
        ),
        None,
    )
    if source is None or not source.is_file():
        raise FileNotFoundError("KEYMAKER tunneling requires a readable Gaussian path/log")
    outdir = _resolve_request_path(
        request_path.parent,
        options.get("output_directory", request_path.parent / "tunneling-results"),
    )
    tunneling = TunnelingRequest(
        repo_root=Path(__file__).resolve().parents[4],
        input_path=source,
        outdir=outdir,
        figdir=outdir / "figures",
        prefix=str(options.get("prefix", "meyer_caminati_tunneling")),
        boundary=str(options.get("boundary", "periodic")),
        solver=str(options.get("solver", "fourier")),
        levels=int(options.get("levels", 12)),
        workers=int(options.get("workers", 1)),
        compute_rotconst=bool(options.get("rotational_constants", True)),
        label_cremer_pople=bool(options.get("cremer_pople_labels", True)),
        oracle_xyzin=(
            _resolve_request_path(request_path.parent, options["oracle_xyzin"])
            if options.get("oracle_xyzin")
            else None
        ),
        esalc_coordinates=tuple(
            str(item)
            for item in options.get(
                "esalc_coordinates", options.get("sonic_coordinates", ())
            )
        ),
    )
    timeout_value = options.get("timeout")
    generated = run_tunneling_request(
        tunneling,
        timeout=None if timeout_value in (None, "") else float(timeout_value),
    )
    payload = json.loads(generated.read_text(encoding="utf-8"))
    outputs = list(payload.get("files", []))
    outputs.append({"role": "tunneling_result", "path": str(generated)})
    atomic_json_write(
        result_path,
        {
            "schema": "matrix.keymaker.tunneling_result.v1",
            "menu": "tunneling",
            "status": payload.get("status", "complete"),
            "message": "Meyer-Caminati tunneling analysis completed.",
            "input": str(source),
            "levels": payload.get("levels", []),
            "splittings": payload.get("splittings", []),
            "expectations": payload.get("expectations", []),
            "rotational_fit_parameters": payload.get("rotational_fit_parameters", []),
            "plots": payload.get("plots", {}),
            "sonic": payload.get("sonic"),
            "outputs": outputs,
            "summary": payload.get("summary", []),
        },
        ensure_ascii=False,
    )
    return 0


def _resolve_request_path(base: Path, value: object) -> Path:
    candidate = Path(str(value)).expanduser()
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


def _run_perception(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    result_path = Path(str(request["expected_result"])).expanduser().resolve()
    inputs = [dict(item) for item in request.get("inputs", [])]
    options = dict(request.get("options", {}))
    phase = str(options.get("phase", "oracle")).strip().casefold()
    if phase == "oracle":
        return _run_oracle(request_path, result_path, inputs, options)
    if phase == "smith":
        return _run_smith(request_path, result_path, inputs, options)
    raise ValueError(f"unsupported KEYMAKER perception phase: {phase}")


def main() -> int:
    request = Path(os.environ["MATRIX_KEYMAKER_REQUEST"]).expanduser().resolve()
    payload = json.loads(request.read_text(encoding="utf-8"))
    menu = str(payload.get("menu", "")).strip().casefold()
    if menu == "perception":
        return _run_perception(request)
    if menu == "exploitation":
        return run_exploitation(request)
    if menu == "check":
        return run_check(request)
    if menu == "tunneling":
        return _run_tunneling(request)
    raise ValueError(f"unsupported built-in KEYMAKER menu: {menu}")


if __name__ == "__main__":
    raise SystemExit(main())
