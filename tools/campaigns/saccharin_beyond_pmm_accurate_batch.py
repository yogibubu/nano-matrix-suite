#!/usr/bin/env python3
"""Run the accurate saccharin/DMSO Beyond-PMM controls through KEYMAKER.

The batch contains every electronically certified representative and the
chronological controls that were excluded from adaptive splitting.  Gaussian
jobs are descendants of one exact KEYMAKER authorization; direct execution
without its authorization bundle is rejected by ``matrix_gaussian``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

from matrix_apoc import StateFingerprint, StateMatch, match_state_fingerprints
from matrix_core import CalculationResources, authorize_calculation_launch
from matrix_gaussian import (
    gaussian_completed_normally,
    gaussian_state_fingerprint_data,
    run_gaussian_job,
)
from matrix_gui.calculation_gateway import (
    authorize_gateway_environment,
    prepare_gateway_command,
)
from matrix_gui.keymaker_operations import launch_background_job
from matrix_gfn2 import (
    GFN2Calculator,
    build_projected_charge_tda_reference,
    evaluate_projected_charge_tda,
    grimme_xtb_stda,
)


BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988
SOLUTE_ATOMS = 17
DMSO_SITES = 4
DMSO_CHARGES = np.asarray((0.139, -0.459, 0.160, 0.160), dtype=float)
GAUSSIAN_ROUTE_TEMPLATE = "#p B3LYP/6-31+G* TDA=(Singlets,NStates={roots}) Charge"
# Population leaders, difficult/low-overlap basins, and small high-residual
# boundary clusters.  Every selected cluster has at least two untouched
# chronological controls, so no training member is reused as validation data.
DEFAULT_PILOT_CLUSTERS = (18, 3, 21, 22, 5, 17, 56, 7, 10, 34)
EXCITED_RE = re.compile(
    r"Excited State\s+(?P<root>\d+):.*?"
    r"(?P<energy>[-+]?\d+(?:\.\d+)?)\s+eV.*?"
    r"f=(?P<osc>[-+]?\d+(?:\.\d+)?(?:[DEde][-+]?\d+)?)"
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _gaussian_input(
    elements: tuple[str, ...],
    frame_bohr: np.ndarray,
    *,
    title: str,
    threads: int,
    memory_gb: float,
    computed_roots: int,
) -> str:
    coordinates = np.asarray(frame_bohr, dtype=float) * BOHR_TO_ANGSTROM
    solvent = coordinates[SOLUTE_ATOMS:].reshape(-1, DMSO_SITES, 3)
    lines = [
        f"%mem={memory_gb:g}GB",
        f"%nprocshared={threads}",
        "%chk=state.chk",
        GAUSSIAN_ROUTE_TEMPLATE.format(roots=int(computed_roots)),
        "",
        title,
        "",
        "0 1",
    ]
    for element, position in zip(elements, coordinates[:SOLUTE_ATOMS], strict=True):
        lines.append(
            f"{element:<2} {position[0]: .10f} {position[1]: .10f} {position[2]: .10f}"
        )
    lines.append("")
    for molecule in solvent:
        for charge, position in zip(DMSO_CHARGES, molecule, strict=True):
            lines.append(
                f"{position[0]: .10f} {position[1]: .10f} "
                f"{position[2]: .10f} {charge: .8f}"
            )
    return "\n".join(lines) + "\n\n"


def prepare(args: argparse.Namespace) -> int:
    run = args.run_directory.expanduser().resolve()
    certificate = args.certificate_directory.expanduser().resolve()
    output = args.output.expanduser().resolve()
    target_roots = int(args.target_roots)
    computed_roots = int(args.computed_roots)
    if target_roots < 1:
        raise ValueError("the target root count must be positive")
    if computed_roots < target_roots:
        raise ValueError("computed roots cannot be fewer than target roots")
    with np.load(run / "mifune-trajectory.npz", allow_pickle=False) as archive:
        frames = np.asarray(archive["frames_bohr"], dtype=float)
        boundary_signature = str(archive["boundary_signature"].item())
    with np.load(run / "mifune-initial-state.npz", allow_pickle=False) as archive:
        elements = tuple(str(value) for value in archive["elements"][:SOLUTE_ATOMS])
    with np.load(certificate / "certification.arrays.npz", allow_pickle=False) as archive:
        representatives = np.asarray(archive["representative_indices"], dtype=int)
        controls = np.asarray(archive["control_indices"], dtype=int)
        labels = np.asarray(archive["final_labels"], dtype=int)
        residual = np.asarray(archive["residual_hartree"], dtype=float)
    certification = json.loads((certificate / "certification.json").read_text())
    if len(frames) != certification["trajectory"]["frames"]:
        raise ValueError("trajectory and certification frame counts differ")
    if boundary_signature != certification["keymaker"]["boundary_signature"]:
        raise ValueError("trajectory boundary signature differs from certification")
    if len(representatives) != certification["electronic_stage"]["final_cluster_count"]:
        raise ValueError("representative count differs from frozen certification")
    if set(representatives).intersection(controls):
        raise ValueError("accurate representatives and held-out controls overlap")
    selected_clusters = tuple(
        int(value) for value in (args.clusters or DEFAULT_PILOT_CLUSTERS)
    )
    if len(set(selected_clusters)) != len(selected_clusters):
        raise ValueError("pilot cluster identifiers must be unique")
    cluster_records = {
        int(record["cluster"]): record
        for record in certification["electronic_stage"]["clusters"]
    }
    selected_controls: dict[int, tuple[int, int]] = {}
    for cluster in selected_clusters:
        if cluster not in cluster_records:
            raise ValueError(f"unknown pilot cluster {cluster}")
        eligible = controls[labels[controls] == cluster]
        if len(eligible) < 2:
            raise ValueError(f"pilot cluster {cluster} has fewer than two held-out controls")
        score = np.max(np.abs(residual[eligible]), axis=1)
        order = np.argsort(score, kind="stable")
        typical = int(eligible[order[len(order) // 2]])
        worst = int(eligible[order[-1]])
        if typical == worst:
            typical = int(eligible[order[-2]])
        selected_controls[cluster] = (typical, worst)
    output.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, object]] = []
    selections: list[dict[str, object]] = []
    for cluster in selected_clusters:
        representative = int(representatives[cluster])
        record = cluster_records[cluster]
        controls_for_cluster = selected_controls[cluster]
        selections.append(
            {
                "cluster": cluster,
                "representative": representative,
                "controls": list(controls_for_cluster),
                "population": int(record["population"]),
                "control_population": int(record["control_population"]),
                "maximum_residual_mev": float(record["maximum_residual_mev"]),
                "control_maximum_residual_mev": float(
                    record["control_maximum_residual_mev"]
                ),
                "minimum_state_overlap_margin": float(
                    record["minimum_state_overlap_margin"]
                ),
            }
        )
        for role, indices in (
            ("representative", (representative,)),
            ("control", controls_for_cluster),
        ):
            for frame in indices:
                cluster = int(labels[int(frame)])
                representative = int(representatives[cluster])
                name = f"{role}-{int(frame):04d}"
                directory = output / "jobs" / name
                directory.mkdir(parents=True, exist_ok=True)
                input_path = directory / "gauin.gjf"
                input_path.write_text(
                    _gaussian_input(
                        elements,
                        frames[int(frame)],
                        title=(
                            f"saccharin DMSO {role} frame {int(frame)} "
                            f"cluster {cluster}"
                        ),
                        threads=args.threads,
                        memory_gb=args.memory_gb,
                        computed_roots=computed_roots,
                    )
                )
                jobs.append(
                    {
                        "id": name,
                        "role": role,
                        "frame": int(frame),
                        "cluster": cluster,
                        "representative": representative,
                        "workdir": str(directory),
                        "input": str(input_path),
                    }
                )
    request = {
        "schema": "matrix.keymaker.saccharin_accurate_validation.v1",
        "calculation_protocol": "spectroscopy.electronic.v1",
        "protocol_manifest": "beyond-pmm-tight-binding.v1",
        "project_root": str(output),
        "method": (
            "B3LYP/6-31+G* TDA singlets, "
            f"{target_roots} target roots in a {computed_roots}-root window"
        ),
        "embedding": "57 neutral four-site DMSO point-charge molecules",
        "gaussian_route": GAUSSIAN_ROUTE_TEMPLATE.format(roots=computed_roots),
        "target_roots": target_roots,
        "computed_roots": computed_roots,
        "trajectory_boundary_signature": boundary_signature,
        "certification_library_sha256": certification["keymaker"]["library_sha256"],
        "certificate_directory": str(certificate),
        "run_directory": str(run),
        "selection_policy": (
            "ten frozen clusters spanning population leaders, low-overlap/high-residual "
            "basins, and small boundary clusters; within each cluster use the median-"
            "residual and maximum-residual untouched chronological controls"
        ),
        "selected_clusters": selections,
        "representatives": int(len(selected_clusters)),
        "controls": int(2 * len(selected_clusters)),
        "threads_per_job": int(args.threads),
        "memory_per_job_gb": float(args.memory_gb),
        "concurrent_jobs": int(args.workers),
        "jobs": jobs,
    }
    request_path = output / "accurate-validation-request.json"
    _write_json(request_path, request)
    print(request_path)
    return 0


def _run_one(payload: tuple[dict[str, object], str, int, float]) -> dict[str, object]:
    job, executable, threads, memory_gb = payload
    workdir = Path(str(job["workdir"]))
    log = workdir / "gauin.log"
    if gaussian_completed_normally(log):
        return {**job, "status": "reused", "seconds": 0.0, "log": str(log)}
    started = perf_counter()
    result = run_gaussian_job(
        workdir,
        executable=executable,
        input_path=workdir / "gauin.gjf",
        resources=CalculationResources(
            process_count=1,
            threads_per_process=threads,
            memory_per_job_gb=memory_gb,
        ),
    )
    return {
        **job,
        "status": "completed" if result.success else "failed",
        "seconds": float(perf_counter() - started),
        "log": str(result.log_path),
        "message": result.message,
    }


def run(args: argparse.Namespace) -> int:
    request_path = args.request.expanduser().resolve()
    request = json.loads(request_path.read_text())
    workers = int(request["concurrent_jobs"])
    payloads = [
        (
            job,
            str(args.executable),
            int(request["threads_per_job"]),
            float(request["memory_per_job_gb"]),
        )
        for job in request["jobs"]
    ]
    rows: list[dict[str, object]] = []
    status_path = request_path.parent / "accurate-validation-status.json"
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(_run_one, payload): payload[0] for payload in payloads}
        for future in as_completed(pending):
            try:
                row = future.result()
            except Exception as error:  # preserve the failed frame in the audit
                row = {**pending[future], "status": "failed", "error": repr(error)}
            rows.append(row)
            _write_json(
                status_path,
                {
                    "schema": "matrix.keymaker.saccharin_accurate_status.v1",
                    "request": str(request_path),
                    "completed": sum(row["status"] in {"completed", "reused"} for row in rows),
                    "failed": sum(row["status"] == "failed" for row in rows),
                    "total": len(payloads),
                    "elapsed_seconds": float(perf_counter() - started),
                    "jobs": sorted(rows, key=lambda item: str(item["id"])),
                },
            )
    return 0 if all(row["status"] in {"completed", "reused"} for row in rows) else 1


def launch(args: argparse.Namespace) -> int:
    request = args.request.expanduser().resolve()
    payload = json.loads(request.read_text())
    command = (
        str(args.python),
        str(Path(__file__).resolve()),
        "run",
        str(request),
        "--executable",
        str(args.executable),
    )
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(payload["threads_per_job"]),
        memory_per_job_gb=float(payload["memory_per_job_gb"]),
        concurrent_jobs=int(payload["concurrent_jobs"]),
    )
    prepared = prepare_gateway_command(
        protocol=str(payload["calculation_protocol"]),
        command=command,
        backend="Gaussian/B3LYP-TDA",
        input_path=request,
        resources=resources,
        host=str(args.host),
        workdir=request.parent,
    )
    plan = prepared.launch_plan
    if not args.authorize_plan_sha256:
        print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
        print(f"Launch plan SHA-256: {plan.sha256}")
        return 2
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=args.authorize_plan_sha256,
        authorized_by="keymaker-user",
    )
    environment = authorize_gateway_environment(
        prepared,
        authorization,
        bundle_path=request.parent / "calculation-authorization-bundle.json",
    )
    record = launch_background_job(request, command, authorization=environment)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def _fingerprints(log: Path) -> tuple[np.ndarray, tuple[StateFingerprint, ...]]:
    data = gaussian_state_fingerprint_data(log)
    if data is None:
        raise ValueError(f"Gaussian state fingerprints are missing: {log}")
    state_ids, energies, vectors, representation = data
    fingerprints = tuple(
        StateFingerprint(
            state_id=int(state_id),
            vector=vector,
            representation=str(representation),
            energy_hartree=float(energy),
            source=str(log),
        )
        for state_id, energy, vector in zip(state_ids, energies, vectors, strict=True)
    )
    return np.asarray(energies, dtype=float), fingerprints


def _maximum_overlap_assignment(
    eigenvectors: np.ndarray,
    *,
    target_rows: int | None = None,
) -> np.ndarray:
    overlap = np.abs(np.asarray(eigenvectors, dtype=float))
    if overlap.ndim != 2:
        raise ValueError("projected TDA overlap must be a matrix")
    rows = overlap.shape[0] if target_rows is None else int(target_rows)
    columns = overlap.shape[1]
    if rows < 1 or rows > overlap.shape[0] or rows > columns:
        raise ValueError("projected TDA assignment has incompatible dimensions")
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for row in range(rows):
        updated: dict[int, tuple[float, tuple[int, ...]]] = {}
        for mask, (total, assignment) in states.items():
            for column in range(columns):
                if mask & (1 << column):
                    continue
                candidate = (
                    total + float(overlap[row, column]),
                    assignment + (column,),
                )
                new_mask = mask | (1 << column)
                previous = updated.get(new_mask)
                if previous is None or candidate[0] > previous[0] + 1.0e-15 or (
                    abs(candidate[0] - previous[0]) <= 1.0e-15
                    and candidate[1] < previous[1]
                ):
                    updated[new_mask] = candidate
        states = updated
    _score, assignment = max(
        states.values(),
        key=lambda item: (item[0], tuple(-value for value in item[1])),
    )
    return np.asarray(assignment, dtype=int)


def _quasidegenerate_blocks(
    energies_hartree: np.ndarray,
    *,
    maximum_gap_ev: float,
) -> tuple[np.ndarray, ...]:
    """Partition consecutive target roots without splitting small energy gaps."""

    energies = np.asarray(energies_hartree, dtype=float).reshape(-1)
    if not len(energies):
        return ()
    cuts = np.flatnonzero(np.diff(energies) * HARTREE_TO_EV > maximum_gap_ev) + 1
    return tuple(np.asarray(block, dtype=int) for block in np.split(np.arange(len(energies)), cuts))


def _certify_state_blocks(
    reference_states: tuple[StateFingerprint, ...],
    candidate_states: tuple[StateFingerprint, ...],
    reference_energies_hartree: np.ndarray,
    matches: tuple[StateMatch, ...],
    *,
    maximum_gap_ev: float,
    minimum_overlap: float,
    maximum_state_shift_ev: float,
) -> tuple[tuple[dict[str, object], ...], bool]:
    """Certify isolated roots individually and mixed roots as subspaces."""

    by_reference = {int(match.reference_state_id): match for match in matches}
    candidate_by_id = {int(state.state_id): state for state in candidate_states}
    records: list[dict[str, object]] = []
    for indices in _quasidegenerate_blocks(
        reference_energies_hartree,
        maximum_gap_ev=maximum_gap_ev,
    ):
        selected_matches = tuple(
            by_reference[int(reference_states[index].state_id)] for index in indices
        )
        energy_shifts_ev = [
            (
                0.0
                if match.energy_difference_hartree is None
                else abs(float(match.energy_difference_hartree)) * HARTREE_TO_EV
            )
            for match in selected_matches
        ]
        energy_certified = all(
            shift <= maximum_state_shift_ev for shift in energy_shifts_ev
        )
        if len(indices) == 1:
            match = selected_matches[0]
            overlap = float(match.overlap)
            certified = bool(
                energy_certified and match.continuous and not match.ambiguous
            )
        else:
            reference = np.stack(
                [reference_states[index].vector for index in indices], axis=1
            )
            candidate = np.stack(
                [
                    candidate_by_id[int(match.candidate_state_id)].vector
                    for match in selected_matches
                ],
                axis=1,
            )
            reference_basis = np.linalg.qr(reference, mode="reduced")[0]
            candidate_basis = np.linalg.qr(candidate, mode="reduced")[0]
            overlap = float(
                np.min(
                    np.linalg.svd(
                        reference_basis.T @ candidate_basis,
                        compute_uv=False,
                    )
                )
            )
            certified = energy_certified and overlap >= minimum_overlap
        records.append(
            {
                "target_states": [
                    int(reference_states[index].state_id) for index in indices
                ],
                "candidate_states": [
                    int(match.candidate_state_id) for match in selected_matches
                ],
                "minimum_principal_overlap": overlap,
                "maximum_energy_shift_ev": max(energy_shifts_ev, default=0.0),
                "energy_certified": energy_certified,
                "certified": certified,
            }
        )
    return tuple(records), all(bool(record["certified"]) for record in records)


def _projected_tb_operators(
    request: dict[str, object],
    run_directory: Path | None = None,
) -> dict[int, np.ndarray]:
    run = (
        run_directory.expanduser().resolve()
        if run_directory is not None
        else Path(str(request["run_directory"]))
    )
    with np.load(run / "mifune-trajectory.npz", allow_pickle=False) as archive:
        frames = np.asarray(archive["frames_bohr"], dtype=float)
    with np.load(run / "mifune-initial-state.npz", allow_pickle=False) as archive:
        elements = tuple(str(value) for value in archive["elements"][:SOLUTE_ATOMS])
    charges = np.tile(DMSO_CHARGES, (frames.shape[1] - SOLUTE_ATOMS) // DMSO_SITES)
    computed_roots = int(request.get("computed_roots", request.get("target_roots", 6)))
    operators: dict[int, np.ndarray] = {}
    for selection in request["selected_clusters"]:
        representative = int(selection["representative"])
        calculator = GFN2Calculator(
            elements,
            temperature_kelvin=0.0,
            maximum_scf_iterations=800,
            point_charges_electron=charges,
            point_charge_coordinates_angstrom=(
                frames[representative, SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
            ),
            density_solver="diagonalization",
        )
        ground = calculator.evaluate(
            frames[representative, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
        excited = grimme_xtb_stda(
            ground.orbital_state,
            roots=computed_roots,
            spectral_range_ev=7.0,
        )
        reference = build_projected_charge_tda_reference(
            ground.orbital_state,
            excited,
            charges,
            frames[representative, SOLUTE_ATOMS:],
        )
        for frame in selection["controls"]:
            frame = int(frame)
            result = evaluate_projected_charge_tda(
                reference,
                frames[frame, SOLUTE_ATOMS:],
            )
            frame_hamiltonian = (
                result.eigenvectors
                @ np.diag(result.excitation_energies_hartree)
                @ result.eigenvectors.T
            )
            operators[frame] = frame_hamiltonian - np.diag(
                reference.excitation_energies_hartree
            )
    return operators


def analyze(args: argparse.Namespace) -> int:
    request_path = args.request.expanduser().resolve()
    request = json.loads(request_path.read_text())
    jobs = {int(item["frame"]): item for item in request["jobs"]}
    representatives = {
        int(item["cluster"]): int(item["frame"])
        for item in request["jobs"]
        if item["role"] == "representative"
    }
    target_roots = int(request.get("target_roots", 6))
    projected_operator = _projected_tb_operators(
        request, args.run_directory
    )
    rows: list[dict[str, object]] = []
    residuals: list[np.ndarray] = []
    overlaps: list[float] = []
    for item in request["jobs"]:
        if item["role"] != "control":
            continue
        frame = int(item["frame"])
        representative = representatives[int(item["cluster"])]
        reference_energy_all, reference_states_all = _fingerprints(
            Path(str(jobs[representative]["workdir"])) / "gauin.log"
        )
        reference_energy = reference_energy_all[:target_roots]
        reference_states = reference_states_all[:target_roots]
        control_energy, control_states = _fingerprints(
            Path(str(item["workdir"])) / "gauin.log"
        )
        matches = match_state_fingerprints(
            reference_states,
            control_states,
            minimum_overlap=0.60,
            ambiguity_margin=0.02,
            maximum_energy_difference_hartree=(
                float(args.maximum_state_shift_ev) / HARTREE_TO_EV
            ),
        )
        assignment = np.asarray([match.candidate_state_id - 1 for match in matches])
        state_blocks, block_continuous = _certify_state_blocks(
            reference_states,
            control_states,
            reference_energy,
            matches,
            maximum_gap_ev=float(args.block_gap_ev),
            minimum_overlap=float(args.minimum_block_overlap),
            maximum_state_shift_ev=float(args.maximum_state_shift_ev),
        )
        matched = control_energy[assignment]
        accurate_delta = matched - reference_energy
        corrected_hamiltonian = (
            np.diag(reference_energy_all) + projected_operator[frame]
        )
        corrected_energy, corrected_vectors = np.linalg.eigh(corrected_hamiltonian)
        corrected_assignment = _maximum_overlap_assignment(
            corrected_vectors,
            target_rows=target_roots,
        )
        corrected_matched = corrected_energy[corrected_assignment]
        corrected_delta = corrected_matched - reference_energy
        differential_error = matched - corrected_matched
        corrected_overlap = np.abs(corrected_vectors)[
            np.arange(len(corrected_assignment)), corrected_assignment
        ]
        maximum_error_ev = float(
            np.max(np.abs(differential_error)) * HARTREE_TO_EV
        )
        rows.append(
            {
                "frame": frame,
                "cluster": int(item["cluster"]),
                "representative": representative,
                "accurate_delta_ev": (accurate_delta * HARTREE_TO_EV).tolist(),
                "corrected_delta_ev": (
                    corrected_delta * HARTREE_TO_EV
                ).tolist(),
                "differential_error_ev": (
                    differential_error * HARTREE_TO_EV
                ).tolist(),
                "state_assignment": (assignment + 1).tolist(),
                "minimum_overlap": min(float(match.overlap) for match in matches),
                "minimum_margin": min(float(match.margin) for match in matches),
                "corrected_state_assignment": (
                    corrected_assignment + 1
                ).tolist(),
                "minimum_corrected_overlap": float(np.min(corrected_overlap)),
                "individual_continuous": all(
                    match.continuous and not match.ambiguous for match in matches
                ),
                "state_blocks": state_blocks,
                "continuous": block_continuous,
                "maximum_differential_error_ev": maximum_error_ev,
                "accepted": bool(
                    block_continuous
                    and maximum_error_ev <= float(args.maximum_differential_error_ev)
                ),
            }
        )
        if rows[-1]["continuous"]:
            residuals.append(differential_error)
        overlaps.extend(float(match.overlap) for match in matches)
    combined = np.asarray(residuals, dtype=float)
    if not len(combined):
        raise ValueError("no electronically continuous accurate controls remain")
    cluster_certification = []
    for cluster in sorted({int(row["cluster"]) for row in rows}):
        cluster_rows = [row for row in rows if int(row["cluster"]) == cluster]
        cluster_certification.append(
            {
                "cluster": cluster,
                "accepted_controls": [
                    int(row["frame"]) for row in cluster_rows if row["accepted"]
                ],
                "controls_requiring_split": [
                    int(row["frame"]) for row in cluster_rows if not row["accepted"]
                ],
                "certified": all(bool(row["accepted"]) for row in cluster_rows),
            }
        )
    result = {
        "schema": "matrix.keymaker.saccharin_accurate_analysis.v1",
        "request": str(request_path),
        "controls": len(rows),
        "minimum_state_overlap": min(overlaps),
        "state_assignment_failures": sum(not row["continuous"] for row in rows),
        "continuous_controls": int(len(combined)),
        "accepted_controls": sum(bool(row["accepted"]) for row in rows),
        "maximum_differential_error_ev": float(args.maximum_differential_error_ev),
        "cluster_certification": cluster_certification,
        "differential_rms_error_ev_continuous": float(
            np.sqrt(np.mean(combined * combined)) * HARTREE_TO_EV
        ),
        "differential_maximum_error_ev_continuous": float(
            np.max(np.abs(combined)) * HARTREE_TO_EV
        ),
        "frames": rows,
    }
    _write_json(args.output.expanduser().resolve(), result)
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    commands = result.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("run_directory", type=Path)
    prepare_parser.add_argument("certificate_directory", type=Path)
    prepare_parser.add_argument("output", type=Path)
    prepare_parser.add_argument("--threads", type=int, default=8)
    prepare_parser.add_argument("--memory-gb", type=float, default=16.0)
    prepare_parser.add_argument("--workers", type=int, default=2)
    prepare_parser.add_argument("--clusters", type=int, nargs="*")
    prepare_parser.add_argument("--target-roots", type=int, default=6)
    prepare_parser.add_argument("--computed-roots", type=int, default=10)
    prepare_parser.set_defaults(function=prepare)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("request", type=Path)
    run_parser.add_argument("--executable", default="gdv")
    run_parser.set_defaults(function=run)
    launch_parser = commands.add_parser("launch")
    launch_parser.add_argument("request", type=Path)
    launch_parser.add_argument("--host", default="MAC-STUDIO")
    launch_parser.add_argument("--python", default=sys.executable)
    launch_parser.add_argument("--executable", default="gdv")
    launch_parser.add_argument("--authorize-plan-sha256", default="")
    launch_parser.set_defaults(function=launch)
    analyze_parser = commands.add_parser("analyze")
    analyze_parser.add_argument("request", type=Path)
    analyze_parser.add_argument("output", type=Path)
    analyze_parser.add_argument("--run-directory", type=Path)
    analyze_parser.add_argument("--block-gap-ev", type=float, default=0.30)
    analyze_parser.add_argument("--minimum-block-overlap", type=float, default=0.60)
    analyze_parser.add_argument("--maximum-state-shift-ev", type=float, default=0.50)
    analyze_parser.add_argument(
        "--maximum-differential-error-ev",
        type=float,
        default=0.15,
    )
    analyze_parser.set_defaults(function=analyze)
    return result


def main() -> int:
    args = parser().parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
