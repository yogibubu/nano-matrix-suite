#!/usr/bin/env python3
"""Run and merge exact Cartesian-frequency validation for the 25 Baker TS geometries."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from matrix_chem import read_xyz
from matrix_core import (
    CalculationResources,
    atomic_json_write,
    authorize_calculation_launch,
    write_calculation_authorization_bundle,
)
from matrix_gaussian import (
    prepare_gaussian_launch_plan,
    read_gaussian_log_geometry,
    read_gaussian_log_normal_modes,
    run_gaussian_job,
    summarize_gaussian_log,
    write_gaussian_point_input,
)
from matrix_link import load_baker_ts_regression_contract
from matrix_smith import is_total_symmetric_irrep, total_symmetric_irrep


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "benchmarks/smith/baker_ts/link_final_reference/manifest.json"
BAKER_MANIFEST = ROOT / "benchmarks/smith/baker_ts/manifest.toml"
FREQUENCY_ROUTE = "#p PBE1PBE/def2SVP Freq Symmetry=Follow"
FREQUENCY_METHOD = "PBE0/def2-SVP"
CASE_SCHEMA = "matrix.link.baker_ts_exact_frequency_case.v2"
SHARD_SCHEMA = "matrix.link.baker_ts_exact_frequency_shard.v2"
REPORT_SCHEMA = "matrix.link.baker_ts_exact_frequency_report.v2"
SUPPORTED_HOSTS = ("mac-studio", "oracle")
ALL_CASE_IDS = tuple(range(1, 26))
POINT_GROUP_RE = re.compile(r"Full point group\s+([A-Za-z0-9*]+)")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generated_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _repository_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _parse_cases(value: str) -> tuple[int, ...]:
    selected = tuple(sorted({int(item.strip()) for item in value.split(",") if item.strip()}))
    if not selected or selected[0] < 1 or selected[-1] > 25:
        raise argparse.ArgumentTypeError("cases must select identifiers in 1..25")
    return selected


def _case_metadata() -> dict[int, Mapping[str, Any]]:
    payload = tomllib.loads(BAKER_MANIFEST.read_text(encoding="utf-8"))
    return {int(case["id"]): case for case in payload["cases"]}


def _aligned_rmsd(candidate: np.ndarray, reference: np.ndarray) -> float:
    moving = np.asarray(candidate, dtype=float) - np.mean(candidate, axis=0)
    fixed = np.asarray(reference, dtype=float) - np.mean(reference, axis=0)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("frequency and reference geometries have different shapes")
    left, _, right = np.linalg.svd(moving.T @ fixed)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    delta = moving @ rotation - fixed
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def _expected_frequency_count(coordinates_angstrom: np.ndarray) -> int:
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    centered = coordinates - coordinates.mean(axis=0)
    linear = np.linalg.matrix_rank(centered, tol=1.0e-8) <= 1
    return 3 * coordinates.shape[0] - (5 if linear else 6)


def _analyze_completed_frequency_log(log_path: Path, reference_geometry: Any) -> dict[str, Any]:
    summary = summarize_gaussian_log(log_path)
    normal_modes = read_gaussian_log_normal_modes(log_path)
    returned = read_gaussian_log_geometry(log_path)
    frequencies = np.asarray(summary.frequencies_cm, dtype=float)
    if not np.allclose(frequencies, normal_modes.frequencies_cm, rtol=0.0, atol=5.0e-4):
        raise RuntimeError("Gaussian frequency summary and normal-mode table differ")
    mode_irreps = tuple(normal_modes.irreps)
    if len(mode_irreps) != frequencies.size or any(not label for label in mode_irreps):
        raise RuntimeError("Gaussian frequency table has incomplete symmetry labels")
    geometry_rmsd = _aligned_rmsd(
        returned.coordinates_angstrom, reference_geometry.coordinates_angstrom
    )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    point_groups = POINT_GROUP_RE.findall(text)
    if not point_groups:
        raise RuntimeError("Gaussian log has no full point-group declaration")
    final_point_group = point_groups[-1]
    imaginary_indices = np.flatnonzero(frequencies < -1.0e-6)
    imaginary = tuple(float(frequencies[index]) for index in imaginary_indices)
    imaginary_irreps = tuple(mode_irreps[index] for index in imaginary_indices)
    total_imaginary = tuple(
        float(frequencies[index])
        for index in imaginary_indices
        if is_total_symmetric_irrep(final_point_group, mode_irreps[index])
    )
    symmetry_breaking_imaginary = tuple(
        float(frequencies[index])
        for index in imaginary_indices
        if not is_total_symmetric_irrep(final_point_group, mode_irreps[index])
    )
    expected_count = _expected_frequency_count(reference_geometry.coordinates_angstrom)
    classification = (
        "full_space_first_order_saddle"
        if len(imaginary) == 1
        else "symmetry_constrained_first_order_saddle"
    )
    return {
        "normal_termination": bool(summary.normal_termination),
        "point_groups": point_groups,
        "final_point_group": final_point_group,
        "totally_symmetric_irrep": total_symmetric_irrep(final_point_group),
        "frequency_count": int(frequencies.size),
        "expected_frequency_count": expected_count,
        "frequencies_cm-1": frequencies.tolist(),
        "mode_irreps": list(mode_irreps),
        "imaginary_frequencies_cm-1": list(imaginary),
        "imaginary_mode_irreps": list(imaginary_irreps),
        "imaginary_frequency_count": len(imaginary),
        "full_space_hessian_index": len(imaginary),
        "totally_symmetric_imaginary_frequencies_cm-1": list(total_imaginary),
        "totally_symmetric_imaginary_frequency_count": len(total_imaginary),
        "symmetry_breaking_imaginary_frequencies_cm-1": list(symmetry_breaking_imaginary),
        "symmetry_breaking_imaginary_frequency_count": len(symmetry_breaking_imaginary),
        "classification": classification,
        "geometry_aligned_rmsd_angstrom": geometry_rmsd,
    }


def _failed_case_payload(
    *,
    case_id: int,
    name: str,
    host: str,
    repository_commit: str,
    message: str,
) -> dict[str, Any]:
    return {
        "schema": CASE_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "host": host,
        "hostname": socket.gethostname(),
        "case_id": case_id,
        "name": name,
        "passed": False,
        "message": message,
        "checks": {},
    }


def _run_case(
    *,
    case_id: int,
    case: Mapping[str, Any],
    contract_case: Mapping[str, Any],
    run_root: Path,
    host: str,
    repository_commit: str,
    executable: Path,
    backend_threads: int,
    memory_gb: float,
    concurrent_jobs: int,
    timeout: float,
) -> dict[str, Any]:
    name = str(case["name"])
    run_dir = run_root / name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"frequency run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    geometry_path = CONTRACT_PATH.parent / contract_case["link_gdv"]["final_geometry_path"]
    geometry = read_xyz(geometry_path)
    input_path = write_gaussian_point_input(
        run_dir / "gauin.gjf",
        list(geometry.atoms),
        geometry.coordinates_angstrom,
        route=FREQUENCY_ROUTE,
        title=f"MATRIX exact Baker TS frequency: {name}",
        charge=int(case["charge"]),
        multiplicity=int(case["multiplicity"]),
        link0=(
            f"%chk={name}_frequency.chk",
            f"%mem={float(memory_gb):g}GB",
            f"%nprocshared={backend_threads}",
        ),
        ensure_force=False,
    )
    resources = CalculationResources(
        process_count=1,
        threads_per_process=backend_threads,
        memory_per_job_gb=memory_gb,
        concurrent_jobs=concurrent_jobs,
    )
    plan = prepare_gaussian_launch_plan(
        run_dir,
        resources=resources,
        executable=str(executable),
        input_path=input_path,
        host=socket.gethostname(),
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        authorized_by="user-explicit-three-improvements-2026-08-29",
    )
    write_calculation_authorization_bundle(
        run_dir / "calculation_authorization.json", plan, authorization
    )
    try:
        run = run_gaussian_job(
            run_dir,
            executable=str(executable),
            input_path=input_path,
            timeout=timeout,
            resources=resources,
            launch_authorization=authorization,
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        analysis = _analyze_completed_frequency_log(run.log_path, geometry)
        acceptance_checks = {
            "normal_termination": bool(analysis["normal_termination"]),
            "frequency_count": analysis["frequency_count"]
            == analysis["expected_frequency_count"],
            "one_totally_symmetric_imaginary_frequency": analysis[
                "totally_symmetric_imaginary_frequency_count"
            ]
            == 1,
            "geometry_preserved": analysis["geometry_aligned_rmsd_angstrom"] <= 1.0e-6,
            "repository_commit": repository_commit == _repository_commit(),
            "input_geometry_identity": _sha256(geometry_path)
            == contract_case["link_gdv"]["final_geometry_sha256"],
        }
        diagnostic_checks = {
            "full_space_first_order_saddle": analysis["full_space_hessian_index"] == 1,
            "no_symmetry_breaking_imaginary_frequency": analysis[
                "symmetry_breaking_imaginary_frequency_count"
            ]
            == 0,
        }
        payload = {
            "schema": CASE_SCHEMA,
            "generated_utc": _generated_utc(),
            "repository_commit": repository_commit,
            "calculation_repository_commit": repository_commit,
            "collector_repository_commit": repository_commit,
            "host": host,
            "hostname": socket.gethostname(),
            "case_id": case_id,
            "name": name,
            "method": FREQUENCY_METHOD,
            "route": FREQUENCY_ROUTE,
            "charge": int(case["charge"]),
            "multiplicity": int(case["multiplicity"]),
            "source_geometry_path": str(geometry_path.relative_to(ROOT)),
            "source_geometry_sha256": _sha256(geometry_path),
            "input_sha256": _sha256(input_path),
            "launch_plan_sha256": plan.sha256,
            "authorization_sha256": _sha256(run_dir / "calculation_authorization.json"),
            "log_sha256": _sha256(run.log_path),
            **analysis,
            "artifact_checks": {
                "source_geometry": True,
                "input": True,
                "authorization": True,
                "log": True,
            },
            "acceptance_checks": acceptance_checks,
            "diagnostic_checks": diagnostic_checks,
            "checks": {**acceptance_checks, **diagnostic_checks},
            "passed": all(acceptance_checks.values()),
        }
    except Exception as exc:
        payload = _failed_case_payload(
            case_id=case_id,
            name=name,
            host=host,
            repository_commit=repository_commit,
            message=str(exc),
        )
    atomic_json_write(run_dir / "frequency_qualification.json", payload)
    return payload


def run_shard(args: argparse.Namespace) -> int:
    run_root = args.run_root.expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    contract = load_baker_ts_regression_contract(CONTRACT_PATH, repository_root=ROOT)
    contract_by_id = {int(case["case_id"]): case for case in contract.cases}
    metadata = _case_metadata()
    repository_commit = _repository_commit()
    records: dict[int, Mapping[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                _run_case,
                case_id=case_id,
                case=metadata[case_id],
                contract_case=contract_by_id[case_id],
                run_root=run_root,
                host=args.host,
                repository_commit=repository_commit,
                executable=args.executable.expanduser().resolve(),
                backend_threads=args.backend_threads,
                memory_gb=args.memory_gb,
                concurrent_jobs=args.workers,
                timeout=args.timeout,
            ): case_id
            for case_id in args.cases
        }
        for future in as_completed(pending):
            case_id = pending[future]
            try:
                records[case_id] = future.result()
            except Exception as exc:
                records[case_id] = _failed_case_payload(
                    case_id=case_id,
                    name=str(metadata[case_id]["name"]),
                    host=args.host,
                    repository_commit=repository_commit,
                    message=str(exc),
                )
    ordered = [records[case_id] for case_id in args.cases]
    payload = {
        "schema": SHARD_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "collector_repository_commit": repository_commit,
        "contract_sha256": _sha256(CONTRACT_PATH),
        "host": args.host,
        "hostname": socket.gethostname(),
        "case_ids": list(args.cases),
        "method": FREQUENCY_METHOD,
        "route": FREQUENCY_ROUTE,
        "passed": all(bool(record["passed"]) for record in ordered),
        "cases": ordered,
    }
    atomic_json_write(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


def collect_shard(args: argparse.Namespace) -> int:
    """Re-attest completed v1 calculations and enrich them with mode symmetries."""

    run_root = args.run_root.expanduser().resolve()
    contract = load_baker_ts_regression_contract(CONTRACT_PATH, repository_root=ROOT)
    contract_by_id = {int(case["case_id"]): case for case in contract.cases}
    metadata = _case_metadata()
    collector_commit = _repository_commit()
    records: list[dict[str, Any]] = []
    for case_id in args.cases:
        case = metadata[case_id]
        contract_case = contract_by_id[case_id]
        name = str(case["name"])
        run_dir = run_root / name
        old_path = run_dir / "frequency_qualification.json"
        old = json.loads(old_path.read_text(encoding="utf-8"))
        if old.get("schema") != "matrix.link.baker_ts_exact_frequency_case.v1":
            raise RuntimeError(f"case {case_id} is not a v1 frequency result")
        if (
            old.get("case_id") != case_id
            or old.get("name") != name
            or old.get("host") != args.host
            or old.get("repository_commit") != args.calculation_commit
        ):
            raise RuntimeError(f"case {case_id} provenance differs from the collection request")
        geometry_path = CONTRACT_PATH.parent / contract_case["link_gdv"]["final_geometry_path"]
        geometry = read_xyz(geometry_path)
        log_path = run_dir / "gauin.log"
        input_path = run_dir / "gauin.gjf"
        authorization_path = run_dir / "calculation_authorization.json"
        artifact_checks = {
            "source_geometry": _sha256(geometry_path) == old.get("source_geometry_sha256"),
            "input": _sha256(input_path) == old.get("input_sha256"),
            "authorization": _sha256(authorization_path) == old.get("authorization_sha256"),
            "log": _sha256(log_path) == old.get("log_sha256"),
        }
        analysis = _analyze_completed_frequency_log(log_path, geometry)
        acceptance_checks = {
            "normal_termination": bool(analysis["normal_termination"]),
            "frequency_count": analysis["frequency_count"]
            == analysis["expected_frequency_count"],
            "one_totally_symmetric_imaginary_frequency": analysis[
                "totally_symmetric_imaginary_frequency_count"
            ]
            == 1,
            "geometry_preserved": analysis["geometry_aligned_rmsd_angstrom"] <= 1.0e-6,
            "input_geometry_identity": _sha256(geometry_path)
            == contract_case["link_gdv"]["final_geometry_sha256"],
            "calculation_artifacts_intact": all(artifact_checks.values()),
        }
        diagnostic_checks = {
            "full_space_first_order_saddle": analysis["full_space_hessian_index"] == 1,
            "no_symmetry_breaking_imaginary_frequency": analysis[
                "symmetry_breaking_imaginary_frequency_count"
            ]
            == 0,
        }
        record = dict(old)
        record.update(
            {
                "schema": CASE_SCHEMA,
                "collected_utc": _generated_utc(),
                "collector_repository_commit": collector_commit,
                "calculation_repository_commit": args.calculation_commit,
                **analysis,
                "artifact_checks": artifact_checks,
                "acceptance_checks": acceptance_checks,
                "diagnostic_checks": diagnostic_checks,
                "checks": {**acceptance_checks, **diagnostic_checks},
                "passed": all(acceptance_checks.values()),
            }
        )
        atomic_json_write(run_dir / "frequency_qualification_v2.json", record)
        records.append(record)
    payload = {
        "schema": SHARD_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": args.calculation_commit,
        "collector_repository_commit": collector_commit,
        "contract_sha256": _sha256(CONTRACT_PATH),
        "host": args.host,
        "hostname": socket.gethostname(),
        "case_ids": list(args.cases),
        "method": FREQUENCY_METHOD,
        "route": FREQUENCY_ROUTE,
        "passed": all(bool(record["passed"]) for record in records),
        "cases": records,
    }
    atomic_json_write(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


def merge_shards(
    reports: Sequence[Path],
    output: Path,
    *,
    expected_repository_commit: str | None = None,
) -> Mapping[str, Any]:
    repository_commit = expected_repository_commit or _repository_commit()
    collector_commit = _repository_commit()
    contract_sha256 = _sha256(CONTRACT_PATH)
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in reports]
    if not shards:
        raise RuntimeError("exact-frequency merge requires at least one shard")
    records: dict[int, Mapping[str, Any]] = {}
    for shard in shards:
        host = str(shard.get("host"))
        if host not in SUPPORTED_HOSTS:
            raise RuntimeError("exact-frequency shard has an unsupported host")
        if shard.get("schema") != SHARD_SCHEMA:
            raise RuntimeError("unsupported exact-frequency shard schema")
        if shard.get("repository_commit") != repository_commit:
            raise RuntimeError("exact-frequency shard commit differs from the checkout")
        if shard.get("collector_repository_commit") != collector_commit:
            raise RuntimeError("exact-frequency shard collector differs from the checkout")
        if shard.get("contract_sha256") != contract_sha256:
            raise RuntimeError("exact-frequency shard uses another optimization contract")
        case_ids = tuple(int(case_id) for case_id in shard.get("case_ids", ()))
        if (
            not case_ids
            or case_ids != tuple(sorted(set(case_ids)))
            or not set(case_ids).issubset(ALL_CASE_IDS)
        ):
            raise RuntimeError("exact-frequency shard has invalid case identifiers")
        record_ids = tuple(int(record["case_id"]) for record in shard.get("cases", ()))
        if record_ids != case_ids:
            raise RuntimeError("exact-frequency shard records do not match its case identifiers")
        if shard.get("passed") is not True:
            raise RuntimeError(f"exact-frequency shard failed on {host}")
        for record in shard["cases"]:
            case_id = int(record["case_id"])
            if case_id in records:
                raise RuntimeError(f"duplicate exact-frequency case {case_id}")
            if record.get("repository_commit") != repository_commit:
                raise RuntimeError(f"exact-frequency case {case_id} has another commit")
            if (
                record.get("schema") != CASE_SCHEMA
                or record.get("calculation_repository_commit") != repository_commit
                or record.get("collector_repository_commit") != collector_commit
            ):
                raise RuntimeError(f"exact-frequency case {case_id} has invalid provenance")
            if record.get("host") != host or record.get("passed") is not True:
                raise RuntimeError(f"exact-frequency case {case_id} is not attested")
            if not all(record.get("artifact_checks", {}).values()):
                raise RuntimeError(f"exact-frequency case {case_id} has altered artifacts")
            if record.get("acceptance_checks", {}).get(
                "one_totally_symmetric_imaginary_frequency"
            ) is not True:
                raise RuntimeError(
                    f"exact-frequency case {case_id} is not a constrained first-order saddle"
                )
            records[case_id] = record
    if sorted(records) != list(ALL_CASE_IDS):
        raise RuntimeError("exact-frequency report does not cover cases 1..25")
    ordered = [records[case_id] for case_id in range(1, 26)]
    payload = {
        "schema": REPORT_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "collector_repository_commit": collector_commit,
        "contract_sha256": contract_sha256,
        "hosts": sorted({str(shard["host"]) for shard in shards}),
        "method": FREQUENCY_METHOD,
        "route": FREQUENCY_ROUTE,
        "case_count": len(ordered),
        "passed_cases": sum(bool(record["passed"]) for record in ordered),
        "full_space_first_order_cases": sum(
            int(record["full_space_hessian_index"] == 1) for record in ordered
        ),
        "symmetry_constrained_index_two_cases": sum(
            int(
                record["full_space_hessian_index"] == 2
                and record["symmetry_breaking_imaginary_frequency_count"] == 1
            )
            for record in ordered
        ),
        "passed": len(ordered) == 25 and all(bool(record["passed"]) for record in ordered),
        "cases": ordered,
    }
    atomic_json_write(output, payload)
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run-shard")
    run.add_argument("--run-root", type=Path, required=True)
    run.add_argument("--cases", type=_parse_cases, required=True)
    run.add_argument("--host", choices=SUPPORTED_HOSTS, required=True)
    run.add_argument("--executable", type=Path, required=True)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--backend-threads", type=int, default=4)
    run.add_argument("--memory-gb", type=float, default=8.0)
    run.add_argument("--timeout", type=float, default=7200.0)
    run.add_argument("--output", type=Path, required=True)
    collect = subparsers.add_parser("collect-shard")
    collect.add_argument("--run-root", type=Path, required=True)
    collect.add_argument("--cases", type=_parse_cases, required=True)
    collect.add_argument("--host", choices=SUPPORTED_HOSTS, required=True)
    collect.add_argument("--calculation-commit", required=True)
    collect.add_argument("--output", type=Path, required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--report", type=Path, action="append", required=True)
    merge.add_argument("--calculation-commit")
    merge.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run-shard":
        if args.workers < 1 or args.backend_threads < 1 or args.memory_gb <= 0.0:
            raise ValueError("workers, backend threads and memory must be positive")
        return run_shard(args)
    if args.command == "collect-shard":
        return collect_shard(args)
    payload = merge_shards(
        args.report,
        args.output,
        expected_repository_commit=args.calculation_commit,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
