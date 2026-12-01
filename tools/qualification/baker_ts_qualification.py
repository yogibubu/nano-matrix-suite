#!/usr/bin/env python3
"""Run, collect and merge real-QM Baker TS qualification shards."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from matrix_chem import read_xyz
from matrix_core import atomic_json_write, atomic_output_path
from matrix_link import load_baker_ts_regression_contract


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "benchmarks/smith/baker_ts/link_final_reference/manifest.json"
FROZEN_CHART_MANIFEST = ROOT / "benchmarks/smith/baker_ts/gdv_sonic_reference/manifest.tsv"
BAKER_MANIFEST = ROOT / "benchmarks/smith/baker_ts/manifest.toml"
SHARD_SCHEMA = "matrix.link.baker_ts_qualification_shard.v2"
REPORT_SCHEMA = "matrix.link.baker_ts_qualification_report.v2"
RUN_ATTESTATION_SCHEMA = "matrix.link.baker_ts_qualification_run_attestation.v1"
RUNTIME_METHOD_SCHEMA = "matrix.link.runtime_method_manifest.v1"
SUPPORTED_HOSTS = ("mac-studio", "oracle")
ALL_CASE_IDS = tuple(range(1, 26))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _attested_command_is_frozen(command: Sequence[str], case_id: int) -> bool:
    required_pairs = {
        "--backend": "gdv",
        "--coordinate-kind": "sonic",
        "--stationary-point": "transition-state",
        "--max-steps": "50",
        "--trust-radius": "0.3",
        "--max-trust-radius": "0.3",
        "--initial-hessian-seed-backend": "gdv",
        "--frozen-chart-case": str(case_id),
    }
    try:
        return all(
            command[command.index(option) + 1] == value for option, value in required_pairs.items()
        )
    except (ValueError, IndexError):
        return False


def _repository_commit() -> str:
    completed = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _generated_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_cases(value: str) -> tuple[int, ...]:
    normalized = value.strip().casefold()
    if normalized == "all":
        return tuple(range(1, 26))
    if normalized == "odd":
        return tuple(range(1, 26, 2))
    if normalized == "even":
        return tuple(range(2, 26, 2))
    selected: set[int] = set()
    for field in normalized.split(","):
        field = field.strip()
        if not field:
            continue
        if "-" in field:
            left, right = field.split("-", 1)
            selected.update(range(int(left), int(right) + 1))
        else:
            selected.add(int(field))
    if not selected or min(selected) < 1 or max(selected) > 25:
        raise argparse.ArgumentTypeError("cases must select identifiers in 1..25")
    return tuple(sorted(selected))


def _case_metadata() -> dict[int, Mapping[str, Any]]:
    payload = tomllib.loads(BAKER_MANIFEST.read_text(encoding="utf-8"))
    return {int(case["id"]): case for case in payload["cases"]}


def _aligned_rmsd(candidate: np.ndarray, reference: np.ndarray) -> float:
    if candidate.shape != reference.shape or candidate.ndim != 2 or candidate.shape[1] != 3:
        raise ValueError("candidate and reference geometries have different shapes")
    moving = candidate - candidate.mean(axis=0)
    fixed = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(moving.T @ fixed)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    delta = moving @ rotation - fixed
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def _case_result(
    case: Mapping[str, Any],
    *,
    summary_path: Path,
    contract_root: Path,
    policy: Mapping[str, Any],
    expected_commit: str,
    expected_host: str,
) -> dict[str, Any]:
    case_id = int(case["case_id"])
    result: dict[str, Any] = {
        "case_id": case_id,
        "name": case["name"],
        "passed": False,
        "summary_path": str(summary_path),
    }
    if not summary_path.is_file():
        result["reason"] = "optimizer_summary.json is missing"
        return result
    run_dir = summary_path.parent
    attestation_path = run_dir / "qualification_run.json"
    runtime_manifest_path = run_dir / "link_runtime_method_manifest.json"
    if not attestation_path.is_file():
        result["reason"] = "qualification_run.json is missing"
        return result
    if not runtime_manifest_path.is_file():
        result["reason"] = "link_runtime_method_manifest.json is missing"
        return result
    try:
        raw = summary_path.read_bytes()
        summary = json.loads(raw)
        attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
        runtime_manifest_raw = runtime_manifest_path.read_bytes()
        runtime_manifest = json.loads(runtime_manifest_raw)
        command = attestation.get("command")
        if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
            raise ValueError("attested command must be a list of strings")
        current_coordinates = np.asarray(summary["final_coordinates_angstrom"], dtype=float)
        reference_path = contract_root / case["link_gdv"]["final_geometry_path"]
        reference_coordinates = np.asarray(
            read_xyz(reference_path).coordinates_angstrom, dtype=float
        )
        geometry_rmsd = _aligned_rmsd(current_coordinates, reference_coordinates)
        energy_delta = abs(
            float(summary["final_energy_hartree"]) - float(case["link_gdv"]["final_energy_hartree"])
        )
        checks = {
            "attestation_schema": attestation.get("schema") == RUN_ATTESTATION_SCHEMA,
            "attested_repository_commit": attestation.get("repository_commit") == expected_commit,
            "attested_host": attestation.get("host") == expected_host,
            "attested_case": int(attestation.get("case_id", -1)) == case_id,
            "launcher_returncode": int(attestation.get("returncode", -1)) == 0,
            "command_identity": attestation.get("command_sha256") == _json_sha256(command),
            "command_protocol": _attested_command_is_frozen(command, case_id),
            "input_xyzin_identity": attestation.get("input_xyzin_sha256")
            == case["input_reference"]["xyzin_sha256"],
            "optimizer_summary_identity": attestation.get("optimizer_summary_sha256")
            == hashlib.sha256(raw).hexdigest(),
            "runtime_method_manifest_identity": attestation.get("runtime_method_manifest_sha256")
            == hashlib.sha256(runtime_manifest_raw).hexdigest(),
            "runtime_method_manifest_schema": runtime_manifest.get("schema")
            == RUNTIME_METHOD_SCHEMA,
            "frozen_chart_manifest_identity": attestation.get("frozen_chart_manifest_sha256")
            == _sha256(FROZEN_CHART_MANIFEST),
            "converged_transition_state": bool(summary.get("converged"))
            and summary.get("status") == "converged_transition_state",
            "iteration_budget": int(summary["optimization_steps"])
            <= int(case["link_gdv"]["optimization_steps"]),
            "approximate_hessian_index": int(summary["final_hessian_index"])
            == int(policy["required_approximate_hessian_index"]),
            "final_energy": energy_delta <= float(policy["maximum_final_energy_deviation_hartree"]),
            "final_geometry": geometry_rmsd
            <= float(policy["maximum_aligned_geometry_rmsd_angstrom"]),
        }
        result.update(
            {
                "status": summary.get("status"),
                "converged": bool(summary.get("converged")),
                "optimization_steps": int(summary["optimization_steps"]),
                "reference_optimization_steps": int(case["link_gdv"]["optimization_steps"]),
                "qm_evaluations": int(summary["qm_evaluations"]),
                "final_energy_hartree": float(summary["final_energy_hartree"]),
                "reference_final_energy_hartree": float(case["link_gdv"]["final_energy_hartree"]),
                "absolute_energy_deviation_hartree": energy_delta,
                "aligned_geometry_rmsd_angstrom": geometry_rmsd,
                "approximate_hessian_index": int(summary["final_hessian_index"]),
                "optimizer_summary_sha256": hashlib.sha256(raw).hexdigest(),
                "runtime_method_manifest_sha256": hashlib.sha256(runtime_manifest_raw).hexdigest(),
                "run_attestation_sha256": _sha256(attestation_path),
                "launcher_returncode": int(attestation["returncode"]),
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
        if not result["passed"]:
            result["reason"] = "one or more scientific acceptance checks failed"
    except Exception as exc:
        result["reason"] = f"invalid optimizer summary: {exc}"
    return result


def collect_shard(
    *,
    run_root: Path,
    cases: Sequence[int],
    host: str,
    output: Path,
    contract_path: Path = DEFAULT_CONTRACT,
) -> dict[str, Any]:
    contract = load_baker_ts_regression_contract(contract_path, repository_root=ROOT)
    repository_commit = _repository_commit()
    by_id = {int(case["case_id"]): case for case in contract.cases}
    records = [
        _case_result(
            by_id[case_id],
            summary_path=run_root / by_id[case_id]["name"] / "optimizer_summary.json",
            contract_root=contract.path.parent,
            policy=contract.acceptance_policy,
            expected_commit=repository_commit,
            expected_host=host,
        )
        for case_id in cases
    ]
    payload = {
        "schema": SHARD_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "contract_sha256": _sha256(contract.path),
        "host": host,
        "hostname": socket.gethostname(),
        "run_root": str(run_root.resolve()),
        "case_ids": list(cases),
        "passed": len(records) == len(cases) and all(record["passed"] for record in records),
        "launcher_returncodes": {
            str(record["case_id"]): int(record.get("launcher_returncode", -1)) for record in records
        },
        "cases": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output, payload)
    return payload


def _optimization_command(
    *,
    case_id: int,
    name: str,
    charge: int,
    multiplicity: int,
    run_dir: Path,
    executable: str | None,
    timeout: float,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "matrix_cli",
        "link",
        "optimize",
        str(FROZEN_CHART_MANIFEST.parent / "charts" / f"{name}.xyzin"),
        "--run-dir",
        str(run_dir),
        "--optimized-xyzin",
        str(run_dir / "optimized.xyzin"),
        "--backend",
        "gdv",
        "--route",
        "#p PBE1PBE/def2SVP Force",
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
        "--coordinate-kind",
        "sonic",
        "--stationary-point",
        "transition-state",
        "--max-steps",
        "50",
        "--trust-radius",
        "0.3",
        "--max-trust-radius",
        "0.3",
        "--allow-approximate-final-hessian",
        "--skip-irc",
        "--initial-hessian-seed-backend",
        "gdv",
        "--initial-hessian-seed-route",
        "#p PBE1PBE/def2SVP Freq",
        "--frozen-chart-manifest",
        str(FROZEN_CHART_MANIFEST),
        "--frozen-chart-case",
        str(case_id),
        "--timeout",
        str(timeout),
    ]
    if executable:
        command.extend(("--executable", executable))
    return command


def _run_case(
    *,
    case_id: int,
    case: Mapping[str, Any],
    run_root: Path,
    executable: str | None,
    timeout: float,
    host: str,
    repository_commit: str,
) -> int:
    run_dir = run_root / str(case["name"])
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"qualification run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    command = _optimization_command(
        case_id=case_id,
        name=str(case["name"]),
        charge=int(case["charge"]),
        multiplicity=int(case["multiplicity"]),
        run_dir=run_dir,
        executable=executable,
        timeout=timeout,
    )
    returncode = 125
    timed_out = False
    with atomic_output_path(run_dir / "qualification-launch.log") as temporary_log:
        with temporary_log.open("wb") as stream:
            try:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=timeout,
                    env=os.environ.copy(),
                )
                returncode = completed.returncode
            except subprocess.TimeoutExpired:
                returncode = 124
                timed_out = True
    summary_path = run_dir / "optimizer_summary.json"
    runtime_manifest_path = run_dir / "link_runtime_method_manifest.json"
    attestation = {
        "schema": RUN_ATTESTATION_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "host": host,
        "hostname": socket.gethostname(),
        "case_id": case_id,
        "case_name": str(case["name"]),
        "command": command,
        "command_sha256": _json_sha256(command),
        "returncode": returncode,
        "timed_out": timed_out,
        "frozen_chart_manifest_sha256": _sha256(FROZEN_CHART_MANIFEST),
        "input_xyzin_sha256": _sha256(
            FROZEN_CHART_MANIFEST.parent / "charts" / f"{case['name']}.xyzin"
        ),
        "optimizer_summary_sha256": _sha256(summary_path) if summary_path.is_file() else None,
        "runtime_method_manifest_sha256": (
            _sha256(runtime_manifest_path) if runtime_manifest_path.is_file() else None
        ),
    }
    atomic_json_write(run_dir / "qualification_run.json", attestation)
    return returncode


def run_shard(args: argparse.Namespace) -> int:
    run_root = args.run_root.expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    metadata = _case_metadata()
    repository_commit = _repository_commit()
    returncodes: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                _run_case,
                case_id=case_id,
                case=metadata[case_id],
                run_root=run_root,
                executable=args.executable,
                timeout=args.timeout,
                host=args.host,
                repository_commit=repository_commit,
            ): case_id
            for case_id in args.cases
        }
        for future in as_completed(pending):
            case_id = pending[future]
            try:
                returncodes[case_id] = future.result()
            except Exception as exc:
                returncodes[case_id] = 125
                print(f"case {case_id:02d}: {exc}", file=sys.stderr)
    payload = collect_shard(
        run_root=run_root,
        cases=args.cases,
        host=args.host,
        output=args.output,
        contract_path=args.contract,
    )
    payload["launcher_returncodes"] = {
        str(key): value for key, value in sorted(returncodes.items())
    }
    atomic_json_write(args.output, payload)
    return 0 if payload["passed"] and all(value == 0 for value in returncodes.values()) else 1


def merge_shards(
    *,
    reports: Sequence[Path],
    output: Path,
    contract_path: Path = DEFAULT_CONTRACT,
) -> dict[str, Any]:
    contract = load_baker_ts_regression_contract(contract_path, repository_root=ROOT)
    contract_sha256 = _sha256(contract.path)
    repository_commit = _repository_commit()
    if not reports:
        raise RuntimeError("Baker TS merge requires at least one shard")
    shards = []
    for path in reports:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != SHARD_SCHEMA:
            raise RuntimeError(f"unsupported Baker TS shard schema in {path}")
        if payload.get("contract_sha256") != contract_sha256:
            raise RuntimeError(f"Baker TS shard uses a different contract: {path}")
        if payload.get("repository_commit") != repository_commit:
            raise RuntimeError(f"Baker TS shard uses a different repository commit: {path}")
        host = str(payload.get("host", ""))
        if host not in SUPPORTED_HOSTS:
            raise RuntimeError(f"Baker TS shard has an unsupported host: {path}")
        case_ids = tuple(int(case_id) for case_id in payload.get("case_ids", ()))
        if (
            not case_ids
            or case_ids != tuple(sorted(set(case_ids)))
            or not set(case_ids).issubset(ALL_CASE_IDS)
        ):
            raise RuntimeError(f"Baker TS shard has invalid case identifiers: {path}")
        record_ids = tuple(int(record["case_id"]) for record in payload.get("cases", ()))
        if record_ids != case_ids:
            raise RuntimeError(f"Baker TS shard records do not match its case identifiers: {path}")
        if payload.get("passed") is not True:
            raise RuntimeError(f"Baker TS shard did not pass: {path}")
        returncodes = payload.get("launcher_returncodes")
        if not isinstance(returncodes, dict) or set(returncodes) != {
            str(case_id) for case_id in case_ids
        }:
            raise RuntimeError(f"Baker TS shard has incomplete launcher return codes: {path}")
        if any(value != 0 for value in returncodes.values()):
            raise RuntimeError(f"Baker TS shard contains a failed launcher: {path}")
        shards.append(payload)
    records: dict[int, Mapping[str, Any]] = {}
    duplicates: list[int] = []
    for shard in shards:
        for record in shard["cases"]:
            case_id = int(record["case_id"])
            if case_id in records:
                duplicates.append(case_id)
            records[case_id] = record
    missing = sorted(set(ALL_CASE_IDS) - records.keys())
    unexpected = sorted(set(records) - set(ALL_CASE_IDS))
    ordered = [records[key] for key in sorted(records)]
    passed_cases = sum(bool(record.get("passed")) for record in ordered)
    passed = not missing and not unexpected and not duplicates and passed_cases == 25
    payload = {
        "schema": REPORT_SCHEMA,
        "generated_utc": _generated_utc(),
        "repository_commit": repository_commit,
        "contract_sha256": contract_sha256,
        "hosts": sorted({str(shard["host"]) for shard in shards}),
        "source_reports": [str(path.resolve()) for path in reports],
        "missing_case_ids": missing,
        "unexpected_case_ids": unexpected,
        "duplicate_case_ids": sorted(set(duplicates)),
        "passed_cases": passed_cases,
        "total_cases": len(ordered),
        "total_optimization_steps": sum(
            int(record.get("optimization_steps", 0)) for record in ordered
        ),
        "passed": passed,
        "cases": ordered,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output, payload)
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run-shard")
    run.add_argument("--run-root", type=Path, required=True)
    run.add_argument("--cases", type=_parse_cases, required=True)
    run.add_argument("--host", choices=SUPPORTED_HOSTS, required=True)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--timeout", type=float, default=3600.0)
    run.add_argument("--executable")
    run.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    run.add_argument("--output", type=Path, required=True)
    collect = subparsers.add_parser("collect")
    collect.add_argument("--run-root", type=Path, required=True)
    collect.add_argument("--cases", type=_parse_cases, required=True)
    collect.add_argument("--host", choices=SUPPORTED_HOSTS, required=True)
    collect.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    collect.add_argument("--output", type=Path, required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--report", type=Path, action="append", required=True)
    merge.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    merge.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run-shard":
        if args.workers <= 0:
            raise ValueError("workers must be positive")
        return run_shard(args)
    if args.command == "collect":
        payload = collect_shard(
            run_root=args.run_root,
            cases=args.cases,
            host=args.host,
            output=args.output,
            contract_path=args.contract,
        )
        return 0 if payload["passed"] else 1
    payload = merge_shards(reports=args.report, output=args.output, contract_path=args.contract)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
