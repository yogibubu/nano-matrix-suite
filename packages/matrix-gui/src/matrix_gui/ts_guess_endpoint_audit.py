"""Authorized same-PES endpoint-gradient audit for TS path exploration."""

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

from .ts_guess_protocol import ts_exploration_protocol_path

from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_xtb import read_xtb_point_result, run_xtb_job


TS_ENDPOINT_AUDIT_REQUEST_SCHEMA = "matrix.keymaker.ts_endpoint_audit_request.v1"
TS_ENDPOINT_AUDIT_RESULT_SCHEMA = "matrix.keymaker.ts_endpoint_audit_result.v1"
TS_ENDPOINT_AUDIT_CONTRACT = "SAME_PES_ENDPOINT_ANALYTIC_GRADIENT_GFN2_XTB_V1"


@dataclass(frozen=True)
class PreparedTransitionStateEndpointAudit:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def prepare_transition_state_endpoint_audit(
    exploration_manifest: Path | str,
    *,
    tier3_result: Path | str,
    executable: str = "xtb",
    gradient_tolerance_hartree_per_bohr: float = 1.0e-3,
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateEndpointAudit:
    """Freeze a two-gradient endpoint audit without launching calculations."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    result_path = Path(tier3_result).expanduser().resolve()
    manifest = _read_object(manifest_path)
    result = _read_object(result_path)
    if manifest.get("scientific_path") != "transition_state_search":
        raise ValueError("endpoint audit requires a TS-search manifest")
    if str(manifest.get("method", "")).casefold() != "gfn2-xtb":
        raise ValueError("endpoint audit must use the same GFN2-xTB exploration surface")
    if result.get("status") != "TIER3_INCOMPLETE_AT_SAFETY_BOUND":
        raise ValueError("endpoint audit requires the documented incomplete Tier-3 result")
    tolerance = float(gradient_tolerance_hartree_per_bohr)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("endpoint gradient tolerance must be finite and positive")
    endpoints = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["canonical_endpoint_geometries"]
    )
    if len(endpoints) != 2:
        raise ValueError("endpoint audit requires exactly two canonical minima")
    protocol = ts_exploration_protocol_path()
    implementation_paths = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (run_transition_state_endpoint_audit, run_xtb_job, read_xtb_point_result)
    )
    protected = tuple(dict.fromkeys((manifest_path, result_path, protocol, *endpoints, *implementation_paths)))
    for path in protected:
        if not path.is_file():
            raise ValueError(f"invalid endpoint-audit protected input: {path}")

    root = manifest_path.parent / "endpoint-stationarity-audit"
    if root.exists():
        raise FileExistsError(f"endpoint-audit directory already exists: {root}")
    root.mkdir()
    points = []
    for index, endpoint in enumerate(endpoints):
        workdir = root / f"endpoint-{index:03d}"
        workdir.mkdir()
        input_path = workdir / "xtb.xyz"
        input_path.write_bytes(endpoint.read_bytes())
        points.append(
            {
                "index": index,
                "source_geometry": str(endpoint),
                "input_path": str(input_path),
                "input_sha256": _sha256(input_path),
                "workdir": str(workdir),
            }
        )
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=2,
    )
    request_path = root / "endpoint-audit-request.json"
    request = {
        "schema": TS_ENDPOINT_AUDIT_REQUEST_SCHEMA,
        "contract": TS_ENDPOINT_AUDIT_CONTRACT,
        "exploration_manifest": str(manifest_path),
        "tier3_result": str(result_path),
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "executable": str(executable),
        "options": ["--grad", "--gfn", "2"],
        "gradient_tolerance_hartree_per_bohr": tolerance,
        "maximum_energy_evaluations": 2,
        "maximum_gradient_evaluations": 2,
        "timeout_seconds_per_endpoint": float(timeout_seconds),
        "resources": resources.to_dict(),
        "points": points,
    }
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_endpoint_audit",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.endpoint_gradient_audit.v1/xtb",
        host="local",
        workdir=root,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    plan_path = root / "calculation-launch-plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PreparedTransitionStateEndpointAudit(str(request_path), str(plan_path), plan)


def run_transition_state_endpoint_audit(request_path: Path | str) -> dict[str, object]:
    """Evaluate analytic GFN2-xTB endpoint gradients under one parent authorization."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    _validate_request(request, source)
    resources = CalculationResources.from_dict(request["resources"])
    child_resources = CalculationResources(
        process_count=resources.process_count,
        threads_per_process=resources.threads_per_process,
        memory_per_job_gb=resources.memory_per_job_gb,
        concurrent_jobs=1,
    )

    def evaluate(raw: Mapping[str, object]) -> dict[str, object]:
        index = int(raw["index"])
        input_path = Path(str(raw["input_path"])).expanduser().resolve()
        workdir = Path(str(raw["workdir"])).expanduser().resolve()
        run = run_xtb_job(
            workdir,
            executable=str(request["executable"]),
            input_path=input_path,
            timeout=float(request["timeout_seconds_per_endpoint"]),
            env={
                "OMP_NUM_THREADS": str(child_resources.threads_per_job),
                "MKL_NUM_THREADS": str(child_resources.threads_per_job),
                "OPENBLAS_NUM_THREADS": str(child_resources.threads_per_job),
            },
            extra_args=tuple(str(value) for value in request["options"]),
            resources=child_resources,
        )
        if run.success is not True:
            raise RuntimeError(f"endpoint {index} xTB gradient failed: {run.message}")
        parsed = read_xtb_point_result(run.output_path, geometry=input_path, require_gradient=True)
        if not parsed.normal_termination or parsed.gradient_hartree_per_bohr is None:
            raise RuntimeError(f"endpoint {index} lacks a normal analytic gradient")
        gradient = np.asarray(parsed.gradient_hartree_per_bohr, dtype=float)
        return {
            "index": index,
            "source_geometry": raw["source_geometry"],
            "energy_hartree": float(parsed.energy_hartree),
            "gradient_max_abs_hartree_per_bohr": float(np.max(np.abs(gradient))),
            "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient * gradient))),
            "gradient_l2_hartree_per_bohr": float(np.linalg.norm(gradient)),
            "output": str(run.output_path),
        }

    completed: dict[int, dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(evaluate, raw): int(raw["index"])
            for raw in request["points"]
            if isinstance(raw, Mapping)
        }
        for future in as_completed(futures):
            record = future.result()
            completed[int(record["index"])] = record
    endpoints = [completed[index] for index in range(2)]
    tolerance = float(request["gradient_tolerance_hartree_per_bohr"])
    stationary = all(
        float(record["gradient_l2_hartree_per_bohr"]) <= tolerance for record in endpoints
    )
    payload = {
        "schema": TS_ENDPOINT_AUDIT_RESULT_SCHEMA,
        "status": (
            "ENDPOINTS_STATIONARY_BY_GRADIENT"
            if stationary
            else "ENDPOINT_REOPTIMIZATION_REQUIRED"
        ),
        "request_path": str(source),
        "gradient_tolerance_hartree_per_bohr": tolerance,
        "endpoints": endpoints,
        "energy_evaluations": 2,
        "gradient_evaluations": 2,
    }
    (source.parent / "endpoint-audit-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_ENDPOINT_AUDIT_REQUEST_SCHEMA:
        raise ValueError("unsupported endpoint-audit request")
    if request.get("contract") != TS_ENDPOINT_AUDIT_CONTRACT:
        raise ValueError("unsupported endpoint-audit contract")
    points = request.get("points")
    if not isinstance(points, list) or len(points) != 2:
        raise ValueError("endpoint audit requires two frozen points")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid endpoint-audit protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"endpoint-audit protected input changed: {path}")
    for raw in points:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid endpoint-audit point")
        input_path = Path(str(raw["input_path"])).expanduser().resolve()
        if _sha256(input_path) != str(raw["input_sha256"]):
            raise ValueError(f"endpoint-audit point input changed: {input_path}")
    manifest = Path(str(request["exploration_manifest"])).expanduser().resolve()
    if source.parent != manifest.parent / "endpoint-stationarity-audit":
        raise ValueError("endpoint-audit directory contradicts its exploration manifest")


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit TS-path endpoint gradients")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_transition_state_endpoint_audit(args.request)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparedTransitionStateEndpointAudit",
    "TS_ENDPOINT_AUDIT_CONTRACT",
    "TS_ENDPOINT_AUDIT_REQUEST_SCHEMA",
    "TS_ENDPOINT_AUDIT_RESULT_SCHEMA",
    "prepare_transition_state_endpoint_audit",
    "run_transition_state_endpoint_audit",
]
