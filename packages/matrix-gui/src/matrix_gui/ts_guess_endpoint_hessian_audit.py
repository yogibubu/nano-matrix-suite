"""Authorized exact-Hessian audit of already converged TS-path endpoints."""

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

from matrix_chem import read_xyz, write_xyz
from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_link.optimizer import _exact_cartesian_frequencies_cm
from matrix_xtb import hessian_input_from_xtb_files, read_xtb_point_result, run_xtb_job


TS_ENDPOINT_HESSIAN_AUDIT_REQUEST_SCHEMA = (
    "matrix.keymaker.ts_endpoint_hessian_audit_request.v1"
)
TS_ENDPOINT_HESSIAN_AUDIT_RESULT_SCHEMA = (
    "matrix.keymaker.ts_endpoint_hessian_audit_result.v1"
)
TS_ENDPOINT_HESSIAN_AUDIT_CONTRACT = "EXACT_NATIVE_GFN2_XTB_ENDPOINT_HESSIANS_V1"


@dataclass(frozen=True)
class PreparedTransitionStateEndpointHessianAudit:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def prepare_transition_state_endpoint_hessian_audit(
    endpoint_optimization_directory: Path | str,
    *,
    executable: str = "xtb",
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateEndpointHessianAudit:
    """Extract converged geometries and freeze two native xTB Hessian jobs."""

    optimization_root = Path(endpoint_optimization_directory).expanduser().resolve()
    original_request = optimization_root / "endpoint-optimization-request.json"
    if not original_request.is_file():
        raise ValueError("endpoint Hessian audit requires the frozen optimization request")
    root = optimization_root / "exact-hessian-audit"
    if root.exists():
        raise FileExistsError(f"endpoint Hessian-audit directory already exists: {root}")
    root.mkdir()
    points: list[dict[str, object]] = []
    scientific_inputs: list[Path] = [original_request]
    for index in range(2):
        endpoint_root = optimization_root / f"endpoint-{index:03d}"
        summary_path = endpoint_root / "link" / "optimizer_summary.json"
        summary = _read_object(summary_path)
        iterations = summary.get("iterations")
        if summary.get("converged") is not True or not isinstance(iterations, list):
            raise ValueError(f"endpoint {index} lacks a converged LINK minimum")
        evaluations = sorted((endpoint_root / "link" / "points").glob("eval_*.json"))
        if not evaluations:
            raise ValueError(f"endpoint {index} lacks a final LINK evaluation")
        final_evaluation = evaluations[-1]
        evaluated = _read_object(final_evaluation)
        coordinates = np.asarray(evaluated["backend_coordinates_angstrom"], dtype=float)
        atoms = read_xyz(endpoint_root / "input.xyz").atoms
        workdir = root / f"endpoint-{index:03d}"
        workdir.mkdir()
        geometry = workdir / "optimized.xyz"
        write_xyz(
            geometry,
            atoms,
            coordinates,
            comment=f"Converged symmetry-preserving LINK endpoint {index}",
            precision=16,
        )
        points.append(
            {
                "index": index,
                "geometry": str(geometry),
                "geometry_sha256": _sha256(geometry),
                "workdir": str(workdir),
                "optimization_summary": str(summary_path),
                "optimization_iterations": len(iterations),
                "optimization_energy_hartree": float(summary["final_energy_hartree"]),
            }
        )
        scientific_inputs.extend((summary_path, final_evaluation, endpoint_root / "input.xyzin"))
    protocol = ts_exploration_protocol_path()
    implementations = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (
            run_transition_state_endpoint_hessian_audit,
            run_xtb_job,
            hessian_input_from_xtb_files,
            _exact_cartesian_frequencies_cm,
        )
    )
    protected = tuple(dict.fromkeys((*scientific_inputs, protocol, *implementations)))
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=2,
    )
    request_path = root / "endpoint-hessian-audit-request.json"
    request = {
        "schema": TS_ENDPOINT_HESSIAN_AUDIT_REQUEST_SCHEMA,
        "contract": TS_ENDPOINT_HESSIAN_AUDIT_CONTRACT,
        "endpoint_optimization_directory": str(optimization_root),
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "executable": str(executable),
        "options": ["--hess", "--gfn", "2"],
        "exact_hessian_required": True,
        "maximum_hessian_evaluations": 2,
        "timeout_seconds_per_endpoint": float(timeout_seconds),
        "resources": resources.to_dict(),
        "points": points,
    }
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_endpoint_hessian_audit",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/minimum.endpoint_pair.exact_hessian.v1/xtb",
        host="local",
        workdir=root,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    plan_path = root / "calculation-launch-plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PreparedTransitionStateEndpointHessianAudit(str(request_path), str(plan_path), plan)


def run_transition_state_endpoint_hessian_audit(request_path: Path | str) -> dict[str, object]:
    """Compute and classify the two full Cartesian endpoint Hessians."""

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
        geometry = Path(str(raw["geometry"])).expanduser().resolve()
        workdir = Path(str(raw["workdir"])).expanduser().resolve()
        output = workdir / "xtb-hessian.out"
        run = run_xtb_job(
            workdir,
            executable=str(request["executable"]),
            input_path=geometry,
            output_path=output,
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
            raise RuntimeError(f"endpoint {index} exact Hessian failed: {run.message}")
        point = read_xtb_point_result(output, geometry=geometry, require_gradient=False)
        hessian = hessian_input_from_xtb_files(
            workdir / "hessian",
            geometry=geometry,
            output=output,
        )
        xyz = read_xyz(geometry)
        frequencies = _exact_cartesian_frequencies_cm(
            xyz.atoms,
            xyz.coordinates_angstrom,
            hessian.cartesian_hessian,
        )
        imaginary = [float(value) for value in frequencies if value < -1.0e-6]
        final_evaluations = sorted(
            (Path(str(raw["optimization_summary"])).parent / "points").glob("eval_*.json")
        )
        if not final_evaluations:
            raise RuntimeError(f"endpoint {index} lacks its converged LINK gradient")
        final_evaluation = _read_object(final_evaluations[-1])
        gradient = np.asarray(final_evaluation["gradient_hartree_per_bohr"], dtype=float)
        return {
            "index": index,
            "optimized_geometry": str(geometry),
            "optimization_iterations": raw["optimization_iterations"],
            "energy_hartree": float(point.energy_hartree),
            "gradient_l2_hartree_per_bohr": float(np.linalg.norm(gradient)),
            "exact_hessian": True,
            "hessian_index": len(imaginary),
            "frequencies_cm": list(frequencies),
            "imaginary_frequencies_cm": imaginary,
            "output": str(output),
            "hessian": str(workdir / "hessian"),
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
    valid = all(int(item["hessian_index"]) == 0 for item in endpoints)
    payload = {
        "schema": TS_ENDPOINT_HESSIAN_AUDIT_RESULT_SCHEMA,
        "status": (
            "ENDPOINTS_READY_FOR_PATH_REBUILD"
            if valid
            else "ENDPOINT_NOT_A_MINIMUM_ON_EXPLORATION_SURFACE"
        ),
        "request_path": str(source),
        "endpoints": endpoints,
        "hessian_evaluations": 2,
    }
    (source.parent / "endpoint-hessian-audit-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def collect_completed_transition_state_endpoint_hessian_audit(
    request_path: Path | str,
) -> dict[str, object]:
    """Collect two completed Hessians without launching electronic calculations."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    if request.get("schema") != TS_ENDPOINT_HESSIAN_AUDIT_REQUEST_SCHEMA:
        raise ValueError("unsupported completed endpoint Hessian-audit request")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid completed endpoint Hessian-audit protected input")
        path = Path(str(raw["path"])).expanduser().resolve()
        if path.suffix == ".py":
            continue
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"endpoint Hessian-audit scientific input changed: {path}")
    records: list[dict[str, object]] = []
    for raw in request["points"]:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid completed endpoint Hessian-audit point")
        geometry = Path(str(raw["geometry"])).expanduser().resolve()
        workdir = Path(str(raw["workdir"])).expanduser().resolve()
        output = workdir / "xtb-hessian.out"
        if _sha256(geometry) != str(raw["geometry_sha256"]):
            raise ValueError(f"completed endpoint Hessian geometry changed: {geometry}")
        point = read_xtb_point_result(output, geometry=geometry, require_gradient=False)
        if not point.normal_termination:
            raise RuntimeError(f"endpoint {raw['index']} Hessian lacks normal termination")
        hessian = hessian_input_from_xtb_files(
            workdir / "hessian",
            geometry=geometry,
            output=output,
        )
        xyz = read_xyz(geometry)
        frequencies = _exact_cartesian_frequencies_cm(
            xyz.atoms,
            xyz.coordinates_angstrom,
            hessian.cartesian_hessian,
        )
        imaginary = [float(value) for value in frequencies if value < -1.0e-6]
        final_evaluations = sorted(
            (Path(str(raw["optimization_summary"])).parent / "points").glob("eval_*.json")
        )
        if not final_evaluations:
            raise RuntimeError(f"endpoint {raw['index']} lacks its converged LINK gradient")
        final_evaluation = _read_object(final_evaluations[-1])
        gradient = np.asarray(final_evaluation["gradient_hartree_per_bohr"], dtype=float)
        records.append(
            {
                "index": int(raw["index"]),
                "optimized_geometry": str(geometry),
                "optimization_iterations": raw["optimization_iterations"],
                "energy_hartree": float(point.energy_hartree),
                "gradient_l2_hartree_per_bohr": float(np.linalg.norm(gradient)),
                "exact_hessian": True,
                "hessian_index": len(imaginary),
                "frequencies_cm": list(frequencies),
                "imaginary_frequencies_cm": imaginary,
                "output": str(output),
                "hessian": str(workdir / "hessian"),
            }
        )
    records.sort(key=lambda item: int(item["index"]))
    valid = all(int(item["hessian_index"]) == 0 for item in records)
    payload = {
        "schema": TS_ENDPOINT_HESSIAN_AUDIT_RESULT_SCHEMA,
        "status": (
            "ENDPOINTS_READY_FOR_PATH_REBUILD"
            if valid
            else "ENDPOINT_NOT_A_MINIMUM_ON_EXPLORATION_SURFACE"
        ),
        "request_path": str(source),
        "endpoints": records,
        "hessian_evaluations": 2,
        "collected_without_qm_rerun": True,
    }
    result_path = source.parent / "endpoint-hessian-audit-results.json"
    if result_path.exists():
        raise FileExistsError(f"endpoint Hessian-audit result already exists: {result_path}")
    result_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_ENDPOINT_HESSIAN_AUDIT_REQUEST_SCHEMA:
        raise ValueError("unsupported endpoint Hessian-audit request")
    if request.get("contract") != TS_ENDPOINT_HESSIAN_AUDIT_CONTRACT:
        raise ValueError("unsupported endpoint Hessian-audit contract")
    if request.get("exact_hessian_required") is not True:
        raise ValueError("endpoint Hessian audit cannot accept approximate Hessians")
    points = request.get("points")
    if not isinstance(points, list) or len(points) != 2:
        raise ValueError("endpoint Hessian audit requires two points")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid endpoint Hessian-audit protected input")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"endpoint Hessian-audit input changed: {path}")
    for raw in points:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid endpoint Hessian-audit point")
        geometry = Path(str(raw["geometry"])).expanduser().resolve()
        if _sha256(geometry) != str(raw["geometry_sha256"]):
            raise ValueError(f"endpoint Hessian geometry changed: {geometry}")
    optimization_root = Path(str(request["endpoint_optimization_directory"])).resolve()
    if source.parent != optimization_root / "exact-hessian-audit":
        raise ValueError("endpoint Hessian-audit directory contradicts its optimization")


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit exact endpoint Hessians")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_transition_state_endpoint_hessian_audit(args.request)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparedTransitionStateEndpointHessianAudit",
    "TS_ENDPOINT_HESSIAN_AUDIT_CONTRACT",
    "TS_ENDPOINT_HESSIAN_AUDIT_REQUEST_SCHEMA",
    "TS_ENDPOINT_HESSIAN_AUDIT_RESULT_SCHEMA",
    "collect_completed_transition_state_endpoint_hessian_audit",
    "prepare_transition_state_endpoint_hessian_audit",
    "run_transition_state_endpoint_hessian_audit",
]
