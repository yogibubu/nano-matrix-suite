"""Authorized same-PES optimization of the two minima that anchor a TS path."""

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

from matrix_chem import atomic_mass, read_molecular_symmetry, read_xyz, write_xyz
from matrix_chem.symmetry import symmetrize_cartesian_gradient
from matrix_chem.topology.elements import atomic_number
from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_link import OptimizerSettings, QMScanBackend, coordinate_model_from_xyzin, optimize_geometry
from matrix_link.protocol_manifest import validate_runtime_optimizer_settings
from matrix_oracle import analyze_structure, write_oracle_sonic_contract_from_xyzin
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_smith import (
    read_gic_definition_from_xyzin,
    validate_molecular_vibrational_irrep_counts,
    write_gic_definition_from_oracle_contract,
)
from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative

from .ts_guess_endpoint_audit import TS_ENDPOINT_AUDIT_RESULT_SCHEMA


TS_ENDPOINT_OPTIMIZATION_REQUEST_SCHEMA = (
    "matrix.keymaker.ts_endpoint_optimization_request.v1"
)
TS_ENDPOINT_OPTIMIZATION_RESULT_SCHEMA = (
    "matrix.keymaker.ts_endpoint_optimization_result.v1"
)
TS_ENDPOINT_OPTIMIZATION_CONTRACT = (
    "SYMMETRY_PRESERVING_ORACLE_SMITH_LINK_GFN2_XTB_EXACT_HESSIAN_V2"
)
LEGACY_TS_ENDPOINT_OPTIMIZATION_CONTRACT = (
    "SYMMETRY_PRESERVING_ORACLE_SMITH_LINK_GFN2_XTB_EXACT_HESSIAN_V1"
)
SUPPORTED_TS_ENDPOINT_OPTIMIZATION_CONTRACTS = (
    LEGACY_TS_ENDPOINT_OPTIMIZATION_CONTRACT,
    TS_ENDPOINT_OPTIMIZATION_CONTRACT,
)


@dataclass(frozen=True)
class PreparedTransitionStateEndpointOptimization:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def prepare_transition_state_endpoint_optimization(
    exploration_manifest: Path | str,
    *,
    endpoint_audit_result: Path | str | None = None,
    executable: str = "xtb",
    maximum_steps_per_endpoint: int = 30,
    threads: int = 1,
    memory_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateEndpointOptimization:
    """Build both standard minimum charts and freeze a two-endpoint LINK plan."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    manifest = _read_object(manifest_path)
    audit_path = (
        None
        if endpoint_audit_result is None
        else Path(endpoint_audit_result).expanduser().resolve()
    )
    if audit_path is None:
        input_status = "UNQUALIFIED_ENDPOINT_CANDIDATES"
    else:
        audit = _read_object(audit_path)
        if audit.get("schema") != TS_ENDPOINT_AUDIT_RESULT_SCHEMA:
            raise ValueError("endpoint optimization requires a supported gradient audit")
        if audit.get("status") != "ENDPOINT_REOPTIMIZATION_REQUIRED":
            raise ValueError(
                "endpoint optimization requires a failed same-PES stationarity audit"
            )
        input_status = "FAILED_SAME_PES_STATIONARITY_AUDIT"
    if manifest.get("scientific_path") != "transition_state_search":
        raise ValueError("endpoint optimization requires a TS-search manifest")
    if str(manifest.get("method", "")).casefold() != "gfn2-xtb":
        raise ValueError("endpoint optimization must use the GFN2-xTB exploration surface")
    charge = int(manifest.get("charge", 0))
    multiplicity = int(manifest.get("multiplicity", 1))
    if multiplicity < 1:
        raise ValueError("endpoint multiplicity must be positive")
    if int(maximum_steps_per_endpoint) <= 0:
        raise ValueError("endpoint maximum steps must be positive")
    endpoints = tuple(
        Path(str(value)).expanduser().resolve()
        for value in manifest["canonical_endpoint_geometries"]
    )
    if len(endpoints) != 2 or any(not path.is_file() for path in endpoints):
        raise ValueError("endpoint optimization requires two canonical geometries")
    for index, source in enumerate(endpoints):
        endpoint_geometry = read_xyz(source)
        endpoint_state = (
            0 if endpoint_geometry.charge is None else int(endpoint_geometry.charge),
            1
            if endpoint_geometry.multiplicity is None
            else int(endpoint_geometry.multiplicity),
        )
        if endpoint_state != (charge, multiplicity):
            raise ValueError(
                f"endpoint {index} electronic state {endpoint_state} contradicts "
                f"manifest state {(charge, multiplicity)}"
            )

    root = manifest_path.parent / "endpoint-minimum-optimization"
    if root.exists():
        raise FileExistsError(f"endpoint-optimization directory already exists: {root}")
    root.mkdir()
    points: list[dict[str, object]] = []
    for index, source in enumerate(endpoints):
        workdir = root / f"endpoint-{index:03d}"
        workdir.mkdir()
        input_xyz = workdir / "input.xyz"
        input_xyz.write_bytes(source.read_bytes())
        xyzin = workdir / "input.xyzin"
        analysis = analyze_structure(
            input_xyz,
            xyzin,
            source_kind="xyz",
            cartesian_symmetrization="retain",
        )
        if analysis.status != "PASS":
            raise RuntimeError(f"endpoint {index} ORACLE analysis failed: {analysis.status}")
        write_oracle_sonic_contract_from_xyzin(xyzin)
        definition = write_gic_definition_from_oracle_contract(
            xyzin,
            symmetrize=True,
            scientific_path="MINIMUM",
        )
        model = coordinate_model_from_xyzin(
            xyzin,
            kind="sonic",
            task_regime="MINIMUM",
            sonic_definition=definition,
        )
        if not model.labels:
            raise RuntimeError(f"endpoint {index} has no totally symmetric minimum coordinates")
        points.append(
            {
                "index": index,
                "source_geometry": str(source),
                "input_xyz": str(input_xyz),
                "input_xyzin": str(xyzin),
                "input_xyzin_sha256": _sha256(xyzin),
                "point_group": definition.point_group,
                "active_coordinate_count": len(model.labels),
                "charge": charge,
                "multiplicity": multiplicity,
                "workdir": str(workdir),
            }
        )

    protocol = ts_exploration_protocol_path()
    implementations = tuple(
        Path(str(inspect.getsourcefile(value))).resolve()
        for value in (
            run_transition_state_endpoint_optimization,
            analyze_structure,
            write_oracle_sonic_contract_from_xyzin,
            write_gic_definition_from_oracle_contract,
            read_gic_definition_from_xyzin,
            validate_molecular_vibrational_irrep_counts,
            coordinate_model_from_xyzin,
            optimize_geometry,
            validate_runtime_optimizer_settings,
            read_xyz,
            atomic_mass,
            symmetrize_cartesian_gradient,
            cartesian_normal_modes_from_hessian,
            analytic_primitive_second_derivative,
        )
    )
    protected = tuple(
        dict.fromkeys(
            (
                manifest_path,
                *((audit_path,) if audit_path is not None else ()),
                protocol,
                *endpoints,
                *(Path(str(point["input_xyzin"])) for point in points),
                *implementations,
            )
        )
    )
    for path in protected:
        if not path.is_file():
            raise ValueError(f"invalid endpoint-optimization protected input: {path}")
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads),
        memory_per_job_gb=float(memory_gb),
        concurrent_jobs=2,
    )
    request_path = root / "endpoint-optimization-request.json"
    request = {
        "schema": TS_ENDPOINT_OPTIMIZATION_REQUEST_SCHEMA,
        "contract": TS_ENDPOINT_OPTIMIZATION_CONTRACT,
        "exploration_manifest": str(manifest_path),
        "endpoint_input_status": input_status,
        "endpoint_audit_result": (
            None if audit_path is None else str(audit_path)
        ),
        "protected_inputs": [
            {"path": str(path), "sha256": _sha256(path)} for path in protected
        ],
        "backend": "xtb",
        "method": "GFN2-xTB",
        "charge": charge,
        "multiplicity": multiplicity,
        "executable": str(executable),
        "maximum_steps_per_endpoint": int(maximum_steps_per_endpoint),
        "stationary_point": "minimum",
        "symmetry_policy": "PRESERVE_ORACLE_POINT_GROUP",
        "exact_final_hessian_required": True,
        "timeout_seconds_per_evaluation": float(timeout_seconds),
        "resources": resources.to_dict(),
        "points": points,
    }
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_endpoint_optimization",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/minimum.endpoint_pair.v1/LINK/xtb",
        host="local",
        workdir=root,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    plan_path = root / "calculation-launch-plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PreparedTransitionStateEndpointOptimization(str(request_path), str(plan_path), plan)


def run_transition_state_endpoint_optimization(request_path: Path | str) -> dict[str, object]:
    """Optimize both endpoint minima and require exact index-zero Hessians."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    _validate_request(request, source)
    resources = CalculationResources.from_dict(request["resources"])

    def optimize(raw: Mapping[str, object]) -> dict[str, object]:
        index = int(raw["index"])
        xyzin = Path(str(raw["input_xyzin"])).expanduser().resolve()
        model = coordinate_model_from_xyzin(xyzin, kind="sonic", task_regime="MINIMUM")
        charge = int(raw.get("charge", request.get("charge", 0)))
        multiplicity = int(raw.get("multiplicity", request.get("multiplicity", 1)))
        backend = QMScanBackend(
            "xtb",
            route="--gfn 2",
            charge=charge,
            multiplicity=multiplicity,
            executable=str(request["executable"]),
            timeout=float(request["timeout_seconds_per_evaluation"]),
            properties=("energy", "gradient", "hessian"),
            processors=resources.threads_per_job,
            memory_gb=max(1, int(np.ceil(resources.memory_per_job_gb))),
            env={
                "OMP_NUM_THREADS": str(resources.threads_per_job),
                "MKL_NUM_THREADS": str(resources.threads_per_job),
                "OPENBLAS_NUM_THREADS": str(resources.threads_per_job),
            },
        )
        settings = OptimizerSettings(
            max_steps=int(request["maximum_steps_per_endpoint"]),
            convergence_profile="stationary",
            stationary_point="minimum",
            compute_final_hessian=True,
            require_exact_final_hessian=True,
            verify_irc=False,
            coordinate_schedule="inter-intra-micro",
            coordinate_parallel_workers=1,
            resume=True,
        )
        results = []
        result = optimize_geometry(
            xyzin,
            run_dir=Path(str(raw["workdir"])) / "link",
            coordinate_model=model,
            backend=backend,
            settings=settings,
            timeout=float(request["timeout_seconds_per_evaluation"]),
        )
        results.append(result)
        recovery_count = 0
        while (
            not result.converged
            and result.exact_final_hessian
            and result.final_hessian_index > 0
            and recovery_count < 2
        ):
            consumed_steps = sum(len(item.iterations) for item in results)
            remaining_steps = int(request["maximum_steps_per_endpoint"]) - consumed_steps
            if remaining_steps <= 0:
                break
            recovery_count += 1
            recovery_xyzin = _prepare_exact_minimum_index_recovery(
                result,
                source_xyzin=xyzin,
                recovery_root=Path(str(raw["workdir"]))
                / f"minimum-index-recovery-{recovery_count:03d}",
                expected_point_group=str(raw["point_group"]),
                charge=charge,
                multiplicity=multiplicity,
            )
            recovery_model = coordinate_model_from_xyzin(
                recovery_xyzin,
                kind="sonic",
                task_regime="MINIMUM",
            )
            recovery_settings = OptimizerSettings(
                max_steps=remaining_steps,
                convergence_profile="stationary",
                stationary_point="minimum",
                compute_final_hessian=True,
                require_exact_final_hessian=True,
                verify_irc=False,
                coordinate_schedule="inter-intra-micro",
                coordinate_parallel_workers=1,
                resume=True,
            )
            result = optimize_geometry(
                recovery_xyzin,
                run_dir=Path(str(raw["workdir"])) / f"link-recovery-{recovery_count:03d}",
                coordinate_model=recovery_model,
                backend=backend,
                settings=recovery_settings,
                timeout=float(request["timeout_seconds_per_evaluation"]),
            )
            results.append(result)
        if not result.converged:
            raise RuntimeError(f"endpoint {index} did not converge: {result.status}")
        if not result.exact_final_hessian or result.final_hessian_index != 0:
            raise RuntimeError(
                f"endpoint {index} failed exact minimum verification: "
                f"exact={result.exact_final_hessian} index={result.final_hessian_index}"
            )
        output = Path(str(raw["workdir"])) / "optimized.xyz"
        write_xyz(
            output,
            result.atoms,
            result.final_coordinates_angstrom,
            comment=(
                f"GFN2-xTB optimized endpoint minimum {index}; "
                f"charge={charge}; multiplicity={multiplicity}"
            ),
            precision=16,
        )
        return {
            "index": index,
            "source_geometry": raw["source_geometry"],
            "optimized_geometry": str(output),
            "point_group": raw["point_group"],
            "active_coordinate_count": raw["active_coordinate_count"],
            "iterations": sum(len(item.iterations) for item in results),
            "minimum_index_recovery_cycles": recovery_count,
            "energy_hartree": float(result.final_energy_hartree),
            "energy_evaluations": sum(int(item.energy_evaluations) for item in results),
            "gradient_evaluations": sum(int(item.gradient_evaluations) for item in results),
            "hessian_evaluations": sum(int(item.hessian_evaluations) for item in results),
            "exact_final_hessian": bool(result.exact_final_hessian),
            "final_hessian_index": int(result.final_hessian_index),
            "frequencies_cm": list(result.final_frequencies_cm),
            "summary": str(result.summary_path),
        }

    completed: dict[int, dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(optimize, raw): int(raw["index"])
            for raw in request["points"]
            if isinstance(raw, Mapping)
        }
        for future in as_completed(futures):
            record = future.result()
            completed[int(record["index"])] = record
    endpoints = [completed[index] for index in range(2)]
    payload = {
        "schema": TS_ENDPOINT_OPTIMIZATION_RESULT_SCHEMA,
        "status": "ENDPOINTS_READY_FOR_PATH_REBUILD",
        "request_path": str(source),
        "endpoints": endpoints,
        "energy_evaluations": sum(int(item["energy_evaluations"]) for item in endpoints),
        "gradient_evaluations": sum(int(item["gradient_evaluations"]) for item in endpoints),
        "hessian_evaluations": sum(int(item["hessian_evaluations"]) for item in endpoints),
    }
    (source.parent / "endpoint-optimization-results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _prepare_exact_minimum_index_recovery(
    result,
    *,
    source_xyzin: Path,
    recovery_root: Path,
    expected_point_group: str,
    charge: int,
    multiplicity: int,
) -> Path:
    """Displace a false minimum along its exact lowest vibrational mode."""

    hessian_path = result.final_cartesian_hessian_path
    if hessian_path is None or not Path(hessian_path).is_file():
        raise RuntimeError("minimum index recovery requires the exact Cartesian Hessian")
    payload = _read_object(Path(hessian_path))
    coordinates = np.asarray(result.final_coordinates_angstrom, dtype=float)
    hessian = np.asarray(payload["hessian"], dtype=float)
    masses = np.asarray(
        [atomic_mass(int(atomic_number(atom) or 0)) for atom in result.atoms],
        dtype=float,
    )
    modes = cartesian_normal_modes_from_hessian(
        hessian,
        masses,
        coordinates * 1.8897261246257702,
        source="exact minimum-index recovery Hessian",
    )
    negative = np.flatnonzero(np.asarray(modes.frequencies_cm, dtype=float) < -1.0e-6)
    if not len(negative):
        raise RuntimeError("minimum index recovery found no exact negative vibrational mode")
    direction = np.asarray(modes.cartesian_directions[int(negative[0])], dtype=float)
    symmetry = read_molecular_symmetry(source_xyzin)
    invariant = symmetrize_cartesian_gradient(direction, symmetry)
    residual = float(np.linalg.norm(direction - invariant) / max(np.linalg.norm(direction), 1.0e-15))
    if residual > 1.0e-7:
        raise RuntimeError(
            "minimum index recovery would lower the retained symmetry; explicit consent is required"
        )
    direction = invariant
    scale = float(np.max(np.linalg.norm(direction, axis=1), initial=0.0))
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("minimum index recovery mode is numerically null")
    direction /= scale
    source_coordinates = np.asarray(read_xyz(Path(source_xyzin)).coordinates_angstrom, dtype=float)
    continuation = float(np.sum((source_coordinates - coordinates) * direction))
    if abs(continuation) <= 1.0e-12:
        flat = direction.reshape(-1)
        pivot = int(np.argmax(np.abs(flat)))
        sign = 1.0 if flat[pivot] >= 0.0 else -1.0
    else:
        sign = 1.0 if continuation >= 0.0 else -1.0
    displaced = coordinates + sign * 0.04 * direction
    recovery_root.mkdir(parents=True, exist_ok=False)
    xyz = recovery_root / "input.xyz"
    write_xyz(
        xyz,
        result.atoms,
        displaced,
        comment=(
            "Exact-Hessian downhill minimum-index recovery; "
            f"charge={charge}; multiplicity={multiplicity}"
        ),
        precision=16,
    )
    xyzin = recovery_root / "input.xyzin"
    analysis = analyze_structure(
        xyz,
        xyzin,
        source_kind="xyz",
        cartesian_symmetrization="retain",
    )
    if analysis.status != "PASS":
        raise RuntimeError(f"minimum index recovery ORACLE analysis failed: {analysis.status}")
    write_oracle_sonic_contract_from_xyzin(xyzin)
    definition = write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        scientific_path="MINIMUM",
    )
    if expected_point_group != "C1" and definition.point_group != expected_point_group:
        raise RuntimeError(
            "minimum index recovery changed the retained point group "
            f"from {expected_point_group} to {definition.point_group}"
        )
    read_gic_definition_from_xyzin(xyzin)
    return xyzin


def _validate_request(request: Mapping[str, object], source: Path) -> None:
    if request.get("schema") != TS_ENDPOINT_OPTIMIZATION_REQUEST_SCHEMA:
        raise ValueError("unsupported endpoint-optimization request")
    if request.get("contract") not in SUPPORTED_TS_ENDPOINT_OPTIMIZATION_CONTRACTS:
        raise ValueError("unsupported endpoint-optimization contract")
    if request.get("contract") == TS_ENDPOINT_OPTIMIZATION_CONTRACT and request.get(
        "endpoint_input_status"
    ) not in {
        "UNQUALIFIED_ENDPOINT_CANDIDATES",
        "FAILED_SAME_PES_STATIONARITY_AUDIT",
    }:
        raise ValueError("unsupported endpoint input status")
    if request.get("symmetry_policy") != "PRESERVE_ORACLE_POINT_GROUP":
        raise ValueError("endpoint optimization cannot lower the frozen minimum symmetry")
    if request.get("exact_final_hessian_required") is not True:
        raise ValueError("endpoint optimization requires exact final Hessians")
    points = request.get("points")
    if not isinstance(points, list) or len(points) != 2:
        raise ValueError("endpoint optimization requires two frozen points")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid endpoint-optimization protected-input record")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"endpoint-optimization protected input changed: {path}")
    manifest = Path(str(request["exploration_manifest"])).expanduser().resolve()
    if source.parent != manifest.parent / "endpoint-minimum-optimization":
        raise ValueError("endpoint-optimization directory contradicts its manifest")


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Optimize two same-PES TS-path endpoints")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_transition_state_endpoint_optimization(args.request)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LEGACY_TS_ENDPOINT_OPTIMIZATION_CONTRACT",
    "PreparedTransitionStateEndpointOptimization",
    "SUPPORTED_TS_ENDPOINT_OPTIMIZATION_CONTRACTS",
    "TS_ENDPOINT_OPTIMIZATION_CONTRACT",
    "TS_ENDPOINT_OPTIMIZATION_REQUEST_SCHEMA",
    "TS_ENDPOINT_OPTIMIZATION_RESULT_SCHEMA",
    "prepare_transition_state_endpoint_optimization",
    "run_transition_state_endpoint_optimization",
]
