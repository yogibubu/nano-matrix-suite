"""Authorized GFN2-xTB energy scan for a two-minimum TS-seed path."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Mapping

from matrix_core import CalculationLaunchPlan, CalculationResources, build_calculation_launch_plan
from matrix_xtb import read_xtb_point_result, run_xtb_job

from .ts_guess_workflow import (
    TransitionStateGuessEscalationError,
    finalize_transition_state_guess_search,
)
from .ts_tier_contract import TIER0_COMPLETE_STATUS, TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA


TS_GUESS_ENERGY_SCAN_REQUEST_SCHEMA = "matrix.keymaker.ts_guess_energy_scan_request.v1"


@dataclass(frozen=True)
class PreparedTransitionStateEnergyScan:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def prepare_transition_state_energy_scan(
    exploration_manifest: Path | str,
    *,
    executable: str = "xtb",
    charge: int | None = None,
    multiplicity: int | None = None,
    concurrent_jobs: int = 7,
    threads_per_job: int = 1,
    memory_per_job_gb: float = 1.0,
    timeout_seconds: float = 600.0,
) -> PreparedTransitionStateEnergyScan:
    """Freeze all path inputs and build, but do not authorize, an exact scan plan."""

    manifest_path = Path(exploration_manifest).expanduser().resolve()
    manifest = _read_object(manifest_path)
    if manifest.get("schema") not in {
        "matrix.keymaker.transition_state_guess.v5",
        "matrix.keymaker.transition_state_guess.v6",
        "matrix.keymaker.transition_state_guess.v7",
    }:
        raise ValueError("unsupported TS-search exploration manifest")
    if manifest.get("scientific_path") != "transition_state_search":
        raise ValueError("energy scan requires the transition_state_search path")
    if manifest.get("selection_status") != "PENDING_ENERGY_SCAN":
        raise ValueError("TS-search manifest is not awaiting an energy scan")
    if str(manifest.get("backend", "")).casefold() != "xtb":
        raise ValueError("initial TS path scan currently requires the xTB backend")
    if str(manifest.get("method", "")).casefold() != "gfn2-xtb":
        raise ValueError("initial TS path scan currently requires GFN2-xTB")
    manifest_charge = int(manifest.get("charge", 0))
    manifest_multiplicity = int(manifest.get("multiplicity", 1))
    if charge is not None and int(charge) != manifest_charge:
        raise ValueError("energy-scan charge contradicts the TS-search manifest")
    if multiplicity is not None and int(multiplicity) != manifest_multiplicity:
        raise ValueError("energy-scan multiplicity contradicts the TS-search manifest")
    image_paths = tuple(Path(value).expanduser().resolve() for value in manifest["image_paths"])
    fractions = tuple(float(value) for value in manifest["path_fractions"])
    if len(image_paths) != len(fractions) or len(image_paths) != 7:
        raise ValueError("GFN2-xTB TS search requires the complete seven-image path")
    workers = min(int(concurrent_jobs), len(image_paths))
    resources = CalculationResources(
        process_count=1,
        threads_per_process=int(threads_per_job),
        memory_per_job_gb=float(memory_per_job_gb),
        concurrent_jobs=workers,
    )
    scan_directory = manifest_path.parent / "energy-scan"
    if scan_directory.exists():
        raise FileExistsError(f"TS energy-scan directory already exists: {scan_directory}")
    scan_directory.mkdir(parents=False)
    points: list[dict[str, object]] = []
    for index, (source, fraction) in enumerate(zip(image_paths, fractions, strict=True)):
        if not source.is_file() or not source.is_relative_to(manifest_path.parent):
            raise ValueError(f"invalid TS-search image path: {source}")
        point_directory = scan_directory / f"point-{index:03d}"
        point_directory.mkdir()
        input_path = point_directory / "xtb.xyz"
        input_path.write_bytes(source.read_bytes())
        points.append(
            {
                "index": index,
                "fraction": fraction,
                "source_image": str(source),
                "source_sha256": _sha256(source),
                "input_path": str(input_path),
                "input_sha256": _sha256(input_path),
                "workdir": str(point_directory),
            }
        )
    request_path = scan_directory / "scan-request.json"
    request = {
        "schema": TS_GUESS_ENERGY_SCAN_REQUEST_SCHEMA,
        "exploration_manifest": str(manifest_path),
        "backend": "xtb",
        "method": "GFN2-xTB",
        "executable": str(executable),
        "charge": manifest_charge,
        "multiplicity": manifest_multiplicity,
        "options": ["--gfn", "2"],
        "timeout_seconds": float(timeout_seconds),
        "resources": resources.to_dict(),
        "points": points,
    }
    request_path.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_guess_scan",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/surface.scan.v1/xtb",
        host="local",
        workdir=scan_directory,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    plan_path = scan_directory / "calculation-launch-plan.json"
    plan_path.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return PreparedTransitionStateEnergyScan(
        request_path=str(request_path),
        launch_plan_path=str(plan_path),
        launch_plan=plan,
    )


def run_transition_state_energy_scan(request_path: Path | str) -> dict[str, object]:
    """Run an authorized frozen scan request and finalize its exploitation handoff."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    if request.get("schema") != TS_GUESS_ENERGY_SCAN_REQUEST_SCHEMA:
        raise ValueError("unsupported TS-search energy-scan request")
    points = request.get("points")
    if not isinstance(points, list) or len(points) != 7:
        raise ValueError("TS-search energy-scan request must contain seven points")
    resources = CalculationResources.from_dict(request["resources"])
    child_resources = CalculationResources(
        process_count=resources.process_count,
        threads_per_process=resources.threads_per_process,
        memory_per_job_gb=resources.memory_per_job_gb,
        concurrent_jobs=1,
    )

    def evaluate(raw: object) -> tuple[int, float, str]:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid TS-search point request")
        index = int(raw["index"])
        input_path = Path(str(raw["input_path"])).expanduser().resolve()
        workdir = Path(str(raw["workdir"])).expanduser().resolve()
        if input_path.parent != workdir or _sha256(input_path) != str(raw["input_sha256"]):
            raise ValueError(f"TS-search point {index} input changed after preflight")
        options = [str(value) for value in request["options"]]
        charge = int(request["charge"])
        multiplicity = int(request["multiplicity"])
        if charge:
            options.extend(("--chrg", str(charge)))
        if multiplicity > 1:
            options.extend(("--uhf", str(multiplicity - 1)))
        environment = {
            "OMP_NUM_THREADS": str(child_resources.threads_per_job),
            "MKL_NUM_THREADS": str(child_resources.threads_per_job),
            "OPENBLAS_NUM_THREADS": str(child_resources.threads_per_job),
        }
        run = run_xtb_job(
            workdir,
            executable=str(request["executable"]),
            input_path=input_path,
            timeout=float(request["timeout_seconds"]),
            env=environment,
            extra_args=tuple(options),
            resources=child_resources,
        )
        if run.success is not True:
            raise RuntimeError(f"xTB point {index} failed: {run.message}")
        parsed = read_xtb_point_result(
            run.output_path,
            geometry=input_path,
            require_gradient=False,
        )
        if not parsed.normal_termination:
            raise RuntimeError(f"xTB point {index} lacks normal termination")
        return index, float(parsed.energy_hartree), str(run.output_path)

    completed: dict[int, tuple[float, str]] = {}
    with ThreadPoolExecutor(max_workers=resources.concurrent_jobs) as pool:
        futures = {pool.submit(evaluate, point): int(point["index"]) for point in points}
        for future in as_completed(futures):
            index, energy, output_path = future.result()
            completed[index] = (energy, output_path)
    ordered = tuple(completed[index][0] for index in range(len(points)))
    result: dict[str, object] = {
        "schema": TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA,
        "request_path": str(source),
        "energies_hartree": list(ordered),
        "point_outputs": [completed[index][1] for index in range(len(points))],
    }
    try:
        finalization = finalize_transition_state_guess_search(
            request["exploration_manifest"], ordered
        )
        result.update(
            status=TIER0_COMPLETE_STATUS,
            selection=finalization.to_dict(),
        )
    except TransitionStateGuessEscalationError as exc:
        result.update(
            status="TIER1_ORTHOGONAL_RELAXATION_REQUIRED",
            selection=None,
            escalation_reason=str(exc),
        )
    result_path = source.with_name("energy-results.json")
    if result_path.exists():
        raise FileExistsError(f"TS-search energy result already exists: {result_path}")
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def collect_completed_transition_state_energy_scan(
    request_path: Path | str,
) -> dict[str, object]:
    """Collect a completed authorized scan without launching QM again."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    points = request.get("points")
    if request.get("schema") != TS_GUESS_ENERGY_SCAN_REQUEST_SCHEMA or not isinstance(
        points, list
    ):
        raise ValueError("unsupported completed TS-search scan request")
    completed: dict[int, tuple[float, str]] = {}
    for raw in points:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid completed TS-search point request")
        index = int(raw["index"])
        input_path = Path(str(raw["input_path"])).expanduser().resolve()
        workdir = Path(str(raw["workdir"])).expanduser().resolve()
        output_path = workdir / "xtb.out"
        parsed = read_xtb_point_result(
            output_path,
            geometry=input_path,
            require_gradient=False,
        )
        if not parsed.normal_termination:
            raise RuntimeError(f"completed xTB point {index} lacks normal termination")
        completed[index] = (float(parsed.energy_hartree), str(output_path))
    ordered = tuple(completed[index][0] for index in range(len(points)))
    try:
        finalization = finalize_transition_state_guess_search(
            request["exploration_manifest"], ordered
        )
        result: dict[str, object] = {
            "status": TIER0_COMPLETE_STATUS,
            "selection": finalization.to_dict(),
        }
    except TransitionStateGuessEscalationError as exc:
        result = {
            "status": "TIER1_ORTHOGONAL_RELAXATION_REQUIRED",
            "selection": None,
            "escalation_reason": str(exc),
        }
    result.update(
        schema=TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA,
        request_path=str(source),
        energies_hartree=list(ordered),
        point_outputs=[completed[index][1] for index in range(len(points))],
    )
    result_path = source.with_name("energy-results.json")
    if result_path.exists():
        raise FileExistsError(f"TS-search energy result already exists: {result_path}")
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run an authorized TS-seed energy scan")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_transition_state_energy_scan(args.request)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparedTransitionStateEnergyScan",
    "TS_GUESS_ENERGY_SCAN_REQUEST_SCHEMA",
    "TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA",
    "collect_completed_transition_state_energy_scan",
    "prepare_transition_state_energy_scan",
    "run_transition_state_energy_scan",
]
