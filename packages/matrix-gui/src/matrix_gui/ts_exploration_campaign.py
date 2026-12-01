"""Resource-bounded batch execution for one TS-exploration campaign stage."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

from matrix_core import (
    CalculationLaunchPlan,
    CalculationResources,
    build_calculation_launch_plan,
)


TS_EXPLORATION_CAMPAIGN_STAGE_REQUEST_SCHEMA = (
    "matrix.keymaker.ts_exploration_campaign_stage_request.v1"
)
TS_EXPLORATION_CAMPAIGN_STAGE_RESULT_SCHEMA = (
    "matrix.keymaker.ts_exploration_campaign_stage_result.v1"
)


@dataclass(frozen=True)
class PreparedTransitionStateCampaignStage:
    request_path: str
    launch_plan_path: str
    launch_plan: CalculationLaunchPlan


def prepare_transition_state_campaign_stage(
    child_launch_plans: Sequence[Path | str],
    output_directory: Path | str,
    *,
    maximum_parallel_cases: int = 2,
) -> PreparedTransitionStateCampaignStage:
    """Freeze one parent plan for several already prepared campaign cases."""

    plans = tuple(
        _read_plan(Path(value).expanduser().resolve()) for value in child_launch_plans
    )
    if not plans:
        raise ValueError("campaign stage requires at least one child launch plan")
    workers = min(int(maximum_parallel_cases), len(plans))
    if workers < 1:
        raise ValueError("campaign stage parallelism must be positive")
    if any(plan.host != "local" for plan in plans):
        raise ValueError("campaign stage currently requires local child plans")
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"campaign-stage directory already exists: {target}")
    target.mkdir(parents=True)
    implementation = Path(__file__).resolve()
    request_path = target / "campaign-stage-request.json"
    request = {
        "schema": TS_EXPLORATION_CAMPAIGN_STAGE_REQUEST_SCHEMA,
        "maximum_parallel_cases": workers,
        "protected_inputs": [
            {"path": str(implementation), "sha256": _sha256(implementation)},
            *(
                {
                    "path": str(Path(plan.input_path)),
                    "sha256": plan.input_sha256,
                }
                for plan in plans
            ),
        ],
        "children": [
            {
                "index": index,
                "launch_plan": str(Path(source).expanduser().resolve()),
                "plan_sha256": plan.sha256,
            }
            for index, (source, plan) in enumerate(
                zip(child_launch_plans, plans, strict=True)
            )
        ],
    }
    request_path.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    maximum_child_threads = max(plan.resources.maximum_threads for plan in plans)
    maximum_child_memory = max(plan.resources.maximum_memory_gb for plan in plans)
    resources = CalculationResources(
        process_count=1,
        threads_per_process=workers * maximum_child_threads,
        memory_per_job_gb=workers * maximum_child_memory,
        concurrent_jobs=1,
    )
    command = (
        sys.executable,
        "-m",
        "matrix_gui.ts_exploration_campaign",
        "--request",
        str(request_path),
    )
    plan = build_calculation_launch_plan(
        backend="KEYMAKER/ts_exploration_campaign_stage.v1/xtb",
        host="local",
        workdir=target,
        input_path=request_path,
        command=command,
        resources=resources,
    )
    launch_path = target / "calculation-launch-plan.json"
    launch_path.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return PreparedTransitionStateCampaignStage(
        str(request_path), str(launch_path), plan
    )


def run_transition_state_campaign_stage(request_path: Path | str) -> dict[str, object]:
    """Execute each exact child command under one inherited parent authorization."""

    source = Path(request_path).expanduser().resolve()
    request = _read_object(source)
    if request.get("schema") != TS_EXPLORATION_CAMPAIGN_STAGE_REQUEST_SCHEMA:
        raise ValueError("unsupported TS-exploration campaign-stage request")
    for raw in request.get("protected_inputs", ()):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid campaign-stage protected input")
        path = Path(str(raw["path"])).expanduser().resolve()
        if _sha256(path) != str(raw["sha256"]):
            raise ValueError(f"campaign-stage protected input changed: {path}")
    children = request.get("children")
    if not isinstance(children, list) or not children:
        raise ValueError("campaign stage contains no child calculations")

    def execute(raw: object) -> dict[str, object]:
        if not isinstance(raw, Mapping):
            raise ValueError("invalid campaign-stage child")
        index = int(raw["index"])
        plan_path = Path(str(raw["launch_plan"])).expanduser().resolve()
        plan = _read_plan(plan_path)
        if plan.sha256 != str(raw["plan_sha256"]):
            raise ValueError(f"campaign child plan changed: {plan_path}")
        if _sha256(Path(plan.input_path)) != plan.input_sha256:
            raise ValueError(f"campaign child input changed: {plan.input_path}")
        completed = subprocess.run(
            plan.command,
            cwd=plan.workdir,
            env=os.environ.copy(),
            text=True,
            capture_output=True,
            check=False,
        )
        prefix = source.parent / f"child-{index:03d}"
        prefix.with_suffix(".stdout.log").write_text(
            completed.stdout, encoding="utf-8"
        )
        prefix.with_suffix(".stderr.log").write_text(
            completed.stderr, encoding="utf-8"
        )
        return {
            "index": index,
            "launch_plan": str(plan_path),
            "plan_sha256": plan.sha256,
            "returncode": int(completed.returncode),
        }

    records: dict[int, dict[str, object]] = {}
    workers = int(request["maximum_parallel_cases"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, raw): int(raw["index"]) for raw in children}
        for future in as_completed(futures):
            record = future.result()
            records[int(record["index"])] = record
    ordered = [records[index] for index in sorted(records)]
    payload = {
        "schema": TS_EXPLORATION_CAMPAIGN_STAGE_RESULT_SCHEMA,
        "status": (
            "COMPLETE"
            if all(int(record["returncode"]) == 0 for record in ordered)
            else "CHILD_FAILURE"
        ),
        "request_path": str(source),
        "children": ordered,
    }
    result_path = source.with_name("campaign-stage-results.json")
    result_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if payload["status"] != "COMPLETE":
        raise RuntimeError("one or more TS-exploration campaign children failed")
    return payload


def _read_plan(path: Path) -> CalculationLaunchPlan:
    return CalculationLaunchPlan.from_dict(_read_object(path))


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run one authorized TS campaign stage")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_transition_state_campaign_stage(args.request)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparedTransitionStateCampaignStage",
    "TS_EXPLORATION_CAMPAIGN_STAGE_REQUEST_SCHEMA",
    "TS_EXPLORATION_CAMPAIGN_STAGE_RESULT_SCHEMA",
    "prepare_transition_state_campaign_stage",
    "run_transition_state_campaign_stage",
]
