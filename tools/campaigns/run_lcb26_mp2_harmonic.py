#!/usr/bin/env python3
"""Run selected LCB26 MP2/def2-TZVP Opt+Freq jobs only through KEYMAKER."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_gui.keymaker_tool_runner import _run_perception  # noqa: E402
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline  # noqa: E402
from matrix_core import resolve_keymaker_protocol  # noqa: E402


CAMPAIGN = ROOT / "benchmarks" / "xtb_hessian_transferability" / "campaign.v1.json"
PROTOCOL_ID = "lcb26-mp2-harmonic.v2"


def _case(case_id: str) -> dict:
    payload = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    matches = [case for case in payload["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous campaign case {case_id!r}")
    case = matches[0]
    if case["split"] not in {"train", "validation", "external_validation"}:
        raise ValueError(f"unsupported campaign split: {case['split']!r}")
    return case


def _run_perception_phases(pipeline: KeymakerPipeline) -> None:
    for options in (
        {"phase": "oracle", "cartesian_symmetry_decision": "retain"},
        {"phase": "smith", "symmetrize_sonic": True},
    ):
        snapshot = pipeline.prepare_menu_request("perception", options=options)
        request = Path(snapshot["menus"]["perception"]["request_path"])
        if _run_perception(request) != 0:
            raise RuntimeError(f"KEYMAKER perception phase failed: {options['phase']}")
        refreshed = pipeline.refresh_menu_result("perception")
        if refreshed["menus"]["perception"]["status"] != "complete":
            raise RuntimeError(f"KEYMAKER perception phase is incomplete: {options['phase']}")


def _wait_for_job(job_path: Path, timeout: float) -> dict:
    deadline = time.monotonic() + float(timeout)
    while True:
        payload = json.loads(job_path.read_text(encoding="utf-8"))
        if payload.get("status") in {"complete", "failed", "cancelled"}:
            return payload
        if time.monotonic() >= deadline:
            raise TimeoutError(f"KEYMAKER harmonic job exceeded {timeout:g} s")
        time.sleep(1.0)


def run_case(
    case_id: str,
    *,
    projects_root: Path,
    timeout: float,
    execution_target: str,
    remote_root_override: str = "",
) -> Path:
    case = _case(case_id)
    protocol = resolve_keymaker_protocol(PROTOCOL_ID)
    if protocol.status != "approved":
        raise RuntimeError(f"KEYMAKER protocol is not approved: {PROTOCOL_ID}")
    if case.get("status") == "COMPLETE":
        record = ROOT / str(case["harmonic_record"])
        if not record.is_file():
            raise RuntimeError(f"campaign says COMPLETE but record is missing: {record}")
        print(f"{case_id}: already complete ({record})", flush=True)
        return record

    project = projects_root / f"lcb26-mp2-hessian-{case_id}-certified"
    if project.exists():
        raise FileExistsError(
            f"refusing to reinterpret an existing incomplete KEYMAKER project: {project}"
        )
    source = ROOT / str(case["geometry"])
    pipeline = KeymakerPipeline(project)
    if remote_root_override and execution_target.casefold() != "local":
        machines = tuple(
            replace(
                machine,
                remote_root=remote_root_override,
                qm_root=remote_root_override,
            )
            if machine.name == execution_target
            else machine
            for machine in pipeline.scheduler.profile.remote_machines
        )
        if not any(machine.name == execution_target for machine in machines):
            raise RuntimeError(f"unknown remote target {execution_target!r}")
        profile = replace(pipeline.scheduler.profile, remote_machines=machines)
        pipeline.scheduler.profile = profile
        pipeline.remote_nodes.profile = profile
    if execution_target.casefold() != "local":
        remote_state = pipeline.remote_nodes.refresh()
        matching_targets = [
            node
            for node in remote_state.get("nodes", ())
            if str(node.get("name", "")) == execution_target
        ]
        if len(matching_targets) != 1 or not bool(matching_targets[0].get("reachable")):
            raise RuntimeError(
                f"required KEYMAKER target {execution_target!r} is not reachable: "
                f"{matching_targets!r}"
            )
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(source),
        molecule_count=1,
        geometry_quality="good_unchanged",
        charge=0,
        multiplicity=1,
        open_in_avogadro=False,
    )
    _run_perception_phases(pipeline)
    snapshot = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "program": "gdv",
            "qm_program": "gdv",
            "optimizer": "native",
            "stationary_point": "minimum",
            "method": "MP2",
            "basis": "def2-TZVP",
            "route": "#p MP2/def2TZVP Freq",
            "request_hessian": True,
            "gdv_coordinates": "sonic",
            "initial_hessian_mode": "program_default",
            "execution": "remote" if execution_target.casefold() != "local" else "local",
            "preferred_targets": [execution_target],
            "execution_target": execution_target,
            "launch_machine": execution_target,
            "cpu_cores": 2,
            "memory_gb": 8,
            "keymaker_protocol_id": protocol.protocol_id,
            "keymaker_protocol_sha256": protocol.sha256,
        },
    )
    snapshot = pipeline.launch_menu_background("exploitation", command=())
    if snapshot["menus"]["exploitation"]["status"] == "queued":
        scheduler = pipeline.scheduler.snapshot()
        queued = [
            item
            for item in scheduler.get("queue", ())
            if item.get("menu") == "exploitation"
        ]
        raise RuntimeError(
            f"required KEYMAKER target {execution_target!r} was not allocated: {queued!r}"
        )
    pending = snapshot["presentation"]["pending_calculation_launches"]["exploitation"]
    request_path = Path(snapshot["menus"]["exploitation"]["request_path"])
    routed = json.loads(request_path.read_text(encoding="utf-8")).get(
        "execution_target", {}
    )
    expected_kind = "local" if execution_target.casefold() == "local" else "remote"
    if (
        str(routed.get("name", "")) != execution_target
        or str(routed.get("kind", "")) != expected_kind
    ):
        raise RuntimeError(
            "KEYMAKER routing mismatch before authorization: "
            f"requested {execution_target!r}, resolved {routed!r}"
        )
    plan = json.loads(Path(pending["plan_path"]).read_text(encoding="utf-8"))
    expected_host = str(routed.get("host", "")) if expected_kind == "remote" else "local"
    if str(plan.get("host", "")) != expected_host:
        raise RuntimeError(
            "KEYMAKER launch-plan host mismatch before authorization: "
            f"expected {expected_host!r}, found {plan.get('host', '')!r}"
        )
    digest = str(pending["plan_sha256"])
    print(f"{case_id}: KEYMAKER launch plan {digest}", flush=True)
    pipeline.launch_menu_background(
        "exploitation", command=(), approved_plan_sha256=digest
    )

    attempt = Path(snapshot["menus"]["exploitation"]["request_path"]).parent
    job = _wait_for_job(attempt / "background-job.json", timeout)
    if job.get("status") != "complete" or int(job.get("returncode", 1)) != 0:
        raise RuntimeError(f"KEYMAKER harmonic job failed: {job.get('log_path', '')}")
    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    outputs = [item for item in result.get("outputs", ()) if item.get("role") == "final_hessian"]
    if len(outputs) != 1:
        raise RuntimeError("KEYMAKER result does not expose exactly one analytic Hessian")
    hessian_source = Path(str(outputs[0]["path"]))

    command = [
        sys.executable,
        str(ROOT / "tools" / "import_lcb26_harmonic_record.py"),
        "--lcb-root",
        str(ROOT / "data" / "lcb26"),
        "--parent-identifier",
        str(case["lcb26_identifier"]),
        "--optimization-input",
        str(project / "keymaker-input" / "system.xyz"),
        "--hessian-input",
        str(attempt / "qm-input" / "gauin.gjf"),
        "--hessian-source",
        str(hessian_source),
        "--engine",
        "gdv",
        "--launch-plan",
        str(attempt / "calculation-launch-plan.json"),
        "--authorization-bundle",
        str(attempt / "calculation-authorization-bundle.json"),
        "--keymaker-protocol-id",
        protocol.protocol_id,
        "--keymaker-protocol-sha256",
        protocol.sha256,
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    record = ROOT / "data" / "lcb26" / "harmonic" / "MP2_def2-TZVP" / f"{case_id}.json"
    print(f"{case_id}: complete ({record})", flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="+")
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=Path.home() / "Documents" / "MATRIX-projects",
    )
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument(
        "--execution-target",
        required=True,
        help="Exact KEYMAKER target name; use 'local' only deliberately",
    )
    parser.add_argument(
        "--remote-root-override",
        default="",
        help="Qualified checkout used only for this campaign target",
    )
    args = parser.parse_args()
    for case_id in args.case:
        run_case(
            case_id,
            projects_root=args.projects_root.expanduser().resolve(),
            timeout=args.timeout,
            execution_target=args.execution_target,
            remote_root_override=args.remote_root_override,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
