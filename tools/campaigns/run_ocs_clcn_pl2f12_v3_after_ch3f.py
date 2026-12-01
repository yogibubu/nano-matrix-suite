#!/usr/bin/env python3
"""Run OCS and ClCN PL2F12_lite v3 after successful CH3F validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from matrix_gui.keymaker import KeymakerSession
from matrix_link import load_composite_protocol


PROJECTS_ROOT = Path("/example/compute-workspace/Documents/MATRIX-projects")
CH3F_STATUS = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/ch3f-pl2f12-v3-from-l2f12-20260911/status.json"
)
CAMPAIGN_ROOT = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/ocs-clcn-pl2f12-v3-after-l2f12-20260911"
)
BACKEND = "pl2-lite-f12-molpro"
MOLPRO = "/opt/molpro/2025.3/bin/molpro"
MOLPRO_RANKS = 16
MAX_PARALLEL_ENERGIES = 4
BACKEND_MEMORY_GB = 32
BACKEND_TIMEOUT_SECONDS = 600
POLL_SECONDS = 30
DIGEST_PATTERN = re.compile(r"Launch plan SHA-256:\s*([0-9a-f]{64})")
SYSTEMS = {
    "ocs": PROJECTS_ROOT / "ocs-04-pl2-lite-f12/outputs/ocs-04-pl2-lite-f12.optimized.xyzin",
    "clcn": PROJECTS_ROOT / "clcn-04-pl2-lite-f12/outputs/clcn-04-pl2-lite-f12.optimized.xyzin",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(payload: dict[str, object]) -> None:
    payload["updated_utc"] = utc_now()
    temporary = CAMPAIGN_ROOT / "status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(CAMPAIGN_ROOT / "status.json")


def process_count(pattern: str) -> int:
    result = subprocess.run(
        ["pgrep", "-fc", pattern], capture_output=True, text=True, check=False
    )
    return int(result.stdout.strip() or 0)


def require_idle_host() -> None:
    active = {
        "keymaker": process_count("[m]atrix_gui.keymaker_cli"),
        "link": process_count("[m]atrix_run.py link optimize"),
        "molpro": process_count("^/bin/sh /opt/molpro/2025.3/bin/molpro"),
    }
    if any(active.values()):
        raise RuntimeError(f"global resource gate found active calculations: {active}")


def clean_xyz(source: Path, target: Path) -> None:
    lines = source.read_text().splitlines()
    natoms = int(lines[0].strip())
    geometry = lines[: natoms + 2]
    if len(geometry) != natoms + 2:
        raise RuntimeError(f"incomplete geometry: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(geometry) + "\n")


def create_project(name: str) -> Path:
    root = PROJECTS_ROOT / name
    if root.exists():
        KeymakerSession.resume(root)
        return root
    session = KeymakerSession(PROJECTS_ROOT)
    for answer in (
        "Optimize a molecular geometry with LINK",
        "A converged minimum-energy structure",
        "An XYZ structure",
        "Convergence, topology, and symmetry checks",
        name,
    ):
        reply = session.answer(answer)
    if reply.project_root != root:
        raise RuntimeError(f"KeyMaker created {reply.project_root}, expected {root}")
    return root


def run_system(molecule: str, old_geometry: Path, protocol: object) -> dict[str, object]:
    if not old_geometry.is_file():
        raise RuntimeError(f"missing {molecule} last geometry: {old_geometry}")
    require_idle_host()
    source = CAMPAIGN_ROOT / f"inputs/{molecule}-last-accepted.xyz"
    clean_xyz(old_geometry, source)
    project_name = f"{molecule}-04-pl2-lite-f12-v3-retry"
    project = create_project(project_name)
    step = float(protocol.payload["high_level"]["numerical_gradient_step_bohr"])
    arguments = [
        "--project-root", str(project),
        "--structure", str(source),
        "--backend", BACKEND,
        "--method", "pl2litef12",
        "--gradient-mode", "hybrid",
        "--numerical-gradient-step-bohr", str(step),
        "--numerical-gradient-stencil", "forward",
        "--backend-workers", str(MOLPRO_RANKS),
        "--fd-parallel-workers", str(MAX_PARALLEL_ENERGIES),
        "--backend-memory-gb", str(BACKEND_MEMORY_GB),
        "--executable", MOLPRO,
        "--execution", "local",
        "--charge", "0",
        "--multiplicity", "1",
        "--stationary-point", "minimum",
        "--coordinate-kind", "sonic",
        "--max-steps", "30",
        "--convergence", "normal",
        "--timeout", "600",
        "--optimization-timeout", "172800",
        "--backend-timeout", str(BACKEND_TIMEOUT_SECONDS),
        "--resume",
        "--core-valence-exponential",
    ]
    command = [sys.executable, "-m", "matrix_gui.keymaker_cli", *arguments]
    preflight = subprocess.run(command, text=True, capture_output=True, check=False)
    preflight_text = preflight.stdout + preflight.stderr
    (CAMPAIGN_ROOT / f"{molecule}.preflight.log").write_text(preflight_text)
    match = DIGEST_PATTERN.search(preflight_text)
    required = (BACKEND, protocol.protocol_id, protocol.sha256, "0.003")
    if preflight.returncode != 1 or match is None or any(x not in preflight_text for x in required):
        return {"state": "preflight_failed", "returncode": preflight.returncode}
    digest = match.group(1)
    with (CAMPAIGN_ROOT / f"{molecule}.run.log").open("w") as handle:
        completed = subprocess.run(
            [*command, "--authorize-launch-plan-sha256", digest],
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    summary_path = project / "runs/link-optimization/optimizer_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    converged = summary.get("converged") is True
    return {
        "state": "completed" if completed.returncode == 0 and converged else "failed",
        "returncode": completed.returncode,
        "converged": converged,
        "project": str(project),
        "source": str(source),
        "launch_plan_sha256": digest,
        "summary": str(summary_path),
        "finished_utc": utc_now(),
    }


def main() -> int:
    if platform.system() != "Linux" or platform.node().split(".", 1)[0] != "oracle":
        raise RuntimeError("this queue is locked to the ORACLE Linux host")
    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    (CAMPAIGN_ROOT / "driver.pid").write_text(f"{os.getpid()}\n")
    protocol = load_composite_protocol(BACKEND)
    step = float(protocol.payload["high_level"]["numerical_gradient_step_bohr"])
    if protocol.protocol_id != "matrix.link.pl2_lite_f12.molpro.v3" or step != 0.003:
        raise RuntimeError("the frozen PL2F12_lite v3 contract is not installed")
    status: dict[str, object] = {
        "schema": "matrix.keymaker.validation-queue.v1",
        "state": "waiting_for_ch3f_validation",
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.sha256,
        "numerical_gradient_step_bohr": step,
        "ordinary_stencil": "forward",
        "stall_fallback": "two_sided",
        "jobs": {},
        "created_utc": utc_now(),
    }
    write_status(status)
    while True:
        if CH3F_STATUS.is_file():
            ch3f = json.loads(CH3F_STATUS.read_text())
            if ch3f.get("state") in {"completed", "failed"}:
                break
        time.sleep(POLL_SECONDS)
    if ch3f.get("state") != "completed" or ch3f.get("converged") is not True:
        status.update(state="not_started_ch3f_validation_failed")
        write_status(status)
        return 1

    status.update(state="running")
    write_status(status)
    failures: list[str] = []
    for molecule, old_geometry in SYSTEMS.items():
        status["state"] = f"running:{molecule}"
        write_status(status)
        result = run_system(molecule, old_geometry, protocol)
        status["jobs"][molecule] = result
        write_status(status)
        if result["state"] != "completed":
            failures.append(molecule)
    status.update(
        state="completed" if not failures else "completed_with_failures",
        failures=failures,
        finished_utc=utc_now(),
    )
    write_status(status)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
