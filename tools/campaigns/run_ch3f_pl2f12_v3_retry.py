#!/usr/bin/env python3
"""Retry CH3F/PL2F12_lite from its last geometry with the frozen v3 protocol."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from matrix_gui.keymaker import KeymakerSession
from matrix_link import load_composite_protocol


PROJECTS_ROOT = Path("/example/compute-workspace/Documents/MATRIX-projects")
CAMPAIGN_ROOT = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/ch3f-pl2f12-v3-from-l2f12-20260911"
)
PROJECT_NAME = "ch3f-04-pl2-lite-f12-v3-from-l2f12"
LAST_GEOMETRY = (
    PROJECTS_ROOT
    / "ch3f-01-l2-f12/outputs/ch3f-01-l2-f12.optimized.xyzin"
)
SOURCE = CAMPAIGN_ROOT / "inputs/ch3f-last-accepted.xyz"
RESTART_MODE = "new_project_from_converged_l2f12_geometry"
MOLPRO = "/opt/molpro/2025.3/bin/molpro"
BACKEND = "pl2-lite-f12-molpro"
MOLPRO_RANKS = 16
PARALLEL_ENERGIES = 4
BACKEND_MEMORY_GB = 32
BACKEND_TIMEOUT_SECONDS = 600
DIGEST_PATTERN = re.compile(r"Launch plan SHA-256:\s*([0-9a-f]{64})")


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


def create_project() -> Path:
    root = PROJECTS_ROOT / PROJECT_NAME
    if root.exists():
        KeymakerSession.resume(root)
        return root
    session = KeymakerSession(PROJECTS_ROOT)
    for answer in (
        "Optimize a molecular geometry with LINK",
        "A converged minimum-energy structure",
        "An XYZ structure",
        "Convergence, topology, and symmetry checks",
        PROJECT_NAME,
    ):
        reply = session.answer(answer)
    if reply.project_root != root:
        raise RuntimeError(f"KeyMaker created {reply.project_root}, expected {root}")
    return root


def prepare_source_xyz() -> None:
    if not LAST_GEOMETRY.is_file():
        raise RuntimeError(f"missing starting geometry: {LAST_GEOMETRY}")
    lines = LAST_GEOMETRY.read_text().splitlines()
    natoms = int(lines[0].strip())
    geometry = lines[: natoms + 2]
    if len(geometry) != natoms + 2:
        raise RuntimeError("last CH3F geometry is incomplete")
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    SOURCE.write_text("\n".join(geometry) + "\n")


def main() -> int:
    if platform.system() != "Linux" or platform.node().split(".", 1)[0] != "oracle":
        raise RuntimeError("this retry is locked to the ORACLE Linux host")
    require_idle_host()
    protocol = load_composite_protocol(BACKEND)
    step = float(protocol.payload["high_level"]["numerical_gradient_step_bohr"])
    if protocol.protocol_id != "matrix.link.pl2_lite_f12.molpro.v3" or step != 0.003:
        raise RuntimeError("the frozen PL2F12_lite v3 contract is not installed")

    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    prepare_source_xyz()
    (CAMPAIGN_ROOT / "driver.pid").write_text(f"{os.getpid()}\n")
    project = create_project()
    status: dict[str, object] = {
        "schema": "matrix.keymaker.validation-retry.v1",
        "state": "preflight",
        "host": platform.node(),
        "project": str(project),
        "source": str(SOURCE),
        "restart_mode": RESTART_MODE,
        "initial_hessian": "fresh_B3LYP_6-31Gstar_at_starting_geometry",
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.sha256,
        "numerical_gradient_step_bohr": step,
        "ordinary_stencil": "forward",
        "stall_fallback": "two_sided",
        "molpro_ranks_per_energy": MOLPRO_RANKS,
        "maximum_parallel_energies": PARALLEL_ENERGIES,
        "created_utc": utc_now(),
    }
    write_status(status)

    arguments = [
        "--project-root", str(project),
        "--structure", str(SOURCE),
        "--backend", BACKEND,
        "--method", "pl2litef12",
        "--gradient-mode", "hybrid",
        "--numerical-gradient-step-bohr", str(step),
        "--numerical-gradient-stencil", "forward",
        "--backend-workers", str(MOLPRO_RANKS),
        "--fd-parallel-workers", str(PARALLEL_ENERGIES),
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
    (CAMPAIGN_ROOT / "preflight.log").write_text(preflight_text)
    match = DIGEST_PATTERN.search(preflight_text)
    required = (BACKEND, protocol.protocol_id, protocol.sha256, "0.003")
    if preflight.returncode != 1 or match is None or any(x not in preflight_text for x in required):
        status.update(state="preflight_failed", returncode=preflight.returncode)
        write_status(status)
        raise RuntimeError("KeyMaker preflight did not reproduce the frozen v3 contract")

    digest = match.group(1)
    status.update(
        state="keymaker_authorized_running",
        launch_plan_sha256=digest,
        started_utc=utc_now(),
    )
    write_status(status)
    with (CAMPAIGN_ROOT / "run.log").open("w") as handle:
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
    status.update(
        state="completed" if completed.returncode == 0 and converged else "failed",
        returncode=completed.returncode,
        converged=converged,
        summary=str(summary_path),
        finished_utc=utc_now(),
    )
    write_status(status)
    return 0 if completed.returncode == 0 and converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
