#!/usr/bin/env python3
"""Submit the four frozen H2O L2_lite/PL2_lite comparisons via KeyMaker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_gui.keymaker import KeymakerSession  # noqa: E402
from matrix_link import (  # noqa: E402
    composite_protocol_gradient_contract,
    load_composite_protocol,
)


SCHEMA = "matrix.keymaker.h2o_lite_four_campaign.v2"
PLAN_DIGEST = re.compile(r"Launch plan SHA-256:\s*([0-9a-f]{64})")
SOURCE = Path(
    "/example/compute-workspace/Documents/MATRIX-projects/h2o-junchs-orca-start/inputs/"
    "h2o-junchs-orca-start.optimized.reanalyze.xyz"
)
CAMPAIGN = Path("/example/compute-workspace/Documents/MATRIX-projects/h2o-lite-four-tzqz-20260910")
PROTOCOLS = (
    "pl2-lite-f12-molpro",
    "pl2-lite-mp2-molpro",
    "pl2-lite-db-molpro",
    "l2-lite-f12-molpro",
)
PROJECT_NAMES = {
    "pl2-lite-f12-molpro": "h2o-pl2-lite-f12-tz",
    "pl2-lite-mp2-molpro": "h2o-pl2-lite-mp2-tzqz",
    "pl2-lite-db-molpro": "h2o-pl2-lite-db-tzqz",
    "l2-lite-f12-molpro": "h2o-l2-lite-f12-tz",
}
PACKAGE_SOURCES = tuple(sorted((ROOT / "packages").glob("*/src")))
SUBPROCESS_ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(str(path) for path in PACKAGE_SOURCES),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_project(project: Path) -> None:
    if (project / "matrix-project.json").is_file():
        return
    session = KeymakerSession(project.parent, locale="it")
    for answer in (
        "Ottimizza una geometria molecolare con LINK",
        "Una struttura di minimo convergente",
        "Una struttura XYZ",
        "Convergenza, topologia e simmetria",
        project.name,
    ):
        reply = session.answer(answer)
    if reply.project_root is None or reply.project_root.resolve() != project.resolve():
        raise RuntimeError(f"KeyMaker did not create {project}")


def project_state(project: Path) -> dict[str, object]:
    path = project / "state" / "geometry-optimization.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def command(project: Path, selector: str) -> list[str]:
    protocol = load_composite_protocol(selector)
    gradient = composite_protocol_gradient_contract(protocol)
    return [
        sys.executable,
        "-m",
        "matrix_gui.keymaker_cli",
        "--project-root",
        str(project),
        "--structure",
        str(SOURCE),
        "--stationary-point",
        "minimum",
        "--coordinate-kind",
        "sonic",
        "--backend",
        selector,
        "--method",
        protocol.model,
        "--basis",
        str(protocol.payload["orbital_basis"]["name"]),
        "--gradient-mode",
        gradient.mode,
        "--numerical-gradient-step-bohr",
        str(gradient.numerical_step_bohr),
        "--numerical-gradient-stencil",
        gradient.numerical_stencil,
        "--core-valence-exponential",
        "--backend-workers",
        "16",
        "--fd-parallel-workers",
        "1",
        "--backend-memory-gb",
        "32",
        "--max-steps",
        "30",
        "--optimizer-checkpoint-interval",
        "1",
        "--resume",
        "--optimization-timeout",
        "172800",
    ]


def run_authorized(
    selector: str, project: Path, base_command: list[str], digest: str
) -> dict[str, object]:
    run_log = CAMPAIGN / "logs" / f"{selector}.run.log"
    with run_log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [*base_command, "--authorize-launch-plan-sha256", digest],
            cwd=ROOT,
            text=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=SUBPROCESS_ENV,
            check=False,
        )
    state_path = project / "state" / "geometry-optimization.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    return {
        "selector": selector,
        "project": str(project),
        "plan_sha256": digest,
        "returncode": result.returncode,
        "phase": state.get("phase", "unknown"),
        "message": state.get("message", ""),
        "last_error": state.get("last_error", ""),
        "finished_utc": now(),
    }


def write_status(records: list[dict[str, object]], status: str) -> None:
    payload = {
        "schema": SCHEMA,
        "updated_utc": now(),
        "status": status,
        "molecule": "H2O",
        "common_starting_geometry": str(SOURCE),
        "concurrent_optimizations": 4,
        "molpro_processes_per_optimization": 16,
        "totally_symmetric_sonic_coordinates": 2,
        "one_sided_energy_points_per_gradient": 3,
        "protocols": list(PROTOCOLS),
        "records": records,
    }
    (CAMPAIGN / "campaign-status.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    (CAMPAIGN / "logs").mkdir(parents=True, exist_ok=True)
    plans: list[tuple[str, Path, list[str], str]] = []
    records: list[dict[str, object]] = []
    for selector in PROTOCOLS:
        project = CAMPAIGN / PROJECT_NAMES[selector]
        create_project(project)
        state = project_state(project)
        if state.get("phase") == "completed":
            protocol = load_composite_protocol(selector)
            records.append(
                {
                    "selector": selector,
                    "protocol_id": protocol.protocol_id,
                    "protocol_sha256": protocol.sha256,
                    "project": str(project),
                    "phase": "completed",
                    "message": state.get("message", ""),
                }
            )
            continue
        base_command = command(project, selector)
        planned = subprocess.run(
            base_command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=SUBPROCESS_ENV,
            check=False,
        )
        plan_log = CAMPAIGN / "logs" / f"{selector}.plan.log"
        plan_log.write_text(planned.stdout, encoding="utf-8")
        match = PLAN_DIGEST.search(planned.stdout)
        # A dry KeyMaker planning pass deliberately returns nonzero because
        # no exact launch-plan authorization has yet been supplied.
        if match is None:
            raise RuntimeError(f"KeyMaker plan failed for {selector}; see {plan_log}")
        digest = match.group(1)
        protocol = load_composite_protocol(selector)
        records.append(
            {
                "selector": selector,
                "protocol_id": protocol.protocol_id,
                "protocol_sha256": protocol.sha256,
                "project": str(project),
                "plan_sha256": digest,
                "phase": "planned",
            }
        )
        plans.append((selector, project, base_command, digest))
    write_status(records, "planned")

    completed: list[dict[str, object]] = [
        record for record in records if record.get("phase") == "completed"
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(run_authorized, selector, project, base_command, digest): selector
            for selector, project, base_command, digest in plans
        }
        write_status(records, "running")
        for future in as_completed(futures):
            completed.append(future.result())
            write_status(completed, "running")
    success = all(
        record.get("phase") == "completed" and record.get("returncode", 0) == 0
        for record in completed
    )
    write_status(completed, "completed" if success else "failed")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
