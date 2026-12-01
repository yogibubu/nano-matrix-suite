#!/usr/bin/env python3
"""Run the frozen six-model validation campaign exclusively through KeyMaker.

The preparation tier runs at most four independent B3LYP/6-31G* optimizations.
The production tier runs one composite optimization at a time; each frozen
protocol may itself schedule as many as four independent energy evaluations.
This keeps the campaign-wide QM concurrency at or below four.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
PACKAGE_SOURCES = tuple(sorted((ROOT / "packages").glob("*/src")))
for package_source in reversed(PACKAGE_SOURCES):
    sys.path.insert(0, str(package_source))

SUBPROCESS_ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(str(path) for path in PACKAGE_SOURCES),
    "MATRIX_G16_EXE": "/example/compute-workspace/micromamba/envs/amk_env/bin/g16",
    "MATRIX_MOLPRO_EXE": "/opt/molpro/2025.3/bin/molpro",
}

from matrix_gui.keymaker import KeymakerSession  # noqa: E402
from matrix_link import (  # noqa: E402
    composite_protocol_gradient_contract,
    load_composite_protocol,
)


CAMPAIGN_SCHEMA = "matrix.keymaker.six_model_campaign.v1"
PLAN_DIGEST = re.compile(r"Launch plan SHA-256:\s*([0-9a-f]{64})")
MOLECULES = (
    ("h2o", "/example/compute-workspace/Documents/MATRIX-projects/h2o-junchs-orca-start/inputs/h2o.xyz"),
    ("h2s", "/example/compute-workspace/Documents/MATRIX-projects/h2s-junchs-g16c02-v1/inputs/h2s.xyz"),
    ("h2co", "/example/compute-workspace/Documents/MATRIX-projects/h2co-junchs-g16c02-v1/inputs/h2co.xyz"),
    ("h2cs", "/example/compute-workspace/Documents/MATRIX-projects/h2cs-junchs-g16c02-v1/inputs/h2cs.xyz"),
    ("hcn", "/example/compute-workspace/Documents/MATRIX-projects/hcn-junchs-g16c02-v1/inputs/hcn.xyz"),
    ("hnc", "/example/compute-workspace/Documents/MATRIX-projects/hnc-junchs-g16c02-v1/inputs/hnc.xyz"),
    ("ethane", "/example/compute-workspace/Documents/MATRIX-projects/ethane-junchs-cfour-threaded-v1/inputs/ethane.xyz"),
    ("ethylene", "/example/compute-workspace/Documents/MATRIX-projects/ethylene-junchs-cfour-threaded-v1/inputs/ethylene.xyz"),
    ("h2o2", "/example/compute-workspace/Documents/MATRIX-projects/h2o2-junchs-cfour2-v1/inputs/h2o2.xyz"),
    ("n2o", "/example/compute-workspace/Documents/MATRIX-projects/n2o-junchs-cfour2-v1/inputs/n2o.xyz"),
    ("so2", "/example/compute-workspace/Documents/MATRIX-projects/so2-junchs-cfour2-v1/inputs/so2.xyz"),
)
PROTOCOLS = (
    ("01-l2-f12", "pcs2-molpro", "L2-F12"),
    ("02-l2-lite-f12", "l2-lite-f12-molpro", "L2_lite-F12"),
    ("03-pl2-lite-mp2", "pl2-lite-mp2-molpro", "PL2_lite-MP2(TZ/QZ)"),
    ("04-pl2-lite-f12", "pl2-lite-f12-molpro", "PL2_lite-F12"),
    ("05-pl2-lite-db", "pl2-lite-db-molpro", "PL2_lite-DB"),
    ("06-l2-lite-db", "l2-lite-db-molpro", "L2_lite-DB"),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state(project: Path) -> dict[str, object]:
    path = project / "state" / "geometry-optimization.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _create_project(project: Path) -> None:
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
        raise RuntimeError(f"KeyMaker did not create the expected project {project}")


def _keymaker_base(
    project: Path,
    source: Path,
    *,
    backend_workers: int = 16,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "matrix_gui.keymaker_cli",
        "--project-root",
        str(project),
        "--structure",
        str(source),
        "--stationary-point",
        "minimum",
        "--coordinate-kind",
        "sonic",
        "--backend-workers",
        str(max(1, int(backend_workers))),
        "--fd-parallel-workers",
        "4",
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


def _run_keymaker(
    project: Path,
    source: Path,
    scientific: list[str],
    *,
    backend_workers: int = 16,
) -> dict[str, object]:
    _create_project(project)
    existing = _state(project)
    if existing.get("phase") == "completed":
        return {
            "status": "SKIP_COMPLETED",
            "project": str(project),
            "message": str(existing.get("message", "")),
        }
    command = [
        *_keymaker_base(project, source, backend_workers=backend_workers),
        *scientific,
    ]
    logs = project.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    plan_log = logs / f"{project.name}.plan.log"
    run_log = logs / f"{project.name}.run.log"
    planned = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=SUBPROCESS_ENV,
        check=False,
    )
    plan_log.write_text(planned.stdout, encoding="utf-8")
    match = PLAN_DIGEST.search(planned.stdout)
    if match is None:
        state = _state(project)
        if state.get("phase") == "completed":
            return {
                "status": "COMPLETED",
                "project": str(project),
                "message": str(state.get("message", "")),
            }
        raise RuntimeError(
            f"KeyMaker did not produce an exact launch-plan digest for {project.name}; "
            f"see {plan_log}"
        )
    digest = match.group(1)
    # Stream the potentially long production output to durable storage.  A
    # host interruption must not erase the diagnostic output accumulated up
    # to that point.
    with run_log.open("w", encoding="utf-8") as stream:
        authorized = subprocess.run(
            [*command, "--authorize-launch-plan-sha256", digest],
            cwd=ROOT,
            text=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=SUBPROCESS_ENV,
            check=False,
        )
    state = _state(project)
    if authorized.returncode or state.get("phase") != "completed":
        raise RuntimeError(
            f"KeyMaker run {project.name} failed with return code "
            f"{authorized.returncode}: {state.get('last_error', state.get('message', ''))}; "
            f"see {run_log}"
        )
    return {
        "status": "COMPLETED",
        "project": str(project),
        "plan_sha256": digest,
        "message": str(state.get("message", "")),
        "optimized_xyzin": str(state.get("optimized_xyzin", "")),
        "summary": str(state.get("link_summary", "")),
    }


def _prep(campaign: Path, molecule: str, source: str) -> dict[str, object]:
    project = campaign / f"{molecule}-b3lyp-631gstar"
    result = _run_keymaker(
        project,
        Path(source),
        [
            "--backend",
            "g16",
            "--method",
            "B3LYP",
            "--basis",
            "6-31G*",
            "--approve-basis-download",
            "--gradient-mode",
            "analytic",
        ],
    )
    return {"molecule": molecule, "tier": "B3LYP/6-31G*", **result}


def _production(
    campaign: Path,
    molecule: str,
    label: str,
    selector: str,
    model: str,
    *,
    backend_workers: int = 16,
) -> dict[str, object]:
    prep = campaign / f"{molecule}-b3lyp-631gstar"
    prep_state = _state(prep)
    # The final ORACLE reanalysis emits the accepted Cartesian geometry as an
    # XYZ file.  Feed that KeyMaker-owned artifact into the next KeyMaker
    # project; the generic geometry importer intentionally does not accept a
    # pre-enriched XYzin as a new external structure.
    source = prep / "inputs" / f"{prep.name}.optimized.reanalyze.xyz"
    if prep_state.get("phase") != "completed" or not source.is_file():
        raise RuntimeError(f"the common B3LYP/6-31G* geometry is unavailable for {molecule}")
    protocol = load_composite_protocol(selector)
    gradient = composite_protocol_gradient_contract(protocol)
    project = campaign / f"{molecule}-{label}"
    scientific = [
        "--backend",
        selector,
        "--method",
        model,
        "--basis",
        str(protocol.payload["orbital_basis"]["name"]),
        "--gradient-mode",
        gradient.mode,
        "--numerical-gradient-step-bohr",
        str(gradient.numerical_step_bohr),
        "--numerical-gradient-stencil",
        gradient.numerical_stencil,
    ]
    if protocol.payload["core_valence"].get("type") == "oracle_cv_exponential_field":
        scientific.append("--core-valence-exponential")
    result = _run_keymaker(
        project,
        source,
        scientific,
        backend_workers=backend_workers,
    )
    return {
        "molecule": molecule,
        "tier": label.upper(),
        "protocol_selector": selector,
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.sha256,
        **result,
    }


def _write_status(campaign: Path, records: list[dict[str, object]], status: str) -> None:
    payload = {
        "schema": CAMPAIGN_SCHEMA,
        "updated_utc": _now(),
        "status": status,
        "qm_concurrency_limit": 4,
        "preparation": "G16.C02 B3LYP/6-31G* geometry; G16.C02 B3LYP/6-31G* Hessian at the same geometry",
        "production_protocols": [selector for _label, selector, _model in PROTOCOLS],
        "records": records,
    }
    temporary = campaign / "campaign-status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(campaign / "campaign-status.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("/example/compute-workspace/Documents/MATRIX-projects/systematic-five-models-20260910"),
    )
    parser.add_argument("--prep-workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.prep_workers <= 4:
        parser.error("--prep-workers must lie between one and four")
    campaign = args.campaign_root.expanduser().resolve()
    campaign.mkdir(parents=True, exist_ok=True)
    lock_stream = (campaign / ".campaign.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("the KeyMaker six-model campaign is already running")

    records: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    _write_status(campaign, records, "PREPARING")
    with ThreadPoolExecutor(max_workers=args.prep_workers) as pool:
        futures = {
            pool.submit(_prep, campaign, molecule, source): molecule
            for molecule, source in MOLECULES
        }
        for future in as_completed(futures):
            molecule = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {
                    "molecule": molecule,
                    "tier": "B3LYP/6-31G*",
                    "status": "FAILED",
                    "error": str(exc),
                }
                failures.append(record)
            records.append(record)
            _write_status(campaign, records, "PREPARING")

    _write_status(campaign, records, "RUNNING_COMPOSITES")
    failed_molecules = {str(item["molecule"]) for item in failures}
    for molecule, _source in MOLECULES:
        if molecule in failed_molecules:
            continue
        for label, selector, model in PROTOCOLS:
            try:
                record = _production(campaign, molecule, label, selector, model)
            except Exception as exc:
                record = {
                    "molecule": molecule,
                    "tier": label.upper(),
                    "protocol_selector": selector,
                    "status": "FAILED",
                    "error": str(exc),
                }
                failures.append(record)
            records.append(record)
            _write_status(campaign, records, "RUNNING_COMPOSITES")
            time.sleep(1.0)

    final_status = "COMPLETED" if not failures else "COMPLETED_WITH_FAILURES"
    _write_status(campaign, records, final_status)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
