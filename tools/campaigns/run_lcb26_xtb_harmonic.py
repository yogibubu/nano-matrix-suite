#!/usr/bin/env python3
"""Generate LINK-XTB harmonic fitting inputs exclusively through KeyMaker."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_core import resolve_keymaker_protocol  # noqa: E402
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline  # noqa: E402
if __package__:
    from .run_lcb26_mp2_harmonic import _run_perception_phases, _wait_for_job
else:
    from run_lcb26_mp2_harmonic import (  # noqa: E402
        _run_perception_phases,
        _wait_for_job,
    )


PROTOCOL_ID = "lcb26-link-xtb-harmonic.v1"
ARTIFACT_ROOT = ROOT / "benchmarks" / "xtb_hessian_transferability" / "artifacts"
CAMPAIGN = ROOT / "benchmarks" / "xtb_hessian_transferability" / "campaign.v1.json"


def _case(case_id: str) -> dict:
    payload = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    matches = [case for case in payload["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous campaign case {case_id!r}")
    return matches[0]


def _completed_attempt(project: Path) -> Path | None:
    attempts = sorted(
        (project / "keymaker-pipeline" / "exploitation").glob("attempt-*")
    )
    for attempt in reversed(attempts):
        job_path = attempt / "background-job.json"
        result_path = attempt / "result.json"
        if not job_path.is_file() or not result_path.is_file():
            continue
        job = json.loads(job_path.read_text(encoding="utf-8"))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            job.get("status") == "complete"
            and int(job.get("returncode", 1)) == 0
            and result.get("status") == "complete"
        ):
            return attempt
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single(paths: list[Path], label: str) -> Path:
    if len(paths) != 1:
        raise RuntimeError(f"expected one {label}, found {len(paths)}")
    return paths[0]


def _cartesian_hessian_payload(source: Path) -> dict:
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema") == "matrix.link.final_cartesian_hessian.v1":
        return payload
    if payload.get("schema") != "matrix-gfn2/sycart-hessian-result/v2":
        raise ValueError(f"unsupported resident Hessian artifact: {source}")
    plan = dict(payload["plan"])
    return {
        "schema": "matrix.link.final_cartesian_hessian.v1",
        "source_schema": payload["schema"],
        "source_sha256": _sha256(source),
        "units": "hartree/bohr^2",
        "atoms": list(plan["atoms"]),
        "coordinates_angstrom": plan["coordinates_angstrom"],
        "gradient_hartree_per_bohr": None,
        "hessian": payload["hessian_hartree_per_cartesian_coordinate2"],
        "sycart_protocol": payload["protocol"],
        "sycart_plan_identity": plan["identity"],
        "gradient_evaluations": int(payload["gradient_evaluations"]),
        "rigid_coordinates_excluded": int(payload["rigid_coordinates_excluded"]),
    }


def _primitive_manifest(
    topology_path: Path,
    atoms: tuple[str, ...],
    coordinates_angstrom: list[list[float]],
) -> dict:
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    entries = topology.get("entries", ())
    if len(entries) != 1:
        raise ValueError("ORACLE topology must contain one molecular entry")
    entry = entries[0]
    bonds = sorted(tuple(int(value) for value in pair) for pair in entry.get("bonds", ()))
    adjacency = {index: set() for index in range(1, len(atoms) + 1)}
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    candidate_angles = [
        [left, center, right]
        for center, neighbours in sorted(adjacency.items())
        for offset, left in enumerate(sorted(neighbours))
        for right in sorted(neighbours)[offset + 1 :]
    ]
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    angles: list[list[int]] = []
    linear_bends: list[dict[str, object]] = []
    for left, center, right in candidate_angles:
        first = xyz[left - 1] - xyz[center - 1]
        second = xyz[right - 1] - xyz[center - 1]
        cosine = float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))
        if cosine <= math.cos(math.radians(175.0)):
            linear_bends.append({"atoms": [left, center, right], "components": 2})
        else:
            angles.append([left, center, right])
    soop = []
    for center, raw_neighbours in sorted(adjacency.items()):
        neighbours = sorted(raw_neighbours)
        if len(neighbours) != 3:
            continue
        for moving in neighbours:
            support = [atom for atom in neighbours if atom != moving]
            soop.append(
                {
                    "center": center,
                    "moving": moving,
                    "plane": [center, *support],
                    "definition": "moving atom out of plane of center and the other two neighbours",
                }
            )
    dihedrals = sorted({
        (outer_left, left, right, outer_right)
        for left, right in bonds
        for outer_left in adjacency[left] - {right}
        for outer_right in adjacency[right] - {left}
        if outer_left != outer_right
    })
    rings = [
        list(map(int, ring.get("atoms", ())))
        if isinstance(ring, Mapping)
        else list(map(int, ring))
        for ring in entry.get("rings", ())
    ]
    return {
        "schema": "matrix.smith.xtb_primitive_manifest.v1",
        "indexing": "one_based",
        "atoms": list(atoms),
        "topology_sha256": _sha256(topology_path),
        "rings": rings,
        "coordinates": {
            "R": [list(pair) for pair in bonds],
            "A": angles,
            "L": linear_bends,
            "SOOP": soop,
            "D": [list(item) for item in dihedrals],
        },
        "counts": {
            "R": len(bonds),
            "A": len(angles),
            "L": 2 * len(linear_bends),
            "SOOP": len(soop),
            "D": len(dihedrals),
            "total": len(bonds) + len(angles) + 2 * len(linear_bends) + len(soop) + len(dihedrals),
        },
        "policy": "complete frozen R/A/L/SOOP/D pool; each linear bend L has two transverse components, SOOP is the only out-of-plane primitive, and D spans proper torsion",
    }


def run_case(
    case_id: str,
    *,
    projects_root: Path,
    timeout: float,
    execution_target: str,
    remote_root_override: str,
) -> Path:
    case = _case(case_id)
    output = ARTIFACT_ROOT / case_id / "record.json"
    if output.is_file():
        print(f"{case_id}: already complete ({output})", flush=True)
        return output
    protocol = resolve_keymaker_protocol(PROTOCOL_ID)
    if protocol.status != "approved":
        raise RuntimeError(f"KeyMaker protocol is not approved: {PROTOCOL_ID}")
    project = projects_root / f"lcb26-link-xtb-hessian-{case_id}-certified"
    attempt = _completed_attempt(project) if project.exists() else None
    if project.exists() and attempt is None:
        raise FileExistsError(f"refusing to reinterpret incomplete project: {project}")
    if attempt is None:
        pipeline = KeymakerPipeline(project)
        if remote_root_override and execution_target.casefold() != "local":
            machines = tuple(
                replace(machine, remote_root=remote_root_override, qm_root=remote_root_override)
                if machine.name == execution_target
                else machine
                for machine in pipeline.scheduler.profile.remote_machines
            )
            profile = replace(pipeline.scheduler.profile, remote_machines=machines)
            pipeline.scheduler.profile = profile
            pipeline.remote_nodes.profile = profile
        if execution_target.casefold() != "local":
            nodes = pipeline.remote_nodes.refresh().get("nodes", ())
            matched = [node for node in nodes if node.get("name") == execution_target]
            if len(matched) != 1 or not matched[0].get("reachable"):
                raise RuntimeError(f"required KeyMaker target is unavailable: {execution_target}")
        pipeline.prepare_input(
            source_type="XYZ",
            source=str(ROOT / case["geometry"]),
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
            # KEYMAKER's user-facing XTB selector is deliberately normalized
            # to the resident matrix-gfn2 program for LINK optimization.  The
            # native/external xTB path is unavailable with optimizer=link.
            "program": "XTB",
            "qm_program": "XTB",
            "optimizer": "link",
            "stationary_point": "minimum",
            "xtb_model": "GFN-xTB",
            "method": "MATRIX-GFN2",
            "coordinate_system": "SONIC",
            "request_hessian": True,
            "hessian_displacement_basis": "sycart",
            "execution": "remote" if execution_target.casefold() != "local" else "local",
            "preferred_targets": [execution_target],
            "execution_target": execution_target,
            "launch_machine": execution_target,
            "cpu_cores": 4,
            "backend_threads": 2,
            "fd_parallel_workers": 4,
            "memory_gb": 16,
            "max_steps": 100,
            "keymaker_protocol_id": protocol.protocol_id,
            "keymaker_protocol_sha256": protocol.sha256,
            },
        )
        snapshot = pipeline.launch_menu_background("exploitation", command=())
        pending = snapshot["presentation"]["pending_calculation_launches"]["exploitation"]
        digest = str(pending["plan_sha256"])
        print(f"{case_id}: KEYMAKER launch plan {digest}", flush=True)
        pipeline.launch_menu_background(
            "exploitation", command=(), approved_plan_sha256=digest
        )
        attempt = Path(snapshot["menus"]["exploitation"]["request_path"]).parent
        job = _wait_for_job(attempt / "background-job.json", timeout)
        if job.get("status") != "complete" or int(job.get("returncode", 1)) != 0:
            raise RuntimeError(f"KeyMaker LINK-XTB job failed: {job.get('log_path', '')}")
    else:
        plan = json.loads(
            (attempt / "calculation-launch-plan.json").read_text(encoding="utf-8")
        )
        digest = str(plan["plan_sha256"])
        print(f"{case_id}: resuming completed KEYMAKER attempt {digest}", flush=True)
    result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    optimized = _single(
        [Path(item["path"]) for item in result.get("outputs", ()) if item.get("role") == "optimized_geometry"],
        "optimized geometry",
    )
    hessian_sources = list(attempt.rglob("final_cartesian_hessian.json"))
    if not hessian_sources:
        hessian_sources = list(attempt.rglob("sycart-hessian-gf.json"))
    cartesian_source = _single(hessian_sources, "resident Cartesian/SYCART Hessian")
    observables = _single(list(attempt.rglob("gfn2_scaling_observables.json")), "scaling observables")
    topology = _single(
        list((project / "keymaker-pipeline" / "perception").rglob("oracle-topology.json")),
        "ORACLE topology",
    )
    hessian_payload = _cartesian_hessian_payload(cartesian_source)
    atoms = tuple(str(atom) for atom in hessian_payload["atoms"])
    artifact_dir = output.parent
    artifact_dir.mkdir(parents=True, exist_ok=True)
    copied = {
        "optimized_geometry": artifact_dir / "optimized.xyzin",
        "cartesian_hessian": artifact_dir / "final_cartesian_hessian.json",
        "scaling_observables": artifact_dir / "gfn2_scaling_observables.json",
        "oracle_topology": artifact_dir / "oracle-topology.json",
        "primitive_manifest": artifact_dir / "primitive_manifest.json",
    }
    shutil.copy2(optimized, copied["optimized_geometry"])
    copied["cartesian_hessian"].write_text(
        json.dumps(hessian_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(observables, copied["scaling_observables"])
    shutil.copy2(topology, copied["oracle_topology"])
    copied["primitive_manifest"].write_text(
        json.dumps(
            _primitive_manifest(topology, atoms, hessian_payload["coordinates_angstrom"]),
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    record = {
        "schema": "matrix.benchmark.xtb_harmonic_input.v1",
        "case_id": case_id,
        "split": case["split"],
        "lcb26_identifier": case["lcb26_identifier"],
        "protocol": {"id": protocol.protocol_id, "sha256": protocol.sha256},
        "launch_plan_sha256": digest,
        "artifacts": {
            role: {
                "path": str(path.relative_to(ROOT)),
                "sha256": _sha256(path),
            }
            for role, path in copied.items()
        },
    }
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{case_id}: complete ({output})", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="+")
    parser.add_argument(
        "--projects-root", type=Path,
        default=Path.home() / "Documents" / "MATRIX-projects",
    )
    parser.add_argument("--timeout", type=float, default=14400.0)
    parser.add_argument("--execution-target", required=True)
    parser.add_argument("--remote-root-override", default="")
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
