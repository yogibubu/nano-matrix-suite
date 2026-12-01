#!/usr/bin/env python3
"""Prepare and resume independent GDV relaxed scans of SMITH bridge torsions.

Only existing ORACLE/SMITH coordinates and Gaussian/remote adapters are used.
No point is generated from a molecular symmetry operation. All selected points
are calculated independently; periodicity estimates do not reduce the grid.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source))

import networkx as nx
import numpy as np
from matrix_chem import (
    preprocess_to_enriched_xyz,
    topology_bonds_from_xyzin,
    write_validation_section,
)
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import build_gic_definition_from_xyzin, evaluate_primitive_values
from matrix_smith.gaussian_export import _gaussian_gic_block_lines
from matrix_gaussian import (
    GaussianRouteOverride,
    read_gaussian_fchk_geometry,
    read_gaussian_fchk_point_result,
    read_gaussian_point_result,
    summarize_gaussian_log,
    validate_gaussian_route_policy,
    write_gaussian_point_input,
)

ROUTE = "#p B3LYP/6-311++G(d,p) Opt=(AddGIC,MaxCycles=80) Int=UltraFine SCF=XQC"
FORMCHK = "/example/compute-workspace/gaussian_versions/gdv.j32/gdv/formchk"
COMMAND_LOCK = threading.Lock()
SSH_OPTIONS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPersist=60",
    "-o",
    "ControlPath=/tmp/lock-qm-%C",
]


def save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args):
    # Serialize SSH handshakes; remote QM jobs still run concurrently.
    with COMMAND_LOCK:
        for attempt in range(3):
            result = subprocess.run(args, text=True, capture_output=True)
            # Failure before key exchange guarantees no remote command ran.
            if result.returncode != 255 or "kex_exchange_identification:" not in result.stderr:
                break
            time.sleep(2 * (attempt + 1))
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {shlex.join(args)}\n{result.stderr}"
        )
    return result.stdout


def remote(host, args):
    return command(["ssh", *SSH_OPTIONS, host, shlex.join(args)])


def principal_definition(definition):
    return replace(
        definition,
        primitives=tuple(
            replace(p, chart="PRINCIPAL", chart_reference_radian=None) if p.function == "D" else p
            for p in definition.primitives
        ),
    )


def rotate(xyz, axis, moving, angle):
    fixed, top = axis
    origin = xyz[fixed]
    unit = xyz[top] - origin
    unit = unit / np.linalg.norm(unit)
    x, y, z = unit
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    result = xyz.copy()
    result[moving] = (xyz[moving] - origin) @ rotation.T + origin
    return result


def prepare(args):
    authorization = json.loads(args.authorization.read_text()) if args.authorization else None
    override = route_override(authorization)
    validate_gaussian_route_policy(args.route, override=override)
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("existing scan manifest: resume with run, or choose another directory")
    xyzin = out / "reference.xyzin"
    preprocess_to_enriched_xyz(
        args.xyz.resolve(), xyzin, source_kind="xyz", cartesian_symmetrization="retain"
    )
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_validation_section(xyzin)
    definition = build_gic_definition_from_xyzin(xyzin, symmetrize=False, local_salc=True)
    reference = np.array(definition.reference_coordinates_angstrom)
    from matrix_chem import read_enriched_xyz

    atoms = read_enriched_xyz(xyzin).atoms
    principal = principal_definition(definition)
    primitives = {p.identifier: p for p in principal.primitives}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(atoms)))
    graph.add_edges_from((a - 1, b - 1) for a, b in topology_bonds_from_xyzin(xyzin))
    estimates = {
        e.coordinate_identifier: e
        for e in definition.periodic_coordinate_estimates
        if e.target == "TORSION"
    }
    axes = []
    for gic in definition.gics:
        if gic.identifier not in estimates:
            continue
        estimate = estimates[gic.identifier]
        if len(estimate.central_bonds) != 1:
            raise ValueError("mixed-bond torsions need a multidimensional displacement solver")
        a, b = (v - 1 for v in estimate.central_bonds[0])
        cut = graph.copy()
        cut.remove_edge(a, b)
        if nx.has_path(cut, a, b):
            raise ValueError("this scan driver accepts bridge torsions only")
        ca, cb = (
            sorted(nx.node_connected_component(cut, a)),
            sorted(nx.node_connected_component(cut, b)),
        )
        fixed, top, moving = (b, a, ca) if (len(ca), a) < (len(cb), b) else (a, b, cb)
        components = gic.coefficients or ((gic.primitive_id, 1.0),)
        if any(primitives[p].function != "D" for p, c in components):
            raise ValueError("bridge torsion must consist of proper dihedrals")
        v0 = evaluate_primitive_values(principal, primitive_ids=tuple(p for p, c in components))
        probe = rotate(reference, (fixed, top), moving, 1e-5)
        v1 = evaluate_primitive_values(
            principal, primitive_ids=tuple(p for p, c in components), coordinates_angstrom=probe
        )
        scale = (
            sum(c * np.arctan2(np.sin(v1[p] - v0[p]), np.cos(v1[p] - v0[p])) for p, c in components)
            / 1e-5
        )
        if not np.isfinite(scale) or abs(scale) < 1e-5:
            raise ValueError("SMITH torsion does not respond to the selected fragment rotation")
        axes.append(
            {
                "identifier": gic.identifier,
                "name": gic.name,
                "axis_zero_based": [fixed, top],
                "moving_atoms_zero_based": moving,
                "components": components,
                "periodicity_seed": estimate.periodicity,
                "coordinate_scale": float(scale),
            }
        )
    if not 1 <= len(axes) <= 2 or len({tuple(a["axis_zero_based"]) for a in axes}) != len(axes):
        raise ValueError(
            "production LOCK scan import requires one or two independent bridge torsions"
        )
    if args.points < 5 or args.points % 2 == 0:
        raise ValueError("use an odd Fourier grid of at least five points")
    phases = np.arange(args.points) * 2 * np.pi / args.points
    used = tuple(sorted({p for a in axes for p, c in a["components"]}))
    records = []
    for index in itertools.product(range(args.points), repeat=len(axes)):
        point_id = "q_" + "_".join(f"{i:03d}" for i in index)
        directory = out / point_id
        directory.mkdir()
        xyz = reference.copy()
        for axis, i in zip(axes, index, strict=True):
            xyz = rotate(xyz, axis["axis_zero_based"], axis["moving_atoms_zero_based"], phases[i])
        values = evaluate_primitive_values(principal, primitive_ids=used, coordinates_angstrom=xyz)
        # Recenter *every* angular primitive, not just the ones near +/-pi.
        # The constraint is the collective local phase increment, frozen at 0.
        local = replace(
            principal,
            reference_coordinates_angstrom=tuple(map(tuple, xyz)),
            primitives=tuple(
                replace(
                    p, chart="PERIODIC_CONTINUATION", chart_reference_radian=values[p.identifier]
                )
                if p.identifier in values
                else p
                for p in principal.primitives
            ),
        )
        lines = {
            line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip()
            for line in _gaussian_gic_block_lines(local)
            if "=" in line
        }
        constraints = [f"{a['identifier']}(Frozen) = {lines[a['identifier']]}" for a in axes]
        if args.optimization_coordinates == "smith":
            from matrix_gaussian.writers import (
                _gaussian_factor_long_gic_lines,
                _gaussian_native_inactive_improper_helpers,
            )
            frozen = {a["identifier"] for a in axes}
            complete = []
            for line in _gaussian_gic_block_lines(local):
                label, expression = line.split("=", 1)
                label = label.strip()
                if label in frozen:
                    label += "(Frozen)"
                complete.append(label + " = " + expression.strip())
            constraints = ["RemoveAll", *_gaussian_factor_long_gic_lines(
                _gaussian_native_inactive_improper_helpers(complete))]
        path = directory / f"{point_id}.gjf"
        write_gaussian_point_input(
            path,
            atoms,
            xyz,
            route=args.route,
            route_override=override,
            title=f"LOCK independent relaxed torsion scan {point_id}",
            link0=(f"%chk={point_id}.chk", f"%nprocshared={args.nproc}", f"%mem={args.memory}"),
            ensure_force=False,
            modredundant_lines=constraints,
        )
        record = {
            "point_id": point_id,
            "grid_index": index,
            "phases_radian": [float(phases[i]) for i in index],
            "input_sha256": sha(path),
            "seed_coordinates_angstrom": xyz.tolist(),
            "primitive_references_radian": values,
            "status": "PREPARED",
            "optimization_coordinates": args.optimization_coordinates,
        }
        save(directory / "point.json", record)
        records.append(point_id)
    manifest = {
        "schema": "matrix.lock.qm_relaxed_scan.v1",
        "engine": "gdv",
        "host": args.host,
        "remote_input_directory": args.remote_directory,
        "nproc": args.nproc,
        "memory": args.memory,
        "route": args.route,
        "route_authorization": authorization,
        "remote_formchk": args.formchk,
        "atoms": atoms,
        "axes": axes,
        "grid_shape": [args.points] * len(axes),
        "grid_radian": [phases.tolist()] * len(axes),
        "point_ids": records,
        "reference_xyz": str(args.xyz.resolve()),
        "reference_sha256": sha(args.xyz),
        "group_declared": False,
        "symmetry_reduced": False,
        "cartesian_symmetrization": "retain",
        "source_definition": "ORACLE + SMITH local_salc=True",
        "optimization_coordinates": args.optimization_coordinates,
    }
    save(out / "manifest.json", manifest)
    print(json.dumps({"prepared": len(records), "axes": axes, "directory": str(out)}), flush=True)


def route_override(authorization):
    if authorization is None:
        return None
    return GaussianRouteOverride(
        route_sha256=authorization["route_sha256"],
        allowed_rules=frozenset(authorization["allowed_rules"]),
        reason=authorization["reason"],
        authorized_by=authorization["authorized_by"],
    )


def parse_result(directory, record, manifest):
    log = directory / f"{record['point_id']}.log"
    summary = summarize_gaussian_log(log)
    text = log.read_text(errors="replace")
    if not summary.normal_termination or "Optimization completed." not in text:
        raise ValueError(f"{record['point_id']}: GDV did not complete the constrained optimization")
    point = read_gaussian_point_result(log)
    fchk = directory / f"{record['point_id']}.fchk"
    precise = read_gaussian_fchk_point_result(fchk)
    geometry = read_gaussian_fchk_geometry(fchk)
    if (
        precise.total_energy_hartree is None
        or abs(precise.total_energy_hartree - point.energy_hartree) > 2e-8
    ):
        raise ValueError("final checkpoint and converged GDV log energies disagree")
    if tuple(geometry.atoms) != tuple(manifest["atoms"]):
        raise ValueError("GDV changed the atom sequence")
    definition = principal_definition(
        build_gic_definition_from_xyzin(
            directory.parent / "reference.xyzin", symmetrize=False, local_salc=True
        )
    )
    refs = record["primitive_references_radian"]
    actual = evaluate_primitive_values(
        definition, primitive_ids=tuple(refs), coordinates_angstrom=geometry.coordinates_angstrom
    )
    residuals = [
        sum(
            c * np.arctan2(np.sin(actual[p] - refs[p]), np.cos(actual[p] - refs[p]))
            for p, c in a["components"]
        )
        for a in manifest["axes"]
    ]
    # The formatted checkpoint avoids the six-decimal printed log geometry.
    if max(abs(v) for v in residuals) > 1e-5:
        raise ValueError(f"collective torsion constraint drift (radian): {residuals}")
    elapsed = re.findall(
        r"Elapsed time:\s+(\d+) days\s+(\d+) hours\s+(\d+) minutes\s+([\d.]+) seconds", text
    )
    seconds = None
    if elapsed:
        d, h, m, s = map(float, elapsed[-1])
        seconds = d * 86400 + h * 3600 + m * 60 + s
    record.update(
        status="COMPLETED",
        energy_hartree=precise.total_energy_hartree,
        log_energy_hartree=point.energy_hartree,
        energy_geometry_source="GDV formatted checkpoint",
        coordinates_angstrom=geometry.coordinates_angstrom.tolist(),
        constraint_residuals_radian=residuals,
        normal_termination=True,
        optimization_steps=summary.optimization_steps,
        elapsed_seconds=seconds,
        log_sha256=sha(log),
        fchk_sha256=sha(fchk),
    )
    save(directory / "point.json", record)
    return {
        "point_id": record["point_id"],
        "seconds": seconds,
        "steps": summary.optimization_steps,
        "status": "COMPLETED",
    }


def run_point(out, point_id, manifest, timeout):
    directory = out / point_id
    path = directory / "point.json"
    record = json.loads(path.read_text())
    inp = directory / f"{point_id}.gjf"
    if sha(inp) != record["input_sha256"]:
        raise ValueError(f"input modified since preparation: {point_id}")
    log = directory / f"{point_id}.log"
    if record["status"] == "COMPLETED":
        if not log.exists() or sha(log) != record["log_sha256"]:
            raise ValueError(f"completed output missing or changed: {point_id}")
        fchk = directory / f"{point_id}.fchk"
        if "fchk_sha256" in record:
            if not fchk.exists() or sha(fchk) != record["fchk_sha256"]:
                raise ValueError(f"completed checkpoint missing or changed: {point_id}")
            return {"point_id": point_id, "status": "CACHED"}
        fetch_checkpoint(directory, record, manifest)
        return parse_result(directory, record, manifest)
    host = manifest["host"]
    if "remote_workdir" not in record:
        remote_dir = manifest["remote_input_directory"]
        remote(host, ["mkdir", "-p", remote_dir])
        command(["scp", *SSH_OPTIONS, "-q", str(inp), f"{host}:{remote_dir}/{inp.name}"])
        result = remote(
            host,
            [
                "env",
                f"MATRIX_QM_NPROC={manifest['nproc']}",
                f"MATRIX_QM_MEM={manifest['memory']}",
                "/example/compute-workspace/matrix/bin/matrix-submit",
                manifest["engine"],
                f"{remote_dir}/{inp.name}",
            ],
        )
        match = re.search(r"^Workdir: (.+)$", result, re.M)
        if not match:
            raise RuntimeError(
                f"cannot parse submission; inspect remote jobs before retry: {result}"
            )
        record.update(status="SUBMITTED", remote_workdir=match.group(1), submission_output=result)
        save(path, record)
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        state = json.loads(remote(host, ["cat", record["remote_workdir"] + "/job-state.json"]))
        if state["status"] in {"COMPLETED", "FAILED"}:
            command(
                [
                    "scp",
                    *SSH_OPTIONS,
                    "-q",
                    f"{host}:{record['remote_workdir']}/{point_id}.log",
                    str(log),
                ]
            )
            try:
                if state["status"] == "COMPLETED":
                    fetch_checkpoint(directory, record, manifest)
                return parse_result(directory, record, manifest)
            except Exception as exc:
                record.update(status="REJECTED", diagnostic=str(exc))
                save(path, record)
                raise
        time.sleep(5)
    raise TimeoutError(f"{point_id}: still running remotely; resume the same manifest")


def fetch_checkpoint(directory, record, manifest):
    stem = record["remote_workdir"] + "/" + record["point_id"]
    remote(
        manifest["host"], [manifest.get("remote_formchk", FORMCHK), stem + ".chk", stem + ".fchk"]
    )
    command(
        [
            "scp",
            *SSH_OPTIONS,
            "-q",
            f"{manifest['host']}:{stem}.fchk",
            str(directory / f"{record['point_id']}.fchk"),
        ]
    )


def run(args):
    out = args.directory.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    validate_gaussian_route_policy(
        manifest["route"], override=route_override(manifest.get("route_authorization"))
    )
    names = args.point or manifest["point_ids"]
    if any(name not in manifest["point_ids"] for name in names) or len(set(names)) != len(names):
        raise ValueError("unknown or duplicate scan point")
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_point, out, name, manifest, args.timeout): name for name in names
        }
        for future in as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as exc:
                errors.append(str(exc))
                print(json.dumps({"point_id": futures[future], "error": str(exc)}), flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))


def audit(args):
    """Compare independent QM samples using labelled-graph candidates only."""
    from matrix_chem import read_permutation_inversion_symmetry

    out = args.directory.resolve()
    contract = read_permutation_inversion_symmetry(out / "reference.xyzin")
    masses = contract.nuclear_masses_amu()
    graph = nx.Graph()
    for i in range(len(masses)):
        graph.add_node(i, label=(contract.atoms[i], contract.nuclear_labels[i]))
    for a, b, label in contract.labelled_bonds:
        graph.add_edge(a, b, label=label)
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        graph,
        graph,
        node_match=lambda a, b: a["label"] == b["label"],
        edge_match=lambda a, b: a["label"] == b["label"],
    )
    permutations = []
    for candidate in matcher.isomorphisms_iter():
        if len(permutations) >= 4096:
            raise ValueError("graph-candidate audit budget exceeded")
        permutations.append([candidate[i] for i in range(len(masses))])
    rows = []
    for left, right in args.pair:
        records = [json.loads((out / name / "point.json").read_text()) for name in (left, right)]
        if any(r["status"] != "COMPLETED" for r in records):
            raise ValueError("audit requires two completed independent calculations")
        frames = [np.array(r["coordinates_angstrom"]) for r in records]
        frames = [x - np.average(x, axis=0, weights=masses) for x in frames]
        best = None
        for permutation, inversion in itertools.product(permutations, (False, True)):
            x = frames[0][permutation] * (-1 if inversion else 1)
            u, _, v = np.linalg.svd((x * masses[:, None]).T @ frames[1])
            sign = np.eye(3)
            sign[-1, -1] = np.linalg.det(u @ v)
            rotation = u @ sign @ v
            rmsd = float(
                np.sqrt(np.sum(masses[:, None] * (x @ rotation - frames[1]) ** 2) / masses.sum())
            )
            if best is None or rmsd < best[0]:
                best = (rmsd, permutation, inversion)
        delta = records[1]["energy_hartree"] - records[0]["energy_hartree"]
        rows.append(
            {
                "reference": left,
                "target": right,
                "weighted_rmsd_angstrom": best[0],
                "permutation_zero_based": best[1],
                "inversion": best[2],
                "geometry_tolerance_angstrom": 2e-4,
                "geometry_passed": best[0] <= 2e-4,
                "energy_difference_hartree": delta,
                "energy_difference_cm1": delta * 219474.6313705,
                "maximum_constraint_residual_radian": max(
                    abs(v) for r in records for v in r["constraint_residuals_radian"]
                ),
                "elapsed_seconds": [r["elapsed_seconds"] for r in records],
                "log_sha256": [r["log_sha256"] for r in records],
            }
        )
    report = {
        "schema": "matrix.lock.qm_scan_pair_audit.v1",
        "pairs": rows,
        "all_geometries_passed": all(r["geometry_passed"] for r in rows),
        "spectral_equivalence_asserted": False,
        "geometry_postprocessing": "mass centering and proper rotation only; no internal distortion",
    }
    save(out / "pair_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)


def collect(args):
    """Export a complete labelled Cartesian grid, preserving all raw QM data."""
    from matrix_chem import read_enriched_xyz, read_permutation_inversion_symmetry

    out = args.directory.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    records = [
        json.loads((out / name / "point.json").read_text()) for name in manifest["point_ids"]
    ]
    if any(r["status"] != "COMPLETED" for r in records):
        raise ValueError("a rectangular production scan requires every point to complete")
    for r in records:
        directory = out / r["point_id"]
        if sha(directory / f"{r['point_id']}.fchk") != r["fchk_sha256"]:
            raise ValueError("checkpoint changed since parsing")
    contract = read_permutation_inversion_symmetry(out / "reference.xyzin")
    masses = contract.nuclear_masses_amu()
    reference = read_enriched_xyz(out / "reference.xyzin").coordinates_angstrom
    raw = np.array([r["coordinates_angstrom"] for r in records])
    # Define a common embedding using only the scaffold, excluding moving
    # branches. A top atom on its rotation axis belongs to the scaffold.
    moving = set().union(*(set(a["moving_atoms_zero_based"]) for a in manifest["axes"]))
    centres = {a["axis_zero_based"][1] for a in manifest["axes"]}
    scaffold = sorted((set(range(len(masses))) - moving) | centres)
    target = reference[scaffold] - np.average(reference[scaffold], axis=0, weights=masses[scaffold])
    if np.linalg.matrix_rank(target, tol=1e-8) < 2:
        raise ValueError("a linear scaffold does not define a unique common body frame")
    aligned, rotations = [], []
    for frame in raw:
        anchors = frame[scaffold] - np.average(frame[scaffold], axis=0, weights=masses[scaffold])
        u, _, v = np.linalg.svd((anchors * masses[scaffold, None]).T @ target)
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u @ v)
        rotation = u @ sign @ v
        aligned.append((frame - np.average(frame, axis=0, weights=masses)) @ rotation)
        rotations.append(rotation)
    aligned = np.asarray(aligned)
    energies = np.array([r["energy_hartree"] for r in records])
    labels = ["q_" + a["name"] + "_radian" for a in manifest["axes"]]
    with (out / "surface.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*labels, "energy_hartree", "point_id"])
        for r in records:
            writer.writerow([*r["phases_radian"], r["energy_hartree"], r["point_id"]])
    for filename, frames in (("native_geometry.xyz", raw), ("geometry.xyz", aligned)):
        with (out / filename).open("w") as handle:
            for r, frame in zip(records, frames, strict=True):
                handle.write(
                    f"{len(masses)}\n{r['point_id']} energy_hartree={r['energy_hartree']:.16g}\n"
                )
                for atom, xyz in zip(manifest["atoms"], frame, strict=True):
                    handle.write(f"{atom} {xyz[0]:.14f} {xyz[1]:.14f} {xyz[2]:.14f}\n")
    np.savez_compressed(
        out / "scan.npz",
        raw_coordinates_angstrom=raw,
        coordinates_angstrom=aligned,
        masses_amu=masses,
        energies_hartree=energies,
        grid_radian=np.array(manifest["grid_radian"]),
        grid_shape=manifest["grid_shape"],
        scaffold_atoms_zero_based=scaffold,
        frame_rotations=np.array(rotations),
    )
    report = {
        "schema": "matrix.lock.qm_scan_collection.v1",
        "points": len(records),
        "grid_shape": manifest["grid_shape"],
        "labels": labels,
        "coordinate_convention": "SMITH collective local phase divided by fragment-rotation derivative",
        "energy_span_cm1": float(np.ptp(energies) * 219474.6313705),
        "maximum_constraint_residual_radian": max(
            abs(v) for r in records for v in r["constraint_residuals_radian"]
        ),
        "sum_job_elapsed_seconds": sum(r["elapsed_seconds"] for r in records),
        "median_job_elapsed_seconds": float(np.median([r["elapsed_seconds"] for r in records])),
        "embedding": "mass-centered, proper rotation aligning the nonrotating scaffold",
        "scaffold_atoms_zero_based": scaffold,
        "cartesian_symmetrization": manifest["cartesian_symmetrization"],
        "geometry_certification": "NOT_RUN",
        "spectral_equivalence_asserted": False,
    }
    from matrix_chem import (
        extend_permutation_inversion_from_scan,
        derive_permutation_inversion_grid_action,
    )

    try:
        extended = extend_permutation_inversion_from_scan(
            contract, aligned, masses, grid_shape=tuple(manifest["grid_shape"])
        )
        action = derive_permutation_inversion_grid_action(extended, aligned, masses)
        save(out / "pi_action.json", action.to_dict())
        report.update(
            geometry_certification="PASSED",
            pi_group_order=extended.order,
            pi_maximum_rmsd_angstrom=action.maximum_rmsd_angstrom,
            certified_rotors=len(extended.rotors),
            scanned_torsions=len(manifest["axes"]),
        )
        if len(extended.rotors) < len(manifest["axes"]):
            report["geometry_certification"] = "INCOMPLETE_ROTOR_ACTION"
    except ValueError as exc:
        report.update(geometry_certification="REJECTED", geometry_diagnostic=str(exc))
    # Export the physical tensors without silently asserting a molecular
    # symmetry projector or convergence of this diagnostic Fourier grid.
    from matrix_dvr import lam_rotation_surface_from_cartesian_grid, HARTREE_TO_MHZ
    from matrix_rovib import write_lam_rotation_surface

    shape = tuple(manifest["grid_shape"])
    try:
        surface = lam_rotation_surface_from_cartesian_grid(
            tuple(np.array(g) for g in manifest["grid_radian"]),
            ((energies - energies.min()) * HARTREE_TO_MHZ).reshape(shape),
            masses, aligned.reshape(shape + (len(masses), 3)),
            periodic=(True,) * len(shape), labels=labels, align=False,
            metadata={"producer": "ORACLE/SMITH/GDV", "qm_scan_manifest": "manifest.json",
                      "grid_convergence_verified": False, "symmetry_adaptation": "not_applied",
                      "energy_reference_hartree": float(energies.min())},
        )
        write_lam_rotation_surface(out / "lock_surface.npz", surface)
        report.update(kinetic_tensors="EXPORTED", grid_convergence_verified=False,
                      minimum_F_eigenvalue_MHz=float(np.linalg.eigvalsh(surface.F_MHz).min()),
                      maximum_abs_rho=float(np.max(np.abs(surface.rho))))
    except ValueError as exc:
        report.update(kinetic_tensors="REJECTED", kinetic_diagnostic=str(exc))
    save(out / "collection.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("xyz", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--points", type=int, default=9)
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--memory", default="8GB")
    p.add_argument("--host", default="oracle")
    p.add_argument("--remote-directory", required=True)
    p.add_argument("--route", default=ROUTE)
    p.add_argument("--authorization", type=Path, help="explicit exact-route authorization JSON")
    p.add_argument("--formchk", default=FORMCHK)
    p.add_argument("--optimization-coordinates", choices=("gdv", "smith"), default="gdv")
    r = sub.add_parser("run")
    r.add_argument("directory", type=Path)
    r.add_argument("--point", action="append")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--timeout", type=float, default=1800)
    a = sub.add_parser("audit")
    a.add_argument("directory", type=Path)
    a.add_argument("--pair", nargs=2, action="append", required=True)
    c = sub.add_parser("collect")
    c.add_argument("directory", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "audit": audit, "collect": collect}[args.operation](args)


if __name__ == "__main__":
    main()
