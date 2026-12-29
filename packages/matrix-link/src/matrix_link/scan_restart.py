"""Checkpointed BFGS seeds for scans in one frozen internal-coordinate basis.

Changing a constrained amplitude does not change the remaining scalar GICs.
Their BFGS matrix is therefore retained, including all accumulated secants.
Rigid input poses rotate Cartesian covectors, not the scalar Hessian entries.
This module verifies that identity; it never invents a Cartesian Hessian or
transports a physical Hessian between unrelated coordinate definitions.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np


def curvilinear_scan_seed(definition, source_coordinates_angstrom, coordinate_index,
                         target_value):
    """Change one scan coordinate through LINK's existing nonlinear inverse.

    All other internal values are retained for the initial guess only. The
    subsequent constrained optimization still relaxes its full active tangent.
    No distance-perception thresholds or chemical bonds are overridden.
    """
    from matrix_smith import build_gic_b_matrix, evaluate_gic_values
    from .internal_coordinates import nonlinear_internal_coordinate_step

    xyz = np.asarray(source_coordinates_angstrom, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("a finite preceding-point molecular geometry is required")
    original = np.asarray(evaluate_gic_values(definition, coordinates_angstrom=xyz))
    index = int(coordinate_index)
    if (not 0 <= index < len(original) or not np.isfinite(target_value)
            or len(original) != definition.rank):
        raise ValueError("an independent frozen internal basis and valid scan coordinate are required")
    target = original.copy()
    target[index] = float(target_value)
    def values(x):
        return np.asarray(evaluate_gic_values(definition, coordinates_angstrom=x))
    def evaluate(x):
        return values(x), np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=x).rows)
    result = nonlinear_internal_coordinate_step(xyz, target, evaluate, evaluate_values=values)
    if not result.converged:
        raise ValueError("curvilinear scan seed did not realize the requested internal values")
    realized = values(result.coordinates_angstrom)
    residual = float(np.max(np.abs(realized-target)))
    if residual > 1e-8:
        raise ValueError("curvilinear scan seed violates the fixed internal-coordinate target")
    bond_errors = []
    for primitive in definition.primitives:
        if primitive.function == "R" and len(primitive.atoms) == 2:
            left, right = (int(i)-1 for i in primitive.atoms)
            old_length = np.linalg.norm(xyz[left]-xyz[right])
            new_length = np.linalg.norm(result.coordinates_angstrom[left]-result.coordinates_angstrom[right])
            bond_errors.append(abs(float(new_length-old_length)))
    proof = dict(status="PASS", owner="LINK nonlinear_internal_coordinate_step",
        seed_policy="curvilinear", coordinate_index=index, source_value=float(original[index]),
        target_value=float(target_value), realized_value=float(realized[index]),
        maximum_internal_residual=residual, iterations=int(result.iterations),
        maximum_primitive_bond_length_change_angstrom=max(bond_errors, default=0.),
        initial_guess_only=True, optimization_constraints_unchanged=True, new_QM=0)
    return result.coordinates_angstrom, proof


def accepted_scan_checkpoint(run_directory):
    """Find the native gradient matching the latest accepted Hessian geometry."""
    from .scan import read_point_result

    root = Path(run_directory)
    hessian_path = root / "optimizer_hessian.json"
    payload = json.loads(hessian_path.read_text())
    xyz = np.asarray(payload["coordinates_angstrom"], dtype=float)
    for path in sorted((root / "points").glob("*.json"), reverse=True):
        result = read_point_result(path)
        coords = np.asarray(result.backend_coordinates_angstrom, dtype=float)
        if (result.status != "completed" or result.gradient_hartree_per_bohr is None
                or coords.shape != xyz.shape or not np.allclose(coords, xyz, atol=1e-9, rtol=0)):
            continue
        checkpoint = Path(result.execution["restart_artifact"])
        if not checkpoint.is_file():
            raise FileNotFoundError("accepted scan point electronic checkpoint is missing")
        return dict(hessian_path=str(hessian_path), result_path=str(path),
                    electronic_checkpoint=str(checkpoint),
                    hessian_sha256=hashlib.sha256(hessian_path.read_bytes()).hexdigest(),
                    result_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    raise ValueError("no saved gradient matches the accepted BFGS geometry")


def reuse_scan_bfgs_hessian(hessian_path, source_model, target_model, *,
                          rotation=None, translation_angstrom=None):
    """Reuse a BFGS seed only after verifying a shared frozen scalar GIC basis.

    The row-vector pose convention is x_target = x_source @ rotation + t.
    The target amplitude may differ: the matrix remains an approximate seed,
    not an assertion that the curvature is unchanged along the scan.
    """
    from matrix_smith import build_gic_b_matrix, evaluate_gic_values
    from .optimizer import read_optimizer_hessian

    path = Path(hessian_path)
    payload = json.loads(path.read_text())
    labels = tuple(payload.get("labels", ()))
    if not labels or labels != tuple(source_model.labels) or labels != tuple(target_model.labels):
        raise ValueError("BFGS seed active coordinate labels differ")
    source, target = source_model.sonic_definition, target_model.sonic_definition
    if source is None or target is None:
        raise ValueError("BFGS scan reuse requires frozen SMITH definitions")
    if tuple(map(asdict, source.gics)) != tuple(map(asdict, target.gics)):
        raise ValueError("BFGS scan reuse requires the same scalar GIC combinations")
    if len(source.primitives) != len(target.primitives):
        raise ValueError("BFGS scan primitive definitions differ")
    for old, new in zip(source.primitives, target.primitives):
        a, b = asdict(old), asdict(new)
        if old.function in {"SOOP", "SYCART"}:
            a.pop("refs"); b.pop("refs")
        if a != b:
            raise ValueError("BFGS scan primitive definitions differ")
    rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    shift = np.zeros(3) if translation_angstrom is None else np.asarray(translation_angstrom, dtype=float)
    if (rot.shape != (3, 3) or shift.shape != (3,) or not np.isfinite(rot).all()
            or not np.isfinite(shift).all() or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-10, rtol=0)
            or abs(np.linalg.det(rot)-1.) > 1e-10):
        raise ValueError("a finite proper rigid input-pose transformation is required")
    xyz = np.asarray(payload["coordinates_angstrom"], dtype=float)
    moved = xyz @ rot + shift
    old_b = np.asarray(build_gic_b_matrix(source, coordinates_angstrom=xyz).rows)
    new_b = np.asarray(build_gic_b_matrix(target, coordinates_angstrom=moved).rows)
    rotated_b = (old_b.reshape(old_b.shape[0], -1, 3) @ rot).reshape(old_b.shape)
    b_error = float(np.max(np.abs(rotated_b-new_b)))
    value_error = float(np.max(np.abs(
        np.asarray(evaluate_gic_values(source, coordinates_angstrom=xyz))
        - np.asarray(evaluate_gic_values(target, coordinates_angstrom=moved)))))
    if b_error > 1e-7 or value_error > 1e-8:
        raise ValueError("frozen scalar coordinates or covectors changed between scan points")
    matrix = read_optimizer_hessian(path, expected_labels=labels)
    proof = dict(status="PASS", source_hessian=str(path),
                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 source_update=payload.get("source"), active_labels=list(labels),
                 scalar_coordinate_value_error=value_error, covector_rotation_error=b_error,
                 seed_policy="reuse accumulated BFGS; no model-Hessian reinitialization",
                 cartesian_pose_only=True, new_QM=0)
    return matrix, proof


def prepare_relaxed_scan_continuation(request):
    """KeyMaker's general LINK continuation stage; never launches QM jobs.

    Applications supply frozen source/target coordinate files and their rigid
    poses. The same operation serves ground/excited-state scans, including
    partial-point recovery. It is independent of DVR and molecular identity.
    """
    from matrix_chem import read_enriched_xyz
    from matrix_core import resolve_keymaker_protocol
    from .optimizer import coordinate_model_from_xyzin
    from .scan import read_point_result

    schema = request.get("schema")
    if schema not in {"matrix.link.relaxed_scan_continuation_request.v1",
                      "matrix.link.relaxed_scan_continuation_request.v2"}:
        raise ValueError("a general LINK scan-continuation request is required")
    current = bool(request.get("same_point", False))
    # A caller with work already accepted at the current amplitude must not
    # replace it with an older neighbouring-point matrix.
    record = request.get("current") or request.get("previous")
    if record is None:
        raise ValueError("a current-point or previous-point restart record is required")
    if request.get("current") is not None and not current:
        raise ValueError("current-point BFGS updates require same_point=True")
    saved = accepted_scan_checkpoint(record["LINK_directory"])
    old = read_point_result(saved["result_path"])
    labels = json.loads(Path(saved["hessian_path"]).read_text())["labels"]
    source = coordinate_model_from_xyzin(record["source_xyzin"], kind="sonic", coordinates=labels)
    target_path = Path(request["target_xyzin"])
    target = coordinate_model_from_xyzin(target_path, kind="sonic", coordinates=labels)
    old_pose = request["source_pose"]
    new_pose = request["target_pose"]
    rotation = np.asarray(old_pose["rotation"]).T @ np.asarray(new_pose["rotation"])
    shift = (np.asarray(new_pose["translation_angstrom"])
             - np.asarray(old_pose["translation_angstrom"]) @ rotation)
    matrix, proof = reuse_scan_bfgs_hessian(saved["hessian_path"], source, target,
        rotation=rotation, translation_angstrom=shift)
    if schema.endswith(".v2") and not current:
        from matrix_smith import evaluate_gic_values
        seed_proof = request.get("seed_qualification")
        if not seed_proof or seed_proof.get("seed_policy") != "curvilinear":
            raise ValueError("a new v2 scan point requires its curvilinear seed qualification")
        before = np.asarray(evaluate_gic_values(source.sonic_definition,
            coordinates_angstrom=np.asarray(old.backend_coordinates_angstrom)))
        target_xyz = np.asarray(read_enriched_xyz(target_path).coordinates_angstrom)
        realized = np.asarray(evaluate_gic_values(target.sonic_definition,
            coordinates_angstrom=target_xyz))
        expected = before.copy()
        index = int(seed_proof["coordinate_index"])
        if not 0 <= index < len(expected):
            raise ValueError("curvilinear scan seed coordinate is outside the frozen basis")
        expected[index] = float(seed_proof["target_value"])
        residual = float(np.max(np.abs(realized-expected)))
        if not np.isfinite(residual) or residual > 1e-8:
            raise ValueError("imported scan seed changed its transverse internal values")
        proof["imported_seed_internal_value_error"] = residual
    repair = request.get("repair_legacy_seed")
    if repair is not None:
        if not current or request.get("previous") is None:
            raise ValueError("legacy-seed repair requires current and previous scan records")
        previous = request["previous"]
        previous_saved = accepted_scan_checkpoint(previous["LINK_directory"])
        previous_model = coordinate_model_from_xyzin(previous["source_xyzin"], kind="sonic", coordinates=labels)
        previous_pose = repair["previous_pose"]
        prev_rot = np.asarray(previous_pose["rotation"]).T @ np.asarray(new_pose["rotation"])
        prev_shift = (np.asarray(new_pose["translation_angstrom"])
                      - np.asarray(previous_pose["translation_angstrom"]) @ prev_rot)
        inherited, inherited_proof = reuse_scan_bfgs_hessian(previous_saved["hessian_path"],
            previous_model, target, rotation=prev_rot, translation_angstrom=prev_shift)
        matrix, replay_proof = repair_scan_bfgs_seed(inherited, matrix,
            repair["legacy_initial_hessian"], repair["accepted_secants"],
            optimizer_settings=repair.get("optimizer_settings", {}))
        proof.update(legacy_seed_repair=replay_proof, inherited_previous_point=inherited_proof)
    transformed = np.asarray(old.backend_coordinates_angstrom) @ rotation + shift
    cached = None
    if current:
        coords = np.asarray(read_enriched_xyz(target_path).coordinates_angstrom)
        if not np.allclose(transformed, coords, atol=1e-8, rtol=0):
            raise ValueError("same-point continuation changed the accepted geometry")
        cached = dict(coordinates_angstrom=coords.tolist(),
            gradient_hartree_per_bohr=(np.asarray(old.gradient_hartree_per_bohr).reshape(-1, 3) @ rotation).ravel().tolist())
    version = "v2" if schema.endswith(".v2") else "v1"
    protocol = resolve_keymaker_protocol("link-relaxed-scan-hessian-continuation."+version)
    proof.update(current_point_precedence=request.get("current") is not None,
        electronic_checkpoint=saved["electronic_checkpoint"], source_result=saved["result_path"])
    result = dict(schema="matrix.link.relaxed_scan_continuation_result."+version,
        status="PREPARED_NO_QM", protocol_id=protocol.protocol_id,
        protocol_sha256=protocol.sha256, initial_hessian=matrix.tolist(),
        electronic_checkpoint=saved["electronic_checkpoint"],
        electronic_reference_result=saved["result_path"], cached_evaluation=cached,
        qualification=proof, new_QM=0)
    if version == "v2":
        result["seed_qualification"] = request.get("seed_qualification")
    return result


def repair_scan_bfgs_seed(inherited_hessian, archived_hessian, legacy_initial_hessian,
                         accepted_secants, *, optimizer_settings=None):
    """Repair an old model seed without losing verified accepted BFGS updates.

    First reproduce the archived matrix using LINK's original update owner.
    Only then replay exactly those secants on the inherited neighbouring-point
    matrix. No geometry, energy, gradient, or electronic checkpoint is redone.
    """
    from .optimizer import OptimizerSettings, _update_hessian

    settings = OptimizerSettings(**(optimizer_settings or {}))
    if settings.stationary_point != "minimum" or settings.hessian_update not in {"auto", "bfgs"}:
        raise ValueError("legacy scan repair requires the original minimum BFGS update")
    old = np.asarray(legacy_initial_hessian, dtype=float)
    inherited = np.asarray(inherited_hessian, dtype=float)
    archived = np.asarray(archived_hessian, dtype=float)
    if (old.ndim != 2 or old.shape[0] != old.shape[1]
            or inherited.shape != old.shape or archived.shape != old.shape
            or not accepted_secants or not all(np.isfinite(x).all() for x in (old, inherited, archived))):
        raise ValueError("matching finite matrices and explicit accepted secants are required")
    def replay(matrix):
        statuses = []
        for item in accepted_secants:
            step, dy = np.asarray(item["step"]), np.asarray(item["gradient_change"])
            metric = None if item.get("metric") is None else np.asarray(item["metric"])
            if step.shape != (len(old),) or dy.shape != step.shape or not np.isfinite(step).all() or not np.isfinite(dy).all():
                raise ValueError("accepted scan secant has invalid shape or values")
            matrix, status = _update_hessian(matrix, step, dy, settings, metric=metric)
            statuses.append(status)
        return matrix, statuses
    reconstructed, _ = replay(old)
    error = float(np.max(np.abs(reconstructed-archived)))
    if error > 1e-8:
        raise ValueError("accepted BFGS history does not reproduce the archived Hessian")
    result, statuses = replay(inherited)
    return result, dict(status="PASS", archived_matrix_replay_error=error,
        accepted_updates_retained=len(accepted_secants), update_statuses=statuses, new_QM=0)


def scan_continuation_evaluations(prepared):
    """Bind the prepared native state to LINK's existing cache/APOC interfaces."""
    from dataclasses import replace
    from .optimizer import OptimizerEvaluation
    from .scan import read_point_result

    old = read_point_result(prepared["electronic_reference_result"])
    n = len(prepared["initial_hessian"])
    reference = OptimizerEvaluation(q=np.zeros(n),
        coordinates_angstrom=np.asarray(old.backend_coordinates_angstrom), result=old)
    cached = prepared["cached_evaluation"]
    if cached is None:
        return reference, None
    coords = np.asarray(cached["coordinates_angstrom"])
    result = replace(old, backend_coordinates_angstrom=coords,
        gradient_hartree_per_bohr=np.asarray(cached["gradient_hartree_per_bohr"]))
    return reference, OptimizerEvaluation(q=np.zeros(n), coordinates_angstrom=coords, result=result)
