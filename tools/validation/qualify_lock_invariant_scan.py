#!/usr/bin/env python3
"""Qualify a PI-constrained Fourier model against unchanged QM geometries.

The shared ORACLE contract and the SMITH coordinate audit supply all actions.
A constant body-frame representation is derived from the invariant scaffold
Gram matrix, with closure checked explicitly. No molecular group is hardcoded.
Only the interpolating model is constrained; source observations are read-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import itertools

import numpy as np

from interpolate_lock_qm_scan import design, frequencies, sha, write_json
from continue_lock_fourier_scan import surface_from_coefficients
from matrix_chem import PermutationInversionGridAction
from matrix_dvr import lam_rotation_surface_from_cartesian_grid
from matrix_rovib import write_lam_rotation_surface


def constant_frame(source, contract, masses, original):
    info = json.loads((source / "report.json").read_text())
    anchors = np.array(info["scaffold_atoms_zero_based"])
    lookup = {int(atom): k for k, atom in enumerate(anchors)}
    permutations = []
    for op in contract.operations:
        inverse = np.argsort(op.permutation)
        if set(inverse[anchors]) != set(anchors):
            raise ValueError("the inferred scaffold is not preserved by the PI group")
        permutations.append(np.array([lookup[int(atom)] for atom in inverse[anchors]]))
    # A uniform-grid mean removes the torsional phase bias of incomplete QM sampling.
    _, grid_xyz, _ = surface_from_coefficients(source, 15)
    reference = grid_xyz.mean(axis=0)[anchors]
    weights = masses[anchors]
    reference -= np.average(reference, axis=0, weights=weights)
    y = reference * np.sqrt(weights[:, None])
    transformed = [
        (-1 if op.inverted else 1) * y[p]
        for op, p in zip(contract.operations, permutations, strict=True)
    ]
    gram = sum(v @ v.T for v in transformed) / contract.order
    values, vectors = np.linalg.eigh(gram)
    # A rank-two invariant scaffold admits a unique proper three-dimensional
    # action by extending the plane action to its oriented normal. Reject a
    # nonplanar scaffold here rather than assuming a molecular point group.
    if values[-3] > values[-1] * 1e-8:
        raise ValueError(
            "constant-frame planar scaffold certificate failed; a general frame field is required"
        )
    q = vectors[:, -2:]
    reduced = []
    closure = 0.0
    for op, p in zip(contract.operations, permutations, strict=True):
        moved = (-1 if op.inverted else 1) * q[p]
        d = q.T @ moved
        closure = max(closure, float(np.max(np.abs(moved - q @ d))))
        reduced.append(d)
    if closure > 1e-10:
        raise ValueError("selected scaffold subspace is not invariant")
    target = np.column_stack((q * np.sqrt(values[-2:]), np.zeros(len(q))))
    target /= np.sqrt(weights[:, None])
    u, _, vt = np.linalg.svd((target * weights[:, None]).T @ reference)
    sign = np.eye(3)
    sign[-1, -1] = np.linalg.det(u @ vt)
    orientation = u @ sign @ vt
    target = target @ orientation
    rotations = []
    for d in reduced:
        c = np.zeros((3, 3))
        c[:2, :2] = d.T
        c[2, 2] = np.linalg.det(d)
        rotations.append(orientation.T @ c @ orientation)
    rotations = np.array(rotations)
    table = np.array(contract.multiplication_table())
    error = max(
        float(np.max(abs(rotations[table[g, h]] - rotations[h] @ rotations[g])))
        for g in range(contract.order)
        for h in range(contract.order)
    )
    if error > 1e-10 or np.max(abs(np.linalg.det(rotations) - 1)) > 1e-10:
        raise ValueError(
            "derived constant rotations do not form the required proper anti-representation"
        )
    aligned = []
    for frame in original:
        scaffold = frame[anchors] - np.average(frame[anchors], axis=0, weights=weights)
        u, _, vt = np.linalg.svd((scaffold * weights[:, None]).T @ target)
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u @ vt)
        centered = frame - np.average(frame, axis=0, weights=masses)
        aligned.append(centered @ (u @ sign @ vt))
    return (
        np.array(aligned),
        rotations,
        {
            "scaffold_atoms_zero_based": anchors.tolist(),
            "invariant_subspace_residual": closure,
            "rotation_group_residual": error,
            "scaffold_gram_eigenvalues": values.tolist(),
            "scope": "certified invariant rank-two scaffold; nonplanar cases explicitly rejected",
        },
    )


def geometry_model(q, xyz, masses, contract, actions, rotations, order):
    modes = frequencies((order,) * q.shape[1], "tensor", order)
    points = np.concatenate(
        [q @ np.array(a["linear"]).T + np.array(a["grid_translation_radian"]) for a in actions]
    )
    observations = np.concatenate(
        [op.apply(xyz) @ c for op, c in zip(contract.operations, rotations, strict=True)]
    )
    x = design(points, modes)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-10))
    if rank != x.shape[1]:
        raise ValueError("symmetry-augmented Fourier design is not identifiable")
    coeff = (vt.T / s) @ u.T @ observations.reshape((len(points), -1))
    predicted = (design(q, modes) @ coeff).reshape(xyz.shape)
    errors = np.sqrt(
        np.sum((predicted - xyz) ** 2 * masses[None, :, None], axis=(1, 2)) / masses.sum()
    )
    # Remove all symmetry-generated copies of a QM point together. This checks
    # consistency at measured orbits, not accuracy in an unsampled orbit.
    cv = []
    for i in range(len(q)):
        keep = np.arange(len(points)) % len(q) != i
        uc, sc, vc = np.linalg.svd(x[keep], full_matrices=False)
        if sc[-1] < sc[0] * 1e-10:
            raise ValueError("point-deletion geometry fit loses identifiability")
        cf = (vc.T / sc) @ uc.T @ observations[keep].reshape((keep.sum(), -1))
        delta = (design(q[i : i + 1], modes) @ cf).reshape((-1, 3)) - xyz[i]
        cv.append(float(np.sqrt(np.sum(delta**2 * masses[:, None]) / masses.sum())))
    return {
        "chart": "cartesian",
        "modes": modes.tolist(),
        "coefficients": coeff.tolist(),
        "atom_count": len(masses),
    }, {
        "maximum_harmonic": order,
        "design_rank": rank,
        "condition_number": float(s[0] / s[-1]),
        "training_rms_angstrom": float(np.sqrt(np.mean(errors**2))),
        "point_deletion_rms_angstrom": float(np.sqrt(np.mean(np.array(cv) ** 2))),
        "point_deletion_maximum_angstrom": max(cv),
        "validation_scope": "all generated copies omitted together; other observed points in the same symmetry orbit remain; not an extrapolation error bound",
    }


def covariance(surface, action, actions):
    shape = surface.grid_shape
    d = len(shape)
    f = surface.F_MHz.reshape((-1, d, d))
    r = surface.R_MHz.reshape((-1, 3, 3))
    rho = surface.rho.reshape((-1, 3, d))
    errors = {
        name: 0.0 for name in ("potential_MHz", "geometric_potential_MHz", "F_MHz", "R_MHz", "rho")
    }
    for g, a in enumerate(actions):
        t = action.targets[g]
        c = action.compensating_rotations[g]
        b = np.array(a["linear"])
        predictions = {
            "F_MHz": b @ f @ b.T,
            "R_MHz": c.swapaxes(-1, -2) @ r @ c,
            "rho": c.swapaxes(-1, -2) @ rho @ b.T,
        }
        for name, values in (("F_MHz", f), ("R_MHz", r), ("rho", rho)):
            errors[name] = max(errors[name], float(np.max(abs(values[t] - predictions[name]))))
        for name in ("potential_MHz", "geometric_potential_MHz"):
            values = np.asarray(getattr(surface, name)).ravel()
            errors[name] = max(errors[name], float(np.max(abs(values[t] - values))))
    return errors


def build(source, audit_path, action_path, output, grids):
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text())
    template = PermutationInversionGridAction.from_dict(json.loads(action_path.read_text()))
    actions = audit["operations"]
    shift = np.array(audit["origin_shift_radian"])
    with np.load(source / "reconstruction.npz") as data:
        masses = data["masses_amu"]
        q = data["source_q_radian"] - shift
        original = data["raw_coordinates_angstrom"]
        maximum_harmonic = (int(np.min(data["grid_shape"])) - 1) // 2
    xyz, rotations, frame_info = constant_frame(source, template.contract, masses, original)
    models = [
        geometry_model(q, xyz, masses, template.contract, actions, rotations, order)
        for order in range(1, maximum_harmonic + 1)
    ]
    model, selected = min(models, key=lambda pair: pair[1]["point_deletion_rms_angstrom"])
    energy = audit["invariant_potential_diagnostic"]["energy_fourier_original_origin"]
    coefficients = {
        "basis": "real Fourier; centered SMITH coordinates",
        "geometry_angstrom": model,
        "energy_cm1_original_origin": energy,
        "origin_shift_radian": shift.tolist(),
    }
    write_json(output / "fourier_coefficients.json", coefficients)
    report = {
        "schema": "matrix.lock.invariant_fourier_qualification.v1",
        "source": str(source),
        "source_sha256": sha(source / "reconstruction.npz"),
        "audit_sha256": sha(audit_path),
        "producer_sha256": sha(Path(__file__)),
        "group_order": template.contract.order,
        "frame": frame_info,
        "geometry_candidates": [m[1] for m in models],
        "geometry_selected": selected,
        "observations_modified": False,
        "experimental_frequencies_used": False,
        "grids": {},
    }
    for n in grids:
        axes = tuple(2 * np.pi * np.arange(n) / n for _ in range(q.shape[1]))
        mesh = np.array(list(itertools.product(*axes)))
        geometry = (
            design(mesh, np.array(model["modes"])) @ np.array(model["coefficients"])
        ).reshape((-1, len(masses), 3))
        potential = (
            design(mesh + shift, np.array(energy["modes"]))
            @ np.array(energy["coefficients"])
            * 29979.2458
        )
        targets = []
        for a in actions:
            mapped = (mesh @ np.array(a["linear"]).T + np.array(a["grid_translation_radian"])) % (
                2 * np.pi
            )
            index = np.rint(mapped * n / (2 * np.pi)).astype(int) % n
            if np.max(abs(np.exp(1j * (mapped - index * 2 * np.pi / n)) - 1)) > 1e-10:
                raise ValueError("grid does not support the inferred PI translations")
            targets.append(np.ravel_multi_index(tuple(index.T), (n,) * len(axes)))
        errors = [
            np.max(abs(op.apply(geometry) @ c - geometry[t]))
            for op, c, t in zip(template.contract.operations, rotations, targets, strict=True)
        ]
        if max(errors) > 1e-9:
            raise ValueError(f"equivariant geometry residual {max(errors)}")
        action = PermutationInversionGridAction(
            template.contract,
            np.array(targets),
            np.broadcast_to(rotations[:, None], (len(rotations), len(mesh), 3, 3)),
            float(max(errors)),
        )
        surface = lam_rotation_surface_from_cartesian_grid(
            axes,
            potential.reshape((n,) * len(axes)),
            masses,
            geometry.reshape((n,) * len(axes) + (len(masses), 3)),
            periodic=(True,) * len(axes),
            align=False,
            metadata={
                "producer": "PI-constrained Fourier model of QM observations",
                "observations_modified": False,
                "oracle_pi_grid_action": action.to_dict(),
            },
        )
        report["grids"][str(n)] = {
            "geometry_equivariance_maximum_angstrom": float(max(errors)),
            "covariance_residuals": covariance(surface, action, actions),
        }
        write_lam_rotation_surface(output / f"lock_surface_grid{n}.npz", surface)
        write_json(output / f"pi_action_grid{n}.json", action.to_dict())
        write_json(output / "report.json", report)
        print(json.dumps({"grid": n, **report["grids"][str(n)]}), flush=True)
    print(json.dumps({"geometry_selected": selected, "frame": frame_info}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grids", type=int, nargs="+", default=[45, 51])
    args = parser.parse_args()
    build(
        args.source.resolve(),
        args.audit.resolve(),
        args.action.resolve(),
        args.output.resolve(),
        args.grids,
    )


if __name__ == "__main__":
    main()
