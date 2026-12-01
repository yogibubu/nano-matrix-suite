#!/usr/bin/env python3
"""Reconstruct incomplete periodic QM scans from converged samples only.

Real multidimensional Fourier least squares, with rank/conditioning checks and
analytic leave-one-out residuals. No molecular symmetry, barrier correction or
experimental observation is imposed. Original QM point records are read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source))

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def frequencies(limits, family, order):
    result = []
    for k in itertools.product(*(range(-m, m + 1) for m in limits)):
        if not any(k) or next(v for v in k if v) < 0:
            continue
        norm = max(map(abs, k)) if family == "tensor" else sum(map(abs, k))
        if norm <= order:
            result.append(k)
    return np.array(result, dtype=int).reshape((-1, len(limits)))


def design(q, modes):
    phase = np.asarray(q) @ modes.T
    return np.column_stack((np.ones(len(q)), np.cos(phase), np.sin(phase)))


def fit_models(q, values, limits, weights):
    """Select full-rank Fourier models with a finite-sample complexity penalty.

    The corrected information score uses sample-wise weighted residual norms.
    Independent, nested deletion diagnostics quantify predictive limitations.
    """
    y = np.asarray(values).reshape((len(q), -1))
    weights = np.asarray(weights).reshape(-1)
    candidates, accepted, seen = [], [], set()
    proposals = []
    for family in ("tensor", "total_degree"):
        maximum = max(limits) if family == "tensor" else sum(limits)
        for order in range(maximum + 1):
            modes = frequencies(limits, family, order)
            proposals.append((family, order, modes))
    # Group orthogonal matching pursuit selects sine/cosine pairs from the
    # complete resolvable dictionary. Selection uses QM samples only and is
    # repeated inside each outer validation fold (see nested_validation).
    dictionary = frequencies(limits, "tensor", max(limits))
    chosen = []
    current = np.ones((len(q), 1))
    for step in range((len(q) - 3) // 2):
        u = np.linalg.qr(current, mode="reduced")[0]
        residual = y - u @ (u.T @ y)
        best = None
        for i in range(len(dictionary)):
            if i in chosen:
                continue
            pair = design(q, dictionary[i : i + 1])[:, 1:]
            orthogonal = pair - u @ (u.T @ pair)
            up, sp, _ = np.linalg.svd(orthogonal, full_matrices=False)
            if sp[-1] < 1e-10:
                continue
            gain = float(np.sum((up.T @ residual) ** 2 * weights))
            if best is None or gain > best[0]:
                best = (gain, i)
        if best is None:
            break
        chosen.append(best[1])
        modes = dictionary[chosen].copy()
        proposals.append(("adaptive_pairs", step + 1, modes))
        current = design(q, modes)
    for family, order, modes in proposals:
        signature = tuple(map(tuple, modes))
        if signature in seen:
            continue
        seen.add(signature)
        x = design(q, modes)
        row = {"family": family, "order": order, "parameters": x.shape[1]}
        candidates.append(row)
        if x.shape[1] > len(q) - 3:
            row["status"] = "INSUFFICIENT_SAMPLES"
            continue
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        rank = int(np.sum(s > s[0] * 1e-12))
        row["rank"] = rank
        if rank != x.shape[1]:
            row["status"] = "RANK_DEFICIENT"
            continue
        condition = float(s[0] / s[-1])
        leverage = np.sum(u * u, axis=1)
        row.update(condition_number=condition, maximum_leverage=float(leverage.max()))
        if condition > 1e8:
            row["status"] = "ILL_CONDITIONED"
            continue
        pinv = (vt.T / s) @ u.T
        coefficients = pinv @ y
        residual = y - x @ coefficients
        supported = leverage < 1 - 1e-9
        loo = np.zeros_like(residual)
        loo[supported] = residual[supported] / (1 - leverage[supported, None])
        error = np.sqrt(np.sum(loo[supported] ** 2 * weights, axis=1))
        mse = float(np.mean(np.sum(residual**2 * weights, axis=1)))
        k = x.shape[1] + 1
        floor = np.finfo(float).eps ** 2 * max(1.0, float(np.mean(y**2)))
        score = len(q) * np.log(max(mse, floor)) + 2 * k + 2 * k * (k + 1) / (len(q) - k - 1)
        row.update(
            status="ACCEPTED",
            training_rms=float(np.sqrt(mse)),
            corrected_information_score=float(score),
            loo_supported_points=int(supported.sum()),
            loo_rms=float(np.sqrt(np.mean(error**2))) if len(error) else None,
            loo_maximum=float(error.max()) if len(error) else None,
        )
        accepted.append((row, modes, coefficients, pinv, loo))
    if not accepted:
        raise ValueError("no identifiable Fourier model with residual degrees of freedom")
    accepted.sort(key=lambda item: (item[0]["corrected_information_score"], item[0]["parameters"]))
    return accepted, candidates


def nested_validation(q, values, limits, weights, evaluation_q, decoder=None):
    """Repeat harmonic selection with each observation excluded entirely."""
    y = np.asarray(values).reshape((len(q), -1))
    residuals, predictions, selected = [], [], []
    for omitted in range(len(q)):
        keep = np.arange(len(q)) != omitted
        models, _ = fit_models(q[keep], y[keep], limits, weights)
        best = models[0]
        observed = y[omitted : omitted + 1]
        predicted = evaluate(best, q[omitted : omitted + 1])
        grid_values = evaluate(best, evaluation_q)
        if decoder is not None:
            observed = decoder(observed, q[omitted : omitted + 1])
            predicted = decoder(predicted, q[omitted : omitted + 1])
            grid_values = decoder(grid_values, evaluation_q)
        residuals.append((observed - predicted).ravel())
        predictions.append(grid_values)
        selected.append(best[0])
    errors = np.sqrt(np.sum(np.asarray(residuals) ** 2 * weights, axis=1))
    return {
        "rms": float(np.sqrt(np.mean(errors**2))),
        "maximum": float(errors.max()),
        "folds": len(q),
        "selection_repeated_in_each_fold": True,
        "selected_models": selected,
    }, np.array(predictions)


def common_frame(raw, reference, masses, axes):
    moving = set().union(*(set(a["moving_atoms_zero_based"]) for a in axes))
    centres = {a["axis_zero_based"][1] for a in axes}
    scaffold = sorted((set(range(len(masses))) - moving) | centres)
    target = reference[scaffold] - np.average(reference[scaffold], axis=0, weights=masses[scaffold])
    if np.linalg.matrix_rank(target, tol=1e-8) < 2:
        raise ValueError("a linear scaffold does not define a unique common body frame")
    aligned = []
    for frame in raw:
        anchors = frame[scaffold] - np.average(frame[scaffold], axis=0, weights=masses[scaffold])
        u, _, vt = np.linalg.svd((anchors * masses[scaffold, None]).T @ target)
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u @ vt)
        aligned.append((frame - np.average(frame, axis=0, weights=masses)) @ (u @ sign @ vt))
    return np.array(aligned), scaffold


def evaluate(model, q):
    return design(q, model[1]) @ model[2]


def rotate_geometry_chart(values, q, axes, *, inverse=False):
    """Exactly undo/reapply the SMITH fragment rotations, without projection."""
    from run_lock_qm_scan import rotate

    frames = np.asarray(values).reshape((len(q), -1, 3)).copy()
    order = list(range(len(axes)))
    if inverse:
        order.reverse()
    for row, phases in enumerate(q):
        for axis in order:
            specification = axes[axis]
            frames[row] = rotate(
                frames[row],
                specification["axis_zero_based"],
                specification["moving_atoms_zero_based"],
                (-1 if inverse else 1) * phases[axis],
            )
    return frames.reshape((len(q), -1))


def qualify_surfaces(out, energy_model, geometry_model, masses, labels, metadata, decoder=None):
    """Small native-solver grid/contraction diagnostics for the fitted surface.

    These checks establish discretization sensitivity of this interpolant only;
    they do not replace missing electronic-structure samples or experimental
    assignments. All comparisons use the same geometric-potential convention.
    """
    from matrix_dvr import lam_rotation_surface_from_cartesian_grid
    from matrix_rovib import solve_lam_rotation, write_lam_rotation_surface

    dimension = len(labels)
    if dimension > 2:
        raise ValueError("bounded qualification supports at most two scan coordinates")
    runs, spectra = [], {}
    for n, retained in ((9, 81), (15, 81), (21, 81), (27, 81), (33, 81), (39, 81), (39, 121)):
        grids = tuple(2 * np.pi * np.arange(n) / n for _ in labels)
        points = np.array(list(itertools.product(*grids)))
        shape = (n,) * dimension
        geometry = evaluate(geometry_model, points)
        if decoder is not None:
            geometry = decoder(geometry, points)
        geometry = geometry.reshape(shape + (len(masses), 3))
        potential = (evaluate(energy_model, points).ravel() * 29979.2458).reshape(shape)
        surface = lam_rotation_surface_from_cartesian_grid(
            grids,
            potential,
            masses,
            geometry,
            periodic=(True,) * dimension,
            align=False,
            labels=labels,
            metadata=metadata,
        )
        count = min(retained, int(np.prod(shape)))
        result = solve_lam_rotation(
            surface, j_values=(0, 1), lam_state_count=count, level_count=min(18, count), workers=2
        )
        key = f"grid{n}_states{count}"
        spectra[key] = {
            str(j): (block.energies_MHz[:9] - result.ground_energy_MHz).tolist()
            for j, block in result.blocks.items()
        }
        runs.append(
            {
                "key": key,
                "grid_points_per_axis": n,
                "retained_states": count,
                "assembly_backends": list(result.assembly_backends),
                "hermiticity_error_MHz": result.hermiticity_error_MHz,
            }
        )
        if n == 39 and retained == 121:
            write_lam_rotation_surface(out / "lock_surface_grid39.npz", surface)
    comparisons = []
    keys = [r["key"] for r in runs]
    for left, right in zip(keys[:-1], keys[1:]):
        comparisons.append(
            {
                "left": left,
                "right": right,
                "max_low_nine_relative_energy_difference_MHz": {
                    j: float(np.max(np.abs(np.array(spectra[left][j]) - spectra[right][j])))
                    for j in ("0", "1")
                },
            }
        )
    return {
        "scope": "numerical convergence of fitted interpolant; no experimental assignment",
        "geometric_potential_included": True,
        "runs": runs,
        "comparisons": comparisons,
        "relative_energies_MHz": spectra,
    }


def reconstruct(args):
    from matrix_chem import read_enriched_xyz, read_permutation_inversion_symmetry
    from matrix_dvr import HARTREE_TO_MHZ, lam_rotation_surface_from_cartesian_grid
    from matrix_rovib import write_lam_rotation_surface

    source = args.directory.resolve()
    out = args.output.resolve()
    if out.exists():
        raise ValueError("output already exists; choose a new snapshot directory")
    manifest = json.loads((source / "manifest.json").read_text())
    shape = tuple(manifest["grid_shape"])
    if any(n % 2 == 0 for n in shape):
        raise ValueError("odd source grids are required to avoid Nyquist ambiguity")
    snapshots = [(source / name / "point.json").read_bytes() for name in manifest["point_ids"]]
    records = [json.loads(value) for value in snapshots]
    completed = np.array([r["status"] == "COMPLETED" for r in records])
    good = completed.copy()
    basis_audit = []
    for i, record in enumerate(records):
        if not completed[i]:
            continue
        log = source / record["point_id"] / (record["point_id"] + ".log")
        if sha(log) != record["log_sha256"]:
            raise ValueError("completed log identity changed")
        text = log.read_text()
        nominal = re.findall(r"NBasis=\s*(\d+)", text)
        used = re.findall(r"NBsUse=\s*(\d+)", text)
        if not nominal or not used:
            raise ValueError("GDV log lacks electronic basis-rank diagnostics")
        full = int(nominal[-1]) == int(used[-1])
        if args.basis_policy == "full" and not full:
            good[i] = False
        basis_audit.append(
            {
                "point_id": record["point_id"],
                "nominal_basis": int(nominal[-1]),
                "used_basis": int(used[-1]),
                "included": bool(good[i]),
                "log_sha256": record["log_sha256"],
            }
        )
    if good.sum() < 4:
        raise ValueError("at least four completed samples are required")
    selected = [r for i, r in enumerate(records) if good[i]]
    for record in selected:
        path = source / record["point_id"] / (record["point_id"] + ".fchk")
        if sha(path) != record["fchk_sha256"]:
            raise ValueError("completed checkpoint identity changed")
    contract = read_permutation_inversion_symmetry(source / "reference.xyzin")
    masses = contract.nuclear_masses_amu()
    reference = read_enriched_xyz(source / "reference.xyzin").coordinates_angstrom
    raw = np.array([r["coordinates_angstrom"] for r in selected])
    aligned, scaffold = common_frame(raw, reference, masses, manifest["axes"])
    q = np.array([r["phases_radian"] for r in selected])
    all_q = np.array([r["phases_radian"] for r in records])
    energies = np.array([r["energy_hartree"] for r in selected])
    offset = float(energies.min())
    cm_per_hartree = HARTREE_TO_MHZ / 29979.2458
    values_cm = (energies - offset) * cm_per_hartree
    limits = tuple((n - 1) // 2 for n in shape)
    geometry_weights = np.repeat(masses / masses.sum(), 3)
    geometry_values = aligned.reshape((len(q), -1))
    decoder = None
    roundtrip_error = 0.0
    if args.geometry_chart == "corotating":
        geometry_values = rotate_geometry_chart(aligned, q, manifest["axes"], inverse=True)
        decoder = lambda values, positions: rotate_geometry_chart(
            values, positions, manifest["axes"]
        )
        roundtrip_error = float(
            np.max(np.abs(decoder(geometry_values, q) - aligned.reshape((len(q), -1))))
        )
        if roundtrip_error > 1e-10:
            raise ValueError("SMITH rotation-chart round trip did not preserve the QM geometry")
    energy_models, energy_candidates = fit_models(q, values_cm, limits, [1.0])
    geometry_models, geometry_candidates = fit_models(q, geometry_values, limits, geometry_weights)
    em, gm = energy_models[0], geometry_models[0]
    predicted_cm = evaluate(em, all_q).ravel()
    predicted_xyz = evaluate(gm, all_q)
    if decoder is not None:
        predicted_xyz = decoder(predicted_xyz, all_q)
    predicted_xyz = predicted_xyz.reshape((-1, len(masses), 3))
    energy_validation, energy_outer = nested_validation(
        q, values_cm, limits, np.array([1.0]), all_q
    )
    geometry_validation, geometry_outer = nested_validation(
        q, geometry_values, limits, geometry_weights, all_q, decoder=decoder
    )
    energy_sensitivity = np.max(np.abs(energy_outer[:, :, 0] - predicted_cm), axis=0)
    geometry_sensitivity = np.max(
        np.sqrt(
            np.sum(
                (geometry_outer - predicted_xyz.reshape((1, len(all_q), -1))) ** 2
                * geometry_weights,
                axis=-1,
            )
        ),
        axis=0,
    )
    out.mkdir(parents=True)
    report = {
        "schema": "matrix.lock.incomplete_qm_fourier.v1",
        "source_directory": str(source),
        "manifest_sha256": sha(source / "manifest.json"),
        "source_code_sha256": sha(Path(__file__)),
        "completed_points": int(completed.sum()),
        "included_points": int(good.sum()),
        "basis_policy": args.basis_policy,
        "electronic_basis_audit": basis_audit,
        "excluded_points": [
            {
                "point_id": r["point_id"],
                "status": r["status"],
                "reason": "REDUCED_ELECTRONIC_BASIS" if completed[i] else r["status"],
            }
            for i, r in enumerate(records)
            if not good[i]
        ],
        "input_record_sha256": {
            r["point_id"]: hashlib.sha256(b).hexdigest() for r, b in zip(records, snapshots)
        },
        "grid_shape": shape,
        "energy_reference_hartree": offset,
        "selection": "corrected information score among identifiable real Fourier models; independently assessed by nested leave-one-out",
        "energy_fit_units": "cm^-1",
        "geometry_fit_units": "mass-weighted atom RMS displacement in angstrom",
        "energy_selected": em[0],
        "geometry_selected": gm[0],
        "geometry_chart": args.geometry_chart,
        "geometry_chart_roundtrip_error_angstrom": roundtrip_error,
        "energy_candidates": energy_candidates,
        "geometry_candidates": geometry_candidates,
        "energy_nested_validation": energy_validation,
        "geometry_nested_validation": geometry_validation,
        "scaffold_atoms_zero_based": scaffold,
        "symmetry_constraints": "none; sine, cosine and mixed harmonics retained",
        "geometry_processing": "proper scaffold alignment and mass centering only",
        "uncertainty_scope": "nested LOO errors and deletion sensitivity with repeated harmonic selection; not calibrated confidence intervals or QM method uncertainty",
        "original_observations_modified": False,
        "spectral_equivalence_asserted": False,
        "interpolated_points_are_independent_QM_evidence": False,
    }
    write_json(out / "source_records.json", records)
    write_json(
        out / "fourier_coefficients.json",
        {
            "basis": "1, cos(k.q), sin(k.q); mode order as listed",
            "energy_cm1": {"modes": em[1].tolist(), "coefficients": em[2].ravel().tolist()},
            "geometry_angstrom": {
                "chart": args.geometry_chart,
                "axes": manifest["axes"],
                "modes": gm[1].tolist(),
                "coefficients": gm[2].tolist(),
                "atom_count": len(masses),
            },
        },
    )
    with (out / "surface.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                *("q" + str(i) + "_radian" for i in range(len(shape))),
                "point_id",
                "source_status",
                "observed_energy_hartree",
                "fourier_energy_hartree",
                "deletion_sensitivity_cm1",
                "geometry_deletion_sensitivity_angstrom",
            ]
        )
        for i, r in enumerate(records):
            writer.writerow(
                [
                    *r["phases_radian"],
                    r["point_id"],
                    r["status"],
                    r.get("energy_hartree", "") if completed[i] else "",
                    offset + predicted_cm[i] / cm_per_hartree,
                    energy_sensitivity[i],
                    geometry_sensitivity[i],
                ]
            )
    np.savez_compressed(
        out / "reconstruction.npz",
        sample_mask=good,
        grid_shape=shape,
        source_q_radian=q,
        source_energy_hartree=energies,
        source_coordinates_angstrom=aligned,
        raw_coordinates_angstrom=raw,
        reconstructed_energy_hartree=offset + predicted_cm / cm_per_hartree,
        reconstructed_coordinates_angstrom=predicted_xyz,
        masses_amu=masses,
    )
    np.savez_compressed(
        out / "outer_fold_predictions.npz",
        energy_cm1=energy_outer,
        geometry_angstrom=geometry_outer,
    )
    report["maximum_missing_energy_deletion_sensitivity_cm1"] = float(
        np.max(energy_sensitivity[~good], initial=0)
    )
    report["maximum_missing_geometry_deletion_sensitivity_angstrom"] = float(
        np.max(geometry_sensitivity[~good], initial=0)
    )
    grids = tuple(np.array(g) for g in manifest["grid_radian"])
    try:
        surface = lam_rotation_surface_from_cartesian_grid(
            grids,
            (predicted_cm * 29979.2458).reshape(shape),
            masses,
            predicted_xyz.reshape(shape + (len(masses), 3)),
            periodic=(True,) * len(shape),
            align=False,
            labels=tuple(a["name"] for a in manifest["axes"]),
            metadata={
                "producer": "converged GDV samples / Fourier reconstruction",
                "reconstruction_report": str(out / "report.json"),
                "completed_qm_points": int(good.sum()),
                "grid_convergence_verified": False,
                "symmetry_adaptation": "not_applied",
                "energy_reference_hartree": offset,
            },
        )
        write_lam_rotation_surface(out / "lock_surface.npz", surface)
        report["metric"] = {
            "status": "EXPORTED",
            "minimum_F_eigenvalue_MHz": float(np.linalg.eigvalsh(surface.F_MHz).min()),
            "maximum_abs_rho": float(np.abs(surface.rho).max()),
        }
    except ValueError as exc:
        report["metric"] = {"status": "REJECTED", "diagnostic": str(exc)}
    if args.qualify and report["metric"]["status"] == "EXPORTED":
        report["native_solver_diagnostics"] = qualify_surfaces(
            out,
            em,
            gm,
            masses,
            tuple(a["name"] for a in manifest["axes"]),
            dict(surface.metadata),
            decoder=decoder,
        )
    write_json(out / "report.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "completed_points",
                    "included_points",
                    "energy_selected",
                    "geometry_selected",
                    "metric",
                )
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--basis-policy",
        choices=("full", "all"),
        default="full",
        help="use only completed points retaining the full nominal electronic basis",
    )
    parser.add_argument(
        "--qualify",
        action="store_true",
        help="run bounded native LOCK grid and contraction diagnostics",
    )
    parser.add_argument(
        "--geometry-chart", choices=("cartesian", "corotating"), default="cartesian"
    )
    reconstruct(parser.parse_args())


if __name__ == "__main__":
    main()
