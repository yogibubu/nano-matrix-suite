#!/usr/bin/env python3
"""Measure affine PI coordinate actions using the original SMITH definitions.

The geometry-matched grid identifies signed coordinate permutations. Original
converged QM geometries determine the sub-grid offsets, without using energies
or experimental frequencies. A common coordinate-origin shift is estimated
only if the residuals support it; nothing is changed in the input data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from interpolate_lock_qm_scan import design, frequencies, sha, write_json
from run_lock_qm_scan import principal_definition
from matrix_chem import PermutationInversionGridAction
from matrix_smith import build_gic_definition_from_xyzin, evaluate_primitive_values


def audit(source, action_path, output):
    info = json.loads((source / "report.json").read_text())
    scan = Path(info["source_directory"])
    manifest = json.loads((scan / "manifest.json").read_text())
    records = json.loads((source / "source_records.json").read_text())
    with np.load(source / "reconstruction.npz") as data:
        included = np.flatnonzero(data["sample_mask"])
    action = PermutationInversionGridAction.from_dict(json.loads(action_path.read_text()))
    definition = principal_definition(
        build_gic_definition_from_xyzin(scan / "reference.xyzin", symmetrize=False, local_salc=True)
    )
    shape = tuple(manifest["grid_shape"])
    dimension = len(shape)
    if len(set(shape)) != 1:
        raise ValueError("signed-axis audit currently requires equal scan sizes")
    n = shape[0]
    indices = np.array(list(np.ndindex(shape)))
    matrices = []
    offsets = []
    spreads = []
    rows = []
    for g, op in enumerate(action.contract.operations):
        mapped = indices[action.targets[g]]
        b = mapped[0]
        a = np.zeros((dimension, dimension), int)
        for mu in range(dimension):
            one = np.zeros(dimension, int)
            one[mu] = 1
            delta = mapped[np.ravel_multi_index(tuple(one), shape)] - b
            a[:, mu] = (delta + n // 2) % n - n // 2
        if not np.array_equal(np.abs(a).sum(axis=0), np.ones(dimension, int)) or not np.array_equal(
            np.abs(a).sum(axis=1), np.ones(dimension, int)
        ):
            raise ValueError("matched PI action is not a signed axis permutation")
        if not np.array_equal((indices @ a.T + b) % n, mapped):
            raise ValueError("matched PI action is not affine on this grid")
        corrections = []
        for index in included:
            target = records[int(action.targets[g, index])]
            refs = target["primitive_references_radian"]
            xyz = op.apply(np.array(records[index]["coordinates_angstrom"]))
            values = evaluate_primitive_values(
                definition, primitive_ids=tuple(refs), coordinates_angstrom=xyz
            )
            corrections.append(
                [
                    sum(
                        c * np.arctan2(np.sin(values[p] - refs[p]), np.cos(values[p] - refs[p]))
                        for p, c in axis["components"]
                    )
                    / axis["coordinate_scale"]
                    for axis in manifest["axes"]
                ]
            )
        corrections = np.array(corrections)
        mean = corrections.mean(axis=0)
        matrices.append(a)
        offsets.append(mean)
        spreads.append(float(np.max(np.abs(corrections - mean))))
        rows.append(
            {
                "operation": g,
                "linear": a.tolist(),
                "grid_translation_radian": (b * 2 * np.pi / n).tolist(),
                "mean_subgrid_correction_radian": mean.tolist(),
                "maximum_spread_radian": spreads[-1],
            }
        )
    matrix = np.vstack([np.eye(dimension) - a for a in matrices])
    shift, _, rank, _ = np.linalg.lstsq(matrix, np.array(offsets).ravel(), rcond=None)
    residual = matrix @ shift - np.array(offsets).ravel()
    result = {
        "schema": "matrix.lock.affine_pi_coordinate_audit.v1",
        "source": str(source),
        "action_sha256": sha(action_path),
        "producer_sha256": sha(Path(__file__)),
        "qm_samples": len(included),
        "group_order": action.contract.order,
        "operations": rows,
        "origin_shift_radian": shift.tolist(),
        "origin_rank": int(rank),
        "maximum_affine_fit_residual_radian": float(np.max(np.abs(residual))),
        "maximum_sample_spread_radian": max(spreads),
        "coordinate_convention": "q_original = q_centered + origin_shift",
        "energies_or_experiment_used_for_coordinate_origin": False,
        "original_data_modified": False,
    }
    result["invariant_potential_diagnostic"] = fit_invariant_potential(source, rows, shift)
    write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "operations"}, indent=2))


def fit_invariant_potential(source, actions, shift):
    """Fit a physically constrained scalar model, preserving all QM observations.

    Symmetry and the angular-origin shift are supplied exclusively by the
    geometry audit. This diagnostic does not replace the unconstrained surface
    or assert that its kinetic tensors obey the same exact symmetry.
    """
    with np.load(source / "reconstruction.npz") as data:
        q = data["source_q_radian"]
        energy = data["source_energy_hartree"]
        shape = tuple(data["grid_shape"])
    info = json.loads((source / "report.json").read_text())
    y = (energy - info["energy_reference_hartree"]) * 6.5796839204999e9 / 29979.2458
    centered = q - shift
    grid = np.array(list(np.ndindex(shape))) * 2 * np.pi / np.array(shape)

    def project(positions, modes):
        return sum(
            design(
                positions @ np.array(a["linear"]).T + np.array(a["grid_translation_radian"]), modes
            )
            for a in actions
        ) / len(actions)

    candidates = []
    for order in range(1, min(shape) // 2 + 1):
        modes = frequencies(tuple((n - 1) // 2 for n in shape), "tensor", order)
        projected_grid = project(grid, modes)
        _, s, vt = np.linalg.svd(projected_grid, full_matrices=False)
        rank = int(np.sum(s > s[0] * 1e-10))
        transform = vt[:rank].T
        x = project(centered, modes) @ transform
        u, sfit, vtfit = np.linalg.svd(x, full_matrices=False)
        if sfit[-1] < sfit[0] * 1e-10 or rank >= len(q) - 1:
            continue
        coefficients = (vtfit.T / sfit) @ u.T @ y
        residual = y - x @ coefficients
        leverage = np.sum(u * u, axis=1)
        if np.max(leverage) > 1 - 1e-9:
            continue
        loo = residual / (1 - leverage)
        candidates.append(
            (
                {
                    "maximum_harmonic": order,
                    "independent_coefficients": rank,
                    "training_rms_cm1": float(np.sqrt(np.mean(residual**2))),
                    "loo_rms_cm1": float(np.sqrt(np.mean(loo**2))),
                    "loo_maximum_cm1": float(np.max(np.abs(loo))),
                    "condition_number": float(sfit[0] / sfit[-1]),
                },
                modes,
                transform,
                coefficients,
                x,
            )
        )
    if not candidates:
        raise ValueError("no identifiable group-invariant scalar Fourier model")
    candidates.sort(key=lambda c: (c[0]["loo_rms_cm1"], c[0]["maximum_harmonic"]))
    best = candidates[0]
    nested = []
    for omitted in range(len(q)):
        keep = np.arange(len(q)) != omitted
        fold = []
        for row, modes, transform, _, x in candidates:
            u, s, vt = np.linalg.svd(x[keep], full_matrices=False)
            if s[-1] < s[0] * 1e-10:
                continue
            coefficient = (vt.T / s) @ u.T @ y[keep]
            leverage = np.sum(u * u, axis=1)
            if np.max(leverage) > 1 - 1e-9:
                continue
            loo = (y[keep] - x[keep] @ coefficient) / (1 - leverage)
            fold.append((float(np.mean(loo**2)), float(y[omitted] - x[omitted] @ coefficient)))
        if not fold:
            raise ValueError("invariant model loses identifiability in nested validation")
        nested.append(min(fold, key=lambda item: item[0])[1])
    row, modes, transform, coefficient, x = best
    # Express the selected invariant model in the original q coordinate for
    # downstream readers; no resampling or modification of observations.
    values = project(grid - shift, modes) @ transform @ coefficient
    original_coefficients = np.linalg.lstsq(design(grid, modes), values, rcond=None)[0]
    validation_q = np.linspace(0, 2 * np.pi, 67, endpoint=False)[:, None]
    validation_q = np.mod(validation_q * np.arange(1, len(shape) + 1)[None, :], 2 * np.pi)
    base = project(validation_q, modes) @ transform @ coefficient
    invariance = max(
        float(
            np.max(
                np.abs(
                    project(
                        validation_q @ np.array(a["linear"]).T
                        + np.array(a["grid_translation_radian"]),
                        modes,
                    )
                    @ transform
                    @ coefficient
                    - base
                )
            )
        )
        for a in actions
    )
    return {
        "scope": "group-invariant potential model only; no kinetic symmetrization and no experimental fit",
        "selected": row,
        "candidates": [c[0] for c in candidates],
        "nested_loo_rms_cm1": float(np.sqrt(np.mean(np.array(nested) ** 2))),
        "nested_loo_maximum_cm1": float(np.max(np.abs(nested))),
        "scalar_invariance_error_cm1": invariance,
        "energy_fourier_original_origin": {
            "modes": modes.tolist(),
            "coefficients": original_coefficients.tolist(),
        },
        "observations_modified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.source.resolve(), args.action.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
