"""Compare molecule-specific and pooled ZAFF residual parameters on LCB26."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from matrix_architect.gfn2_residual import (
    _smith_b,
    _smith_second_derivatives,
)
from matrix_smith import evaluate_primitive_values, read_gic_definition_from_xyzin


ROOT = Path(__file__).resolve().parents[2]
FIT_DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
OUTPUT = ROOT / "docs/reports/gfn2_zaff_atom_type_transferability_20261004.json"
GEOMETRY_ROOT = ROOT / "benchmarks/xtb_hessian_transferability/artifacts"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _classify_order(value: float) -> str:
    if value < 1.3:
        return "single"
    if value < 2.3:
        return "multiple"
    return "triple"


def _primitive_type(primitive, symbols, bond_orders) -> str:
    atoms = tuple(int(index) - 1 for index in primitive.atoms)
    family = primitive.family
    if family == "STRETCH":
        left, right = atoms
        pair = "-".join(sorted((symbols[left], symbols[right])))
        order = _classify_order(bond_orders.get(tuple(sorted((left, right))), 1.0))
        return f"STRETCH:{pair}:{order}"
    if family == "BEND":
        left, center, right = atoms
        ends = "-".join(sorted((symbols[left], symbols[right])))
        orders = "-".join(sorted((
            _classify_order(bond_orders.get(tuple(sorted((left, center))), 1.0)),
            _classify_order(bond_orders.get(tuple(sorted((center, right))), 1.0)),
        )))
        return f"BEND:{symbols[center]}:{ends}:{orders}"
    return f"{family}:" + "-".join(sorted(symbols[index] for index in atoms))


def _element_parameter_type(primitive, symbols) -> str:
    atoms = tuple(int(index) - 1 for index in primitive.atoms)
    if primitive.family == "STRETCH":
        return "STRETCH:" + ":".join(sorted(symbols[index] for index in atoms))
    if primitive.family == "BEND":
        return f"BEND:{symbols[atoms[1]]}"
    return f"{primitive.family}:" + ":".join(sorted(symbols[index] for index in atoms))


def _element_order_features(primitive, symbols, bond_orders, atomic_synthons=None) -> tuple[str, tuple[float, ...]] | None:
    """Continuous local type from elements, Pauling order, and endpoint synthons."""
    elements = ("H", "C", "N", "O")
    atoms = tuple(int(index) - 1 for index in primitive.atoms)
    elemental = np.zeros(len(elements))
    if primitive.family == "STRETCH":
        left, right = atoms
        elemental[elements.index(symbols[left])] += 1.0
        elemental[elements.index(symbols[right])] += 1.0
        order = bond_orders.get(tuple(sorted((left, right))))
        family = "STRETCH"
        order_spread = 0.0
    elif primitive.family == "BEND":
        left, center, right = atoms
        elemental[elements.index(symbols[center])] = 1.0
        left_order = bond_orders.get(tuple(sorted((left, center))))
        right_order = bond_orders.get(tuple(sorted((center, right))) )
        if left_order is None or right_order is None:
            return None
        order = 0.5 * (left_order + right_order)
        order_spread = abs(float(left_order) - float(right_order))
        family = "BEND"
    else:
        return None
    if order is None:
        return None
    order_delta = float(order) - 1.0
    synthon_names = ("charge", "covalency", "delocalization", "strain", "sigma_index", "pi_index")
    def synthon(atom):
        if atomic_synthons is None:
            return np.zeros(len(synthon_names))
        return np.asarray([float(atomic_synthons[atom][name]) for name in synthon_names])
    if family == "STRETCH":
        synthon_pair = np.asarray([synthon(left), synthon(right)])
        synthon_mean = np.mean(synthon_pair, axis=0)
        synthon_difference = np.abs(synthon_pair[0] - synthon_pair[1])
        row = np.concatenate((
            elemental, elemental * order_delta, synthon_mean,
            synthon_difference, synthon_mean * order_delta,
        ))
    else:
        center_synthon = synthon(center)
        neighbor_synthon = np.asarray([synthon(left), synthon(right)])
        neighbor_mean = np.mean(neighbor_synthon, axis=0)
        neighbor_difference = np.abs(neighbor_synthon[0] - neighbor_synthon[1])
        left_delta = float(left_order) - 1.0
        right_delta = float(right_order) - 1.0
        order_mean_delta = 0.5 * (left_delta + right_delta)
        # Invariant under exchanging the angle endpoints, while preserving
        # which endpoint synthon belongs to which adjacent bond order.
        paired_order_mean = 0.5 * (
            neighbor_synthon[0] * left_delta + neighbor_synthon[1] * right_delta
        )
        paired_order_contrast = 0.5 * (
            neighbor_synthon[0] - neighbor_synthon[1]
        ) * (left_delta - right_delta)
        row = np.concatenate((
            elemental, elemental * order_mean_delta, center_synthon,
            neighbor_mean, neighbor_difference, [order_spread],
            center_synthon * order_mean_delta, paired_order_mean,
            np.abs(paired_order_contrast),
        ))
    return family, tuple(float(value) for value in row)


def _read_case(case: dict, temp_root: Path) -> dict:
    identifier = case["id"].split(":")[-1]
    source = GEOMETRY_ROOT / identifier / "optimized.xyzin"
    lines = source.read_text().splitlines()
    atom_count = int(lines[0].strip())
    if atom_count != len(case["symbols"]):
        raise ValueError(f"atom count mismatch for {identifier}")
    for index, (symbol, xyz) in enumerate(zip(case["symbols"], case["coordinates_angstrom"], strict=True)):
        fields = lines[index + 2].split()
        if fields[0] != symbol:
            raise ValueError(f"atom order mismatch for {identifier} at atom {index + 1}")
        lines[index + 2] = symbol + " " + " ".join(f"{float(value):.15f}" for value in xyz)
    geometry_path = temp_root / f"{identifier}.xyzin"
    geometry_path.write_text("\n".join(lines) + "\n")
    definition = read_gic_definition_from_xyzin(geometry_path)
    coordinates = np.asarray(case["coordinates_angstrom"], dtype=float)
    b, labels = _smith_b(definition, coordinates)
    second = _smith_second_derivatives(definition, coordinates)
    qm_hessian = np.asarray(case["reference_hessian_hartree_per_bohr2"], dtype=float)
    gfn2_hessian = np.asarray(case["gfn2_hessian_hartree_per_bohr2"], dtype=float)
    gfn2_gradient = np.asarray(case["gfn2_gradient_hartree_per_bohr"], dtype=float).reshape(-1)
    target_gradient = -gfn2_gradient
    target_hessian = 0.5 * ((qm_hessian - gfn2_hessian) + (qm_hessian - gfn2_hessian).T)
    # Fit molecule-specific primitive linear terms and diagonal curvatures
    # directly in Cartesian space. Inverting the redundant primitive chart
    # amplifies near-null directions into unphysical constants.
    ncart = target_gradient.size
    nprimitive = b.shape[0]
    gradient_design = np.zeros((ncart, 2 * nprimitive))
    gradient_design[:, :nprimitive] = b.T
    second_design = np.zeros((ncart * ncart, 2 * nprimitive))
    second_design[:, :nprimitive] = second.transpose(1, 2, 0).reshape(ncart * ncart, nprimitive)
    second_design[:, nprimitive:] = np.einsum("pi,pj->ijp", b, b).reshape(ncart * ncart, nprimitive)
    gradient_norm = max(float(np.linalg.norm(target_gradient)), 1.0e-10)
    hessian_norm = max(float(np.linalg.norm(target_hessian)), 1.0e-10)
    design = np.vstack((gradient_design / gradient_norm, second_design / hessian_norm))
    rhs = np.concatenate((target_gradient / gradient_norm, target_hessian.reshape(-1) / hessian_norm))
    column_norms = np.linalg.norm(design, axis=0)
    column_norms[column_norms < 1.0e-14] = 1.0
    scaled_solution = np.linalg.lstsq(design / column_norms, rhs, rcond=1.0e-10)[0]
    solution = scaled_solution / column_norms
    primitive_gradient = solution[:nprimitive]
    diagonal_curvature = solution[nprimitive:]
    primitive_hessian = np.diag(diagonal_curvature)
    # Retain the unrestricted molecule-specific primitive projection too; it
    # supplies a full-curvature reference for pooling local cross terms.
    projected_gradient = np.linalg.pinv(b.T, rcond=1.0e-10) @ target_gradient
    geometric_curvature = np.einsum("p,pij->ij", projected_gradient, second)
    inverse_b = np.linalg.pinv(b, rcond=1.0e-10)
    full_primitive_hessian = inverse_b.T @ (target_hessian - geometric_curvature) @ inverse_b
    full_primitive_hessian = 0.5 * (full_primitive_hessian + full_primitive_hessian.T)
    values = evaluate_primitive_values(
        definition, primitive_ids=labels, coordinates_angstrom=coordinates,
    )
    q = np.asarray([values[label] for label in labels], dtype=float)
    bond_orders = {
        tuple(sorted(map(int, bond["atoms_zero_based"]))) : float(bond["pauling_order"])
        for bond in case["bonds"]
    }
    types = [_primitive_type(p, case["symbols"], bond_orders) for p in definition.primitives]
    element_types = [_element_parameter_type(p, case["symbols"]) for p in definition.primitives]
    order_features = [_element_order_features(
        p, case["symbols"], bond_orders, case.get("atomic_synthons")
    ) for p in definition.primitives]
    q0 = np.full(len(labels), np.nan)
    stable = np.abs(diagonal_curvature) > 1.0e-8
    q0[stable] = q[stable] - primitive_gradient[stable] / diagonal_curvature[stable]
    return {
        "id": identifier,
        "split": case["split"],
        "symbols": tuple(case["symbols"]),
        "coordinates": coordinates,
        "B": b,
        "second": second,
        "labels": labels,
        "primitive_atoms": [tuple(int(value) - 1 for value in primitive.atoms) for primitive in definition.primitives],
        "primitive_types": types,
        "element_types": element_types,
        "order_features": order_features,
        "q": q,
        "p": primitive_gradient,
        "K": primitive_hessian,
        "full_p": projected_gradient,
        "full_K": full_primitive_hessian,
        "q0": q0,
        "target_g": target_gradient,
        "target_H": target_hessian,
        "qm_H": qm_hessian,
        "gfn2_H": gfn2_hessian,
        "gfn2_g": gfn2_gradient,
        "source_record_sha256": case["source_sha256"],
        "geometry_source": str(source.relative_to(ROOT)),
        "geometry_source_sha256": _sha256(source),
    }


def _means(cases: list[dict], *, type_key: str) -> dict[str, tuple[float, float]]:
    samples: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for case in cases:
        keys = case[type_key]
        for index, key in enumerate(keys):
            k = float(case["K"][index, index])
            q0 = float(case["q0"][index])
            if np.isfinite(k) and np.isfinite(q0):
                samples.setdefault(key, {}).setdefault(case["id"], []).append((k, q0))
    result = {}
    for key, by_molecule in samples.items():
        molecule_means = [
            (float(np.mean([x[0] for x in values])), float(np.mean([x[1] for x in values])))
            for values in by_molecule.values()
        ]
        result[key] = (
            float(np.mean([x[0] for x in molecule_means])),
            float(np.mean([x[1] for x in molecule_means])),
        )
    return result


def _element_combinations(cases: list[dict]) -> dict[str, tuple[float, float]]:
    """Fit additive element parameters for stiffness and equilibrium coordinate."""
    samples = []
    elements = ("H", "C", "N", "O")
    for case in cases:
        symbols = case["symbols"]
        # Definitions are read a second time only to expose primitive endpoints.
        source = GEOMETRY_ROOT / case["id"] / "optimized.xyzin"
        definition = read_gic_definition_from_xyzin(source)
        for index, primitive in enumerate(definition.primitives):
            k = float(case["K"][index, index])
            q0 = float(case["q0"][index])
            if not np.isfinite(k) or not np.isfinite(q0):
                continue
            atoms = tuple(int(atom) - 1 for atom in primitive.atoms)
            row = np.zeros(len(elements))
            if primitive.family == "STRETCH":
                row[elements.index(symbols[atoms[0]])] += 1.0
                row[elements.index(symbols[atoms[1]])] += 1.0
            elif primitive.family == "BEND":
                row[elements.index(symbols[atoms[1]])] = 1.0
            else:
                continue
            samples.append((case["id"], row, k, q0))
    counts: dict[str, int] = {}
    for case_id, *_ in samples:
        counts[case_id] = counts.get(case_id, 0) + 1
    rows = np.asarray([row for _, row, _, _ in samples])
    weights = np.asarray([1.0 / np.sqrt(counts[case_id]) for case_id, *_ in samples])
    values_k = np.asarray([k for _, _, k, _ in samples])
    values_q = np.asarray([q0 for _, _, _, q0 in samples])
    k_par = np.linalg.lstsq(rows * weights[:, None], values_k * weights, rcond=1.0e-10)[0]
    q_par = np.linalg.lstsq(rows * weights[:, None], values_q * weights, rcond=1.0e-10)[0]
    result = {}
    for i, element in enumerate(elements):
        result[element] = (float(k_par[i]), float(q_par[i]))
    result["_elements"] = elements
    return result


def _fit_element_order(cases: list[dict], ridge: float = 0.03, ridge_q0: float | None = None) -> dict[str, list[float]]:
    """Fit smooth synthon/bond-order parameters with ridge shrinkage."""
    result = {}
    if ridge_q0 is None:
        ridge_q0 = ridge
    for family in ("STRETCH", "BEND"):
        rows, values_k, values_q0, molecule_ids = [], [], [], []
        for case in cases:
            for index, descriptor in enumerate(case["order_features"]):
                if descriptor is None or descriptor[0] != family:
                    continue
                k = float(case["K"][index, index])
                q0 = float(case["q0"][index])
                if not np.isfinite(k) or not np.isfinite(q0):
                    continue
                rows.append(descriptor[1])
                values_k.append(k)
                values_q0.append(q0)
                molecule_ids.append(case["id"])
        per_molecule_count: dict[str, int] = {}
        for molecule_id in molecule_ids:
            per_molecule_count[molecule_id] = per_molecule_count.get(molecule_id, 0) + 1
        weights = np.asarray([1.0 / np.sqrt(per_molecule_count[item]) for item in molecule_ids])
        design = np.asarray(rows) * weights[:, None]
        scales = np.sqrt(np.sum(design * design, axis=0))
        scales[scales < 1.0e-14] = 1.0
        scaled = design / scales
        penalty = np.ones(scaled.shape[1])
        penalty[:4] = 0.0
        def solve(values, regularization):
            augmented = np.vstack((scaled, np.diag(np.sqrt(regularization * penalty))))
            rhs = np.concatenate((np.asarray(values) * weights, np.zeros(scaled.shape[1])))
            return np.linalg.lstsq(augmented, rhs, rcond=1.0e-10)[0] / scales
        k_fit = solve(values_k, ridge)
        q0_fit = solve(values_q0, ridge_q0)
        result[family] = {
            "features": ([
                "endpoint_element_counts_H_C_N_O", "endpoint_element_counts_times_BO_minus_1",
                "endpoint_synthon_mean_charge_covalency_delocalization_strain_sigma_pi",
                "endpoint_synthon_absolute_difference_charge_covalency_delocalization_strain_sigma_pi",
                "endpoint_synthon_mean_times_BO_minus_1",
            ] if family == "STRETCH" else [
                "central_element_one_hot_H_C_N_O", "central_element_times_mean_adjacent_BO_minus_1",
                "central_atom_synthon_charge_covalency_delocalization_strain_sigma_pi",
                "endpoint_synthon_mean_charge_covalency_delocalization_strain_sigma_pi",
                "endpoint_synthon_absolute_difference_charge_covalency_delocalization_strain_sigma_pi",
                "absolute_difference_between_the_two_adjacent_bond_orders",
                "central_synthon_times_mean_adjacent_BO_minus_1",
                "endpoint_synthons_paired_with_their_own_adjacent_BO_minus_1",
                "endpoint_synthon_and_BO_contrast_invariant_to_endpoint_exchange",
            ]),
            "force_constant_coefficients": [float(value) for value in k_fit],
            "equilibrium_coordinate_coefficients": [float(value) for value in q0_fit],
            "parameter_count": int(len(k_fit) + len(q0_fit)),
            "training_observation_count": len(rows),
            "training_molecule_count": len(set(molecule_ids)),
            "ridge_strength": ridge,
            "equilibrium_coordinate_ridge_strength": ridge_q0,
        }
    return result


def _element_order_errors(case: dict, parameters: dict[str, list[float]]) -> dict:
    count = len(case["labels"])
    k = np.zeros(count)
    q0 = np.zeros(count)
    unknown = []
    for index, descriptor in enumerate(case["order_features"]):
        if descriptor is None or descriptor[0] not in parameters:
            unknown.append(case["primitive_types"][index])
            continue
        row = np.asarray(descriptor[1], dtype=float)
        fit = parameters[descriptor[0]]
        k[index] = float(row @ np.asarray(fit["force_constant_coefficients"]))
        q0[index] = float(row @ np.asarray(fit["equilibrium_coordinate_coefficients"]))
    p = k * (case["q"] - q0)
    predicted_g = case["B"].T @ p
    predicted_h = case["B"].T @ np.diag(k) @ case["B"] + np.einsum("p,pij->ij", p, case["second"])
    delta_g = predicted_g - case["target_g"]
    delta_h = predicted_h - case["target_H"]
    return {
        "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(delta_g**2))),
        "gradient_max_hartree_per_bohr": float(np.max(np.abs(delta_g))),
        "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean(delta_h**2))),
        "hessian_relative_frobenius_error": float(np.linalg.norm(delta_h) / max(np.linalg.norm(case["target_H"]), 1.0e-12)),
        "hessian_target_rms_hartree_per_bohr2": float(np.sqrt(np.mean(case["target_H"]**2))),
        "unmodeled_primitive_count": len(unknown),
        "unmodeled_primitive_types": sorted(set(unknown)),
    }


def _select_synthon_ridge(train: list[dict]) -> tuple[float, float, list[dict]]:
    """Select separate curvature and equilibrium shrinkage by training-only LOO."""
    candidates = []
    grid = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    for ridge_k in grid:
        for ridge_q0 in grid:
            rows = []
            for case in train:
                fit_cases = [other for other in train if other["id"] != case["id"]]
                rows.append({"id": case["id"], **_element_order_errors(
                    case, _fit_element_order(fit_cases, ridge_k, ridge_q0)
                )})
            summary = _summarize(rows)
            candidates.append({
                "force_constant_ridge": ridge_k,
                "equilibrium_coordinate_ridge": ridge_q0,
                "mean_hessian_relative_frobenius_error": summary["mean_hessian_relative_frobenius_error"],
                "mean_gradient_rms_hartree_per_bohr": summary["mean_gradient_rms_hartree_per_bohr"],
            })
    selected = min(candidates, key=lambda row: row["mean_hessian_relative_frobenius_error"])
    return float(selected["force_constant_ridge"]), float(selected["equilibrium_coordinate_ridge"]), candidates


def _fit_synthon_kernel(cases: list[dict], *, ridge: float, length_scale: float) -> dict:
    """Kernel interpolation between molecule-fitted local parameter prototypes."""
    model = {}
    for family in ("STRETCH", "BEND"):
        rows, ks, q0s, ids = [], [], [], []
        for case in cases:
            for index, descriptor in enumerate(case["order_features"]):
                if descriptor is None or descriptor[0] != family:
                    continue
                k, q0 = float(case["K"][index, index]), float(case["q0"][index])
                if np.isfinite(k) and np.isfinite(q0):
                    rows.append(descriptor[1]); ks.append(k); q0s.append(q0); ids.append(case["id"])
        X = np.asarray(rows, dtype=float)
        y = np.column_stack((ks, q0s))
        counts = {identifier: ids.count(identifier) for identifier in set(ids)}
        weights = np.asarray([1.0 / counts[identifier] for identifier in ids])
        mean = np.average(X, axis=0, weights=weights)
        scale = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=weights))
        scale[scale < 1.0e-8] = 1.0
        Z = (X - mean) / scale
        ymean = np.average(y, axis=0, weights=weights)
        yscale = np.sqrt(np.average((y - ymean) ** 2, axis=0, weights=weights))
        yscale[yscale < 1.0e-10] = 1.0
        yc = (y - ymean) / yscale
        distances = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2) / Z.shape[1]
        kernel = np.exp(-0.5 * distances / (length_scale**2))
        sw = np.sqrt(weights)
        system = sw[:, None] * kernel * sw[None, :] + ridge * np.eye(len(X))
        alpha = sw[:, None] * np.linalg.solve(system, sw[:, None] * yc)
        model[family] = {"X": X, "mean": mean, "scale": scale, "ymean": ymean, "yscale": yscale,
                         "alpha": alpha, "weights": weights,
                         "ridge": ridge, "length_scale": length_scale}
    return model


def _synthon_kernel_errors(case: dict, models: dict) -> dict:
    count = len(case["labels"])
    k = np.zeros(count); q0 = np.zeros(count)
    for index, descriptor in enumerate(case["order_features"]):
        if descriptor is None or descriptor[0] not in models:
            continue
        model = models[descriptor[0]]
        z = (np.asarray(descriptor[1]) - model["mean"]) / model["scale"]
        train_z = (model["X"] - model["mean"]) / model["scale"]
        dist2 = np.mean((train_z - z) ** 2, axis=1)
        kernel = np.exp(-0.5 * dist2 / model["length_scale"]**2)
        prediction = model["ymean"] + model["yscale"] * (kernel @ model["alpha"])
        k[index], q0[index] = prediction
    p = k * (case["q"] - q0)
    predicted_g = case["B"].T @ p
    predicted_h = case["B"].T @ np.diag(k) @ case["B"] + np.einsum("p,pij->ij", p, case["second"])
    delta_g, delta_h = predicted_g - case["target_g"], predicted_h - case["target_H"]
    return {
        "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(delta_g**2))),
        "gradient_max_hartree_per_bohr": float(np.max(np.abs(delta_g))),
        "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean(delta_h**2))),
        "hessian_relative_frobenius_error": float(np.linalg.norm(delta_h) / max(np.linalg.norm(case["target_H"]), 1.0e-12)),
        "hessian_target_rms_hartree_per_bohr2": float(np.sqrt(np.mean(case["target_H"]**2))),
    }


def _model_errors(case: dict, params: dict[str, tuple[float, float]], *, mode: str) -> dict:
    count = len(case["labels"])
    k = np.zeros(count)
    p = np.zeros(count)
    unknown: list[str] = []
    for i in range(count):
        if mode == "primitive_type":
            key = case["primitive_types"][i]
            item = params.get(key)
            if item is None:
                unknown.append(key)
                continue
            k[i], q0 = item
        elif mode == "element_type":
            key = case["element_types"][i]
            item = params.get(key)
            if item is None:
                unknown.append(key)
                continue
            k[i], q0 = item
        elif mode == "element_additive":
            key = case["element_types"][i]
            if key.startswith("STRETCH:"):
                pair = key.removeprefix("STRETCH:").split(":")
                k[i] = sum(params[element][0] for element in pair)
                q0 = sum(params[element][1] for element in pair)
            elif key.startswith("BEND:"):
                element = key.split(":")[1]
                k[i], q0 = params[element]
            else:
                unknown.append(key)
                continue
        else:
            raise ValueError(mode)
        p[i] = k[i] * (case["q"][i] - q0)
    h_primitive = np.diag(k)
    predicted_g = case["B"].T @ p
    predicted_h = case["B"].T @ h_primitive @ case["B"] + np.einsum("p,pij->ij", p, case["second"])
    delta_g = predicted_g - case["target_g"]
    delta_h = predicted_h - case["target_H"]
    return {
        "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(delta_g**2))),
        "gradient_max_hartree_per_bohr": float(np.max(np.abs(delta_g))),
        "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean(delta_h**2))),
        "hessian_relative_frobenius_error": float(np.linalg.norm(delta_h) / max(np.linalg.norm(case["target_H"]), 1.0e-12)),
        "hessian_target_rms_hartree_per_bohr2": float(np.sqrt(np.mean(case["target_H"]**2))),
        "unknown_primitive_type_count": len(unknown),
        "unknown_primitive_types": sorted(set(unknown)),
    }


def _training_mean_params(cases: list[dict], key: str) -> dict[str, tuple[float, float]]:
    return _means(cases, type_key=key)


def _loo_cases(cases: list[dict], key: str, mode: str) -> list[dict]:
    reports = []
    for case in cases:
        train = [other for other in cases if other["id"] != case["id"]]
        if mode == "element_additive":
            params = _element_combinations(train)
        else:
            params = _training_mean_params(train, key)
        reports.append({"id": case["id"], **_model_errors(case, params, mode=mode)})
    return reports


def _summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0}
    keys = (
        "gradient_rms_hartree_per_bohr", "gradient_max_hartree_per_bohr",
        "hessian_rms_hartree_per_bohr2", "hessian_relative_frobenius_error",
        "hessian_target_rms_hartree_per_bohr2",
    )
    return {"count": len(rows), **{
        f"mean_{key}": float(np.mean([row[key] for row in rows])) for key in keys
    }, **{
        f"median_{key}": float(np.median([row[key] for row in rows])) for key in keys
    }}


def main() -> None:
    payload = json.loads(FIT_DATA.read_text())
    candidates = [case for case in payload["cases"] if "reference_hessian_hartree_per_bohr2" in case]
    with tempfile.TemporaryDirectory(prefix="matrix-gfn2-zaff-transfer-") as temp:
        molecular = [_read_case(case, Path(temp)) for case in candidates]
    train = [case for case in molecular if case["split"] == "train"]
    validation = [case for case in molecular if case["split"] == "validation"]
    external = [case for case in molecular if case["split"] == "external_validation"]

    primitive_means = _training_mean_params(train, "primitive_types")
    elementtype_means = _training_mean_params(train, "element_types")
    element_means = _element_combinations(train)
    selected_k_ridge, selected_q0_ridge, ridge_candidates = _select_synthon_ridge(train)
    element_order_parameters = _fit_element_order(train, selected_k_ridge, selected_q0_ridge)
    kernel_grid = []
    for length_scale in (0.5, 1.0, 2.0, 4.0):
        for ridge in (0.01, 0.1, 1.0, 10.0):
            rows = []
            for case in train:
                fit_cases = [other for other in train if other["id"] != case["id"]]
                rows.append({"id": case["id"], **_synthon_kernel_errors(
                    case, _fit_synthon_kernel(fit_cases, ridge=ridge, length_scale=length_scale)
                )})
            kernel_grid.append({
                "length_scale": length_scale, "ridge": ridge,
                "mean_hessian_relative_frobenius_error": _summarize(rows)["mean_hessian_relative_frobenius_error"],
                "mean_gradient_rms_hartree_per_bohr": _summarize(rows)["mean_gradient_rms_hartree_per_bohr"],
            })
    selected_kernel = min(kernel_grid, key=lambda row: row["mean_hessian_relative_frobenius_error"])

    def assess(split_cases: list[dict], *, validation_mode: bool) -> dict:
        keymode = "leave_one_molecule_out" if validation_mode else "fixed_training_fit"
        results = {}
        for label, params, mode in (
            ("local_primitive_type", primitive_means, "primitive_type"),
            ("bond_or_angle_element_type", elementtype_means, "element_type"),
            ("element_additive_combination", element_means, "element_additive"),
        ):
            rows = []
            for case in split_cases:
                effective_params = params
                if validation_mode:
                    if mode == "element_additive":
                        effective_params = _element_combinations([c for c in train if c["id"] != case["id"]])
                    else:
                        tkey = "primitive_types" if mode == "primitive_type" else "element_types"
                        effective_params = _training_mean_params([c for c in train if c["id"] != case["id"]], tkey)
                rows.append({"id": case["id"], **_model_errors(case, effective_params, mode=mode)})
            results[label] = {"validation_policy": keymode, "summary": _summarize(rows), "cases": rows}
        order_rows = []
        for case in split_cases:
            order_training = [other for other in train if other["id"] != case["id"]] if validation_mode else train
            order_rows.append({"id": case["id"], **_element_order_errors(
                case, _fit_element_order(order_training, selected_k_ridge, selected_q0_ridge)
            )})
        results["synthon_bond_order_interpolation"] = {
            "validation_policy": keymode,
            "parameter_count": sum(item["parameter_count"] for item in element_order_parameters.values()),
            "summary": _summarize(order_rows),
            "cases": order_rows,
        }
        kernel_rows = []
        for case in split_cases:
            kernel_training = [other for other in train if other["id"] != case["id"]] if validation_mode else train
            kernel_rows.append({"id": case["id"], **_synthon_kernel_errors(
                case, _fit_synthon_kernel(
                    kernel_training, ridge=selected_kernel["ridge"],
                    length_scale=selected_kernel["length_scale"],
                )
            )})
        results["synthon_prototype_kernel_interpolation"] = {
            "validation_policy": keymode,
            "selected_kernel": {"length_scale": selected_kernel["length_scale"], "ridge": selected_kernel["ridge"]},
            "summary": _summarize(kernel_rows), "cases": kernel_rows,
        }
        return results

    def type_table(type_key: str) -> dict:
        table: dict[str, list[dict]] = {}
        for case in molecular:
            for i, key in enumerate(case[type_key]):
                k = float(case["K"][i, i]); q0 = float(case["q0"][i])
                if np.isfinite(k) and np.isfinite(q0):
                    table.setdefault(key, []).append({"id": case["id"], "split": case["split"], "k": k, "q0": q0})
        output = {}
        for key, samples in sorted(table.items()):
            by_molecule: dict[str, list[dict]] = {}
            for sample in samples:
                by_molecule.setdefault(sample["id"], []).append(sample)
            molecule_means = [
                (float(np.mean([x["k"] for x in values])), float(np.mean([x["q0"] for x in values])))
                for values in by_molecule.values()
            ]
            ks, q0s = np.asarray(molecule_means).T
            output[key] = {
                "primitive_count": len(samples), "molecule_count": len(molecule_means),
                "molecules": sorted(by_molecule),
                "k_mean_hartree_per_bohr2": float(np.mean(ks)),
                "k_sd_between_molecules_hartree_per_bohr2": float(np.std(ks, ddof=1)) if len(ks) > 1 else 0.0,
                "q0_mean_native_units": float(np.mean(q0s)),
                "q0_sd_between_molecules_native_units": float(np.std(q0s, ddof=1)) if len(q0s) > 1 else 0.0,
            }
        return output

    local_fits = []
    full_projection = []
    for case in molecular:
        predicted_g = case["B"].T @ case["p"]
        predicted_h = case["B"].T @ case["K"] @ case["B"] + np.einsum("p,pij->ij", case["p"], case["second"])
        local_fits.append({
            "id": case["id"],
            "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean((predicted_g-case["target_g"])**2))),
            "gradient_max_hartree_per_bohr": float(np.max(np.abs(predicted_g-case["target_g"]))),
            "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean((predicted_h-case["target_H"])**2))),
            "hessian_relative_frobenius_error": float(np.linalg.norm(predicted_h-case["target_H"]) / max(np.linalg.norm(case["target_H"]), 1.0e-12)),
            "hessian_target_rms_hartree_per_bohr2": float(np.sqrt(np.mean(case["target_H"]**2))),
        })
        projected_g = case["B"].T @ case["full_p"]
        projected_h = case["B"].T @ case["full_K"] @ case["B"] + np.einsum("p,pij->ij", case["full_p"], case["second"])
        full_projection.append({
            "id": case["id"],
            "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean((projected_g-case["target_g"])**2))),
            "gradient_max_hartree_per_bohr": float(np.max(np.abs(projected_g-case["target_g"]))),
            "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean((projected_h-case["target_H"])**2))),
            "hessian_relative_frobenius_error": float(np.linalg.norm(projected_h-case["target_H"]) / max(np.linalg.norm(case["target_H"]), 1.0e-12)),
            "hessian_target_rms_hartree_per_bohr2": float(np.sqrt(np.mean(case["target_H"]**2))),
        })

    report = {
        "schema": "matrix.gfn2_zaff_atom_type_transferability.v1",
        "question": "Can GFN2-XTB residual ZAFF parameters be shared by element/primitive type, or do they need to be molecule-specific?",
        "data": {
            "source_report": str(FIT_DATA.relative_to(ROOT)),
            "source_sha256": _sha256(FIT_DATA),
            "source_method": payload["harmonic_campaign_sha256"],
            "reference": "LCB26 MP2/def2-TZVP analytic Cartesian Hessians at MP2 geometries",
            "baseline": "resident MATRIX GFN2 Cartesian gradient and analytic Hessian stored in bond-fit records at those same geometries",
            "geometry_count": len(molecular),
            "splits": {name: [case["id"] for case in group] for name, group in (("train", train), ("validation", validation), ("external_validation", external))},
            "units": {"gradient": "hartree/bohr", "hessian": "hartree/bohr^2", "stretch_q0": "angstrom", "bend_q0": "radian"},
        },
        "fit_method": {
            "per_molecule_parameters": "fit local primitive gradient p and diagonal curvature Kii directly to each molecule's Cartesian QM-minus-GFN2 gradient/Hessian; equilibrium primitive positions inferred as q0=q-p/Kii where Kii is well-conditioned",
            "primitive_type_pooling": "first average each molecule's parameters within each type, then take the unweighted mean across molecules; type = family + element signature + coarse single/multiple/triple bond-order category for stretches and central/end elements plus adjacent-order categories for bends",
            "atom_type_model": "one shared additive parameter per element H/C/N/O; bond k and q0 are sums of endpoint parameters, bend k and q0 come from the central element",
            "synthon_bond_order_model": "fit each molecule's local primitive gradient and diagonal curvature first, then regress those molecule-specific parameters against smooth local descriptors. Stretch descriptors combine endpoint atomic synthons (mean and absolute difference), endpoint elements, and continuous Pauling bond order. Bend descriptors combine central and endpoint synthons with both adjacent Pauling bond orders paired to their own endpoint; symmetric interaction features preserve invariance to exchanging angle endpoints. Each molecule has equal total fit weight.",
            "synthon_ridge_selection": "choose separate force-constant and equilibrium-coordinate ridge strengths from a fixed grid using training-only leave-one-molecule-out mean Hessian error; apply both unchanged to validation and external cases",
            "synthon_prototype_kernel": "Gaussian kernel interpolation using molecule-fitted stretch/bend parameters as prototypes; standardization, length scale, and ridge strength are determined on training molecules only",
            "bond_order_source": "the Pauling bond orders already stored with the LCB26 GFN2 bond-fit records",
            "prediction": "construct the Cartesian gradient and Hessian from the shared diagonal primitive model, including the coordinate second-derivative term; no molecule-specific refit on validation cases",
            "limitations": ["the shared models omit cross-primitive couplings", "the in-sample molecule-specific diagonal fits also omit cross-primitive couplings", "this screening compares harmonic local parameters and does not yet refit a finite-displacement ZAFF model"],
        },
        "molecule_specific_diagonal_fit": {
            "summary": _summarize(local_fits),
            "cases": local_fits,
        },
        "molecule_specific_full_primitive_projection": {
            "summary": _summarize(full_projection),
            "cases": full_projection,
            "interpretation": "per-molecule minimum-norm full primitive Hessian; diagnostic upper bound, sensitive to redundant-chart conditioning",
        },
        "heldout_validation": assess(validation, validation_mode=True),
        "external_validation": assess(external, validation_mode=True),
        "synthon_bond_order_interpolation_parameters": element_order_parameters,
        "synthon_ridge_selection": {"selected_force_constant_ridge": selected_k_ridge,
                                     "selected_equilibrium_coordinate_ridge": selected_q0_ridge,
                                     "training_loo_grid": ridge_candidates},
        "synthon_prototype_kernel_selection": selected_kernel,
        "synthon_prototype_kernel_training_grid": kernel_grid,
        "training_leave_one_molecule_out": {
            "local_primitive_type": {"summary": _summarize(_loo_cases(train, "primitive_types", "primitive_type"))},
            "bond_or_angle_element_type": {"summary": _summarize(_loo_cases(train, "element_types", "element_type"))},
            "element_additive_combination": {"summary": _summarize(_loo_cases(train, "element_types", "element_additive"))},
            "synthon_bond_order_interpolation": {
                "summary": _summarize([
                    {"id": case["id"], **_element_order_errors(
                        case, _fit_element_order([other for other in train if other["id"] != case["id"]], selected_k_ridge, selected_q0_ridge)
                    )} for case in train
                ])
            },
            "synthon_prototype_kernel_interpolation": {
                "summary": _summarize([
                    {"id": case["id"], **_synthon_kernel_errors(
                        case, _fit_synthon_kernel(
                            [other for other in train if other["id"] != case["id"]],
                            ridge=selected_kernel["ridge"], length_scale=selected_kernel["length_scale"],
                        )
                    )} for case in train
                ])
            },
        },
        "molecule_specific_parameter_dispersion": {
            "primitive_type": type_table("primitive_types"),
            "bond_or_angle_element_type": type_table("element_types"),
        },
        "scope_note": "The external LCB26 saccharin case is excluded because the stored fit-data campaign restricted the fitted residual set to H/C/N/O; naphthalene is the one available external H/C/N/O harmonic case.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUTPUT)
    print(json.dumps({
        "train": len(train), "validation": len(validation), "external": len(external),
        "validation_element_additive": report["heldout_validation"]["element_additive_combination"]["summary"],
        "validation_primitive_type": report["heldout_validation"]["local_primitive_type"]["summary"],
        "validation_synthon_bond_order": report["heldout_validation"]["synthon_bond_order_interpolation"]["summary"],
        "external_element_additive": report["external_validation"]["element_additive_combination"]["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
