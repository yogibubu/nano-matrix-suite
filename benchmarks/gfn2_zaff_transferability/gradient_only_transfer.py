"""Gradient-only transferability of molecule-fitted ZAFF local parameters."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
OUTPUT = ROOT / "docs/reports/gfn2_zaff_gradient_only_transfer_20261004.json"
spec = importlib.util.spec_from_file_location(
    "zaff_fit_helpers", ROOT / "benchmarks/gfn2_zaff_transferability/fit_and_validate.py"
)
helpers = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(helpers)

BOHR_PER_ANGSTROM = 1.8897261246257702
ELEMENTS = ("H", "C", "N", "O")
SYNTHON_NAMES = ("charge", "covalency", "delocalization", "strain", "sigma_index", "pi_index")


def _typed_synthon_features(primitive, symbols, bond_orders, synthons) -> tuple[str, tuple[float, ...]] | None:
    base = helpers._element_order_features(primitive, symbols, bond_orders, synthons)
    if base is None:
        return None
    family = base[0]
    atoms = tuple(int(index) - 1 for index in primitive.atoms)
    syn = lambda i: np.asarray([float(synthons[i][name]) for name in SYNTHON_NAMES])
    by_element = np.zeros((len(ELEMENTS), len(SYNTHON_NAMES)))
    if family == "STRETCH":
        i, j = atoms
        bo = float(bond_orders[tuple(sorted((i, j)))])
        for atom in (i, j):
            by_element[ELEMENTS.index(symbols[atom])] += syn(atom)
        extended = np.concatenate((by_element.ravel(), ((bo - 1.0) * by_element).ravel()))
    else:
        left, center, right = atoms
        center_by_element = np.zeros_like(by_element)
        center_by_element[ELEMENTS.index(symbols[center])] = syn(center)
        endpoint_by_element = np.zeros_like(by_element)
        paired_order_by_element = np.zeros_like(by_element)
        for endpoint in (left, right):
            key = tuple(sorted((endpoint, center)))
            order_delta = float(bond_orders[key]) - 1.0
            element_index = ELEMENTS.index(symbols[endpoint])
            endpoint_by_element[element_index] += syn(endpoint)
            paired_order_by_element[element_index] += syn(endpoint) * order_delta
        extended = np.concatenate((
            center_by_element.ravel(), endpoint_by_element.ravel(),
            paired_order_by_element.ravel(),
        ))
    return family, tuple(np.concatenate((np.asarray(base[1]), extended)).tolist())


def _case_geometry(case: dict) -> dict:
    symbols = tuple(case["symbols"])
    xyz = np.asarray(case["coordinates_angstrom"], dtype=float) * BOHR_PER_ANGSTROM
    gradient = np.asarray(case["gfn2_gradient_hartree_per_bohr"], dtype=float).reshape(-1)
    target = -gradient
    bond_orders = {
        tuple(sorted(map(int, bond["atoms_zero_based"]))): float(bond["pauling_order"])
        for bond in case["bonds"]
    }
    synthons = case["atomic_synthons"]
    neighbors = [[] for _ in symbols]
    for left, right in bond_orders:
        neighbors[left].append(right)
        neighbors[right].append(left)
    primitives = []
    for left, right in sorted(bond_orders):
        primitives.append(SimpleNamespace(family="STRETCH", atoms=(left + 1, right + 1)))
    for center, attached in enumerate(neighbors):
        for a in range(len(attached)):
            for b in range(a + 1, len(attached)):
                left, right = sorted((attached[a], attached[b]))
                primitives.append(SimpleNamespace(family="BEND", atoms=(left + 1, center + 1, right + 1)))

    rows = []
    descriptors = []
    types = []
    primitive_families = []
    primitive_atoms = []
    qvalues = []
    valid_primitives = []
    for primitive in primitives:
        atoms = tuple(index - 1 for index in primitive.atoms)
        row = np.zeros(3 * len(symbols))
        if primitive.family == "STRETCH":
            i, j = atoms
            delta = xyz[j] - xyz[i]
            distance = np.linalg.norm(delta)
            if distance < 1.0e-8:
                continue
            direction = delta / distance
            row[3*i:3*i+3] = -direction
            row[3*j:3*j+3] = direction
            qvalues.append(float(distance))
        else:
            i, center, j = atoms
            va, vb = xyz[i] - xyz[center], xyz[j] - xyz[center]
            ra, rb = np.linalg.norm(va), np.linalg.norm(vb)
            if min(ra, rb) < 1.0e-8:
                continue
            ua, ub = va / ra, vb / rb
            cosine = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
            sine = np.sqrt(max(1.0 - cosine*cosine, 0.0))
            if sine < 1.0e-7:
                continue
            grad_i = -(ub - cosine * ua) / (ra * sine)
            grad_j = -(ua - cosine * ub) / (rb * sine)
            row[3*i:3*i+3] = grad_i
            row[3*j:3*j+3] = grad_j
            row[3*center:3*center+3] = -(grad_i + grad_j)
            qvalues.append(float(np.arccos(cosine)))
        descriptor = _typed_synthon_features(
            primitive, symbols, bond_orders, synthons
        )
        if descriptor is None:
            continue
        rows.append(row)
        descriptors.append(descriptor)
        types.append(helpers._primitive_type(primitive, symbols, bond_orders))
        primitive_families.append(primitive.family)
        primitive_atoms.append(atoms)
        valid_primitives.append(primitive)
    B = np.asarray(rows, dtype=float)
    # Project the required correction (-g_GFN2) onto the bond/angle tangent
    # space. The unrepresented residual exposes torsional/out-of-chart forces.
    local_gradient = np.linalg.lstsq(B.T, target, rcond=1.0e-10)[0]
    projection = B.T @ local_gradient
    return {
        "id": case["id"], "split": case["split"], "symbols": symbols,
        "B": B, "target": target, "local_gradient": local_gradient,
        "descriptors": descriptors, "types": types, "q": np.asarray(qvalues),
        "primitive_families": primitive_families, "primitive_atoms": primitive_atoms,
        "projection_residual": target - projection,
        "source_sha256": case["source_sha256"],
    }


def _fit_shared(cases: list[dict], mode: str, ridge: float = 0.1) -> dict:
    families = ("STRETCH", "BEND")
    keys_by_family = {}
    for family in families:
        if mode == "primitive_type":
            keys_by_family[family] = sorted({case["types"][i] for case in cases
                for i, descriptor in enumerate(case["descriptors"]) if descriptor[0] == family})
        else:
            keys_by_family[family] = None
    family_feature_count = {}
    for family in families:
        if mode == "primitive_type":
            family_feature_count[family] = len(keys_by_family[family])
        else:
            family_feature_count[family] = next(
                len(desc[1]) for case in cases for desc in case["descriptors"] if desc[0] == family
            )
    offsets = {}
    offset = 0
    for family in families:
        offsets[family] = (offset, offset + family_feature_count[family])
        offset += family_feature_count[family]
    design_rows, targets = [], []
    for case in cases:
        blocks = []
        for family in families:
            start, stop = offsets[family]
            local = np.zeros((len(case["descriptors"]), stop - start))
            key_index = {key: i for i, key in enumerate(keys_by_family[family] or [])}
            for i, descriptor in enumerate(case["descriptors"]):
                if descriptor[0] != family:
                    continue
                if mode == "primitive_type":
                    local[i, key_index[case["types"][i]]] = 1.0
                else:
                    local[i] = descriptor[1]
            blocks.append(case["B"].T @ local)
        cartesian_design = np.concatenate(blocks, axis=1)
        molecule_weight = 1.0 / np.sqrt(len(case["target"]))
        design_rows.append(cartesian_design * molecule_weight)
        targets.append(case["target"] * molecule_weight)
    design = np.vstack(design_rows)
    target = np.concatenate(targets)
    scales = np.linalg.norm(design, axis=0)
    scales[scales < 1.0e-12] = 1.0
    scaled = design / scales
    penalty = np.ones(scaled.shape[1])
    if mode == "synthon":
        for family in families:
            start, _ = offsets[family]
            penalty[start:start+4] = 0.0
    augmented = np.vstack((scaled, np.diag(np.sqrt(ridge * penalty))))
    rhs = np.concatenate((target, np.zeros(scaled.shape[1])))
    coefficient = np.linalg.lstsq(augmented, rhs, rcond=1.0e-10)[0] / scales
    return {"mode": mode, "families": families, "keys_by_family": keys_by_family,
            "offsets": offsets, "coefficient": coefficient}


def _predict(case: dict, model: dict, mode: str) -> np.ndarray:
    p = np.zeros(len(case["descriptors"]))
    for family in model["families"]:
        start, stop = model["offsets"][family]
        coeff = model["coefficient"][start:stop]
        key_index = {key: i for i, key in enumerate(model["keys_by_family"][family] or [])}
        for i, (descriptor_family, row) in enumerate(case["descriptors"]):
            if descriptor_family != family:
                continue
            if mode == "primitive_type":
                if case["types"][i] in key_index:
                    p[i] = coeff[key_index[case["types"][i]]]
            else:
                p[i] = float(np.asarray(row) @ coeff)
    return p


def _metrics(cases: list[dict], model: dict | None = None, mode: str = "primitive_type") -> dict:
    rows = []
    for case in cases:
        predicted = (case["local_gradient"] if model is None else
                     np.zeros(len(case["descriptors"])) if model == "zero" else
                     _predict(case, model, mode))
        delta = case["B"].T @ predicted - case["target"]
        target = case["target"]
        rows.append({
            "id": case["id"],
            "cartesian_gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(delta**2))),
            "cartesian_gradient_max_hartree_per_bohr": float(np.max(np.abs(delta))),
            "relative_cartesian_gradient_error": float(np.linalg.norm(delta) / max(np.linalg.norm(target), 1.0e-12)),
        })
    keys = tuple(key for key in rows[0] if key != "id")
    return {"summary": {"count": len(rows), **{
        f"mean_{key}": float(np.mean([row[key] for row in rows])) for key in keys
    }, **{
        f"median_{key}": float(np.median([row[key] for row in rows])) for key in keys
    }}, "cases": rows}


def _select_ridge(train: list[dict]) -> tuple[float, list[dict]]:
    """Select the interpolation penalty by formula-grouped 5-fold CV."""
    from collections import Counter
    import hashlib

    groups = {}
    for case in train:
        key = tuple(sorted(Counter(case["symbols"]).items()))
        groups.setdefault(key, []).append(case)
    folds = [[] for _ in range(min(5, len(groups)))]
    # Greedy balance formula groups by number of molecules; a formula never
    # appears in both sides of an inner validation fold.
    for key, members in sorted(groups.items(), key=lambda item: (-len(item[1]), hashlib.sha256(repr(item[0]).encode()).hexdigest())):
        folds[min(range(len(folds)), key=lambda i: len(folds[i]))].extend(members)
    candidates = []
    for ridge in (1.0e-6, 1.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0):
        heldout = []
        for fold in folds:
            fold_ids = {case["id"] for case in fold}
            fit_cases = [case for case in train if case["id"] not in fold_ids]
            model = _fit_shared(fit_cases, "synthon", ridge=ridge)
            heldout.extend(_metrics(fold, model, "synthon")["cases"])
        candidates.append({
            "ridge": ridge,
            "fold_count": len(folds),
            "mean_cartesian_gradient_rms_hartree_per_bohr": float(np.mean([
                row["cartesian_gradient_rms_hartree_per_bohr"] for row in heldout
            ])),
            "mean_relative_cartesian_gradient_error": float(np.mean([
                row["relative_cartesian_gradient_error"] for row in heldout
            ])),
        })
    selected = min(candidates, key=lambda row: row["mean_cartesian_gradient_rms_hartree_per_bohr"])
    return float(selected["ridge"]), candidates


def main() -> None:
    raw = json.loads(DATA.read_text())
    candidates = [case for case in raw["cases"] if case["split"] in {
        "train_geometry", "train", "validation", "external_validation"
    }]
    cases = [_case_geometry(case) for case in candidates]
    train = [case for case in cases if case["split"] in {"train_geometry", "train"}]
    validation = [case for case in cases if case["split"] == "validation"]
    external = [case for case in cases if case["split"] == "external_validation"]
    selected_ridge, ridge_grid = _select_ridge(train)
    pooled = _fit_shared(train, "primitive_type", ridge=selected_ridge)
    linear = _fit_shared(train, "synthon", ridge=selected_ridge)
    report = {
        "schema": "matrix.gfn2_zaff_gradient_only_transfer.v1",
        "source_report": str(DATA.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "reference_geometry_assumption": "the LCB26 reference geometry is treated as stationary for the reference QM method; therefore the target correction gradient is -g_GFN2",
        "data": {"case_count": len(cases), "train_count": len(train),
                 "validation_count": len(validation), "external_count": len(external),
                 "training_sources": {name: sum(c["split"] == name for c in train)
                                      for name in ("train_geometry", "train")}},
        "fit": {
            "individual_molecule_fit": "minimum-norm projection of -g_GFN2 onto analytic bond and angle gradients for each reference geometry; only its primitive gradient parameters are fitted, no curvature or Hessian is inferred",
            "transfer_model": "fit the Cartesian gradient field directly from all training geometries using local bond/angle gradient contributions; continuous interpolation descriptors include endpoint-element-specific synthons for stretches and element-specific central/endpoint synthons paired with each adjacent bond order for bends",
            "limitations": ["torsions and other coordinates are outside the bond/angle projection", "gradient-only data cannot determine force constants or equilibrium coordinate displacements uniquely"],
        },
        "ridge_selection": {"method": "5-fold cross-validation grouped by elemental formula within the training set; selected by mean Cartesian gradient RMS",
                            "selected_ridge": selected_ridge, "grid": ridge_grid},
        "uncorrected_gfn2": {
            "validation": _metrics(validation, "zero"),
            "external_validation": _metrics(external, "zero"),
        },
        "bond_angle_projection": {
            "train": _metrics(train), "validation": _metrics(validation), "external_validation": _metrics(external),
        },
        "shared_primitive_type": {
            "validation": _metrics(validation, pooled, "primitive_type"),
            "external_validation": _metrics(external, pooled, "primitive_type"),
        },
        "continuous_synthon_interpolation": {
            "ridge": 0.1,
            "validation": _metrics(validation, linear, "synthon"),
            "external_validation": _metrics(external, linear, "synthon"),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUTPUT)
    for label, result in (("projection", report["bond_angle_projection"]),
                         ("type", report["shared_primitive_type"]),
                         ("synthon", report["continuous_synthon_interpolation"])):
        print(label, "validation", result["validation"]["summary"] if "validation" in result else None)
        print(label, "external", result["external_validation"]["summary"])


if __name__ == "__main__":
    main()
