"""Convert gradient-fitted local terms to equilibrium coordinates and optimize heldouts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-fragment-ndo/src"))
sys.path.insert(0, str(ROOT / "benchmarks/localized_gfn2_lcb26"))
DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
GRADIENT_REPORT = ROOT / "docs/reports/gfn2_zaff_gradient_only_transfer_20261004.json"
TRANSFERABILITY_SCRIPT = ROOT / "benchmarks/gfn2_zaff_transferability/fit_and_validate.py"
BASELINE_REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_v3_20261003.json"
EARLIER_GEOMETRY_REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_synthon_20261003.json"
OUTPUT = ROOT / "docs/reports/gfn2_zaff_equilibrium_parameter_validation_20261004.json"
BOHR_PER_ANGSTROM = 1.8897261246257702


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


gradmod = _load_module("gradient_transfer_helpers", ROOT / "benchmarks/gfn2_zaff_transferability/gradient_only_transfer.py")
fitmod = _load_module("hessian_fit_helpers", TRANSFERABILITY_SCRIPT)


def _family_stiffness_prior(raw_cases: list[dict]) -> tuple[dict[str, float], dict[str, int]]:
    train = [case for case in raw_cases if case["split"] == "train"
             and "gfn2_hessian_hartree_per_bohr2" in case]
    values = {"STRETCH": [], "BEND": []}
    with tempfile.TemporaryDirectory(prefix="zaff-total-curvature-") as temp:
        cases = [fitmod._read_case(raw, Path(temp)) for raw in train]
    for case in cases:
        inverse_b = np.linalg.pinv(case["B"], rcond=1.0e-10)
        projected = inverse_b.T @ case["gfn2_H"] @ inverse_b
        for index, primitive_type in enumerate(case["primitive_types"]):
            family = primitive_type.split(":", 1)[0]
            curvature = float(projected[index, index])
            if family in values and np.isfinite(curvature) and curvature > 1.0e-4:
                values[family].append(curvature)
    return ({family: float(np.median(entries)) for family, entries in values.items()},
            {family: len(entries) for family, entries in values.items()})


def _coordinates_and_b(xyz: np.ndarray, families: list[str], atoms: list[tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray]:
    q = np.zeros(len(families))
    B = np.zeros((len(families), xyz.size))
    for row, (family, atom_ids) in enumerate(zip(families, atoms, strict=True)):
        if family == "STRETCH":
            i, j = atom_ids
            delta = xyz[j] - xyz[i]
            distance = float(np.linalg.norm(delta))
            u = delta / distance
            q[row] = distance
            B[row, 3*i:3*i+3] = -u
            B[row, 3*j:3*j+3] = u
        else:
            i, center, j = atom_ids
            va, vb = xyz[i] - xyz[center], xyz[j] - xyz[center]
            ra, rb = np.linalg.norm(va), np.linalg.norm(vb)
            ua, ub = va / ra, vb / rb
            cosine = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
            sine = np.sqrt(max(1.0 - cosine * cosine, 1.0e-16))
            q[row] = np.arccos(cosine)
            gi = -(ub - cosine * ua) / (ra * sine)
            gj = -(ua - cosine * ub) / (rb * sine)
            B[row, 3*i:3*i+3] = gi
            B[row, 3*j:3*j+3] = gj
            B[row, 3*center:3*center+3] = -(gi + gj)
    return q, B


def _k_values(case: dict, k_table: dict, family_medians: dict) -> tuple[np.ndarray, np.ndarray]:
    values = []
    for family, key in zip(case["primitive_families"], case["types"], strict=True):
        item = k_table.get(key)
        candidate = float(item["k_mean_hartree_per_bohr2"]) if item else float("nan")
        # The residual-Hessian prototypes can contain unstable negative
        # diagonal estimates; use a positive family prior for those entries.
        if not np.isfinite(candidate) or candidate <= 1.0e-4:
            candidate = family_medians[family]
        values.append(candidate)
    return np.asarray(values)


def _angle_mae_degree(reference: np.ndarray, optimized: np.ndarray, bonds: list[dict]) -> float:
    neighbors = [[] for _ in reference]
    for bond in bonds:
        left, right = map(int, bond["atoms_zero_based"])
        neighbors[left].append(right)
        neighbors[right].append(left)
    errors = []
    for center, attached in enumerate(neighbors):
        for a in range(len(attached)):
            for b in range(a + 1, len(attached)):
                left, right = attached[a], attached[b]

                def angle(coords: np.ndarray) -> float:
                    u = coords[left] - coords[center]
                    v = coords[right] - coords[center]
                    cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
                    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))

                errors.append(abs(angle(reference) - angle(optimized)))
    return float(np.degrees(np.mean(errors))) if errors else 0.0


def _optimize(raw: dict, case: dict, p: np.ndarray, k: np.ndarray, q_ref: np.ndarray) -> dict:
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
    validator = _load_module("geometry_metrics", ROOT / "benchmarks/localized_gfn2_lcb26/validate_optimized_geometries.py")

    symbols = tuple(raw["symbols"])
    start = np.asarray(raw["coordinates_angstrom"], dtype=float)
    calculator = GFN2Calculator(symbols, charge=raw["charge"], multiplicity=raw["multiplicity"],
                                temperature_kelvin=0.0, density_solver="diagonalization")

    def objective(flat: np.ndarray):
        coords_ang = flat.reshape(-1, 3)
        coords_bohr = coords_ang * ANGSTROM_TO_BOHR
        result = calculator.evaluate(coords_ang, compute_bond_orders=False, collect_telemetry=False)
        if not result.converged:
            raise RuntimeError(f"GFN2 optimization failed at {raw['id']}")
        q, B = _coordinates_and_b(coords_bohr, case["primitive_families"], case["primitive_atoms"])
        delta = q - q_ref
        correction_energy = float(p @ delta + 0.5 * (k * delta) @ delta)
        correction_gradient = B.T @ (p + k * delta)
        gradient = np.asarray(result.gradient_hartree_per_bohr, dtype=float).reshape(-1) + correction_gradient
        return float(result.energy_hartree) + correction_energy, (gradient.reshape(-1, 3) * ANGSTROM_TO_BOHR).ravel()

    result = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B",
                     bounds=[(float(x - 0.2), float(x + 0.2)) for x in start.ravel()],
                     options={"maxiter": 300, "ftol": 1.0e-13, "gtol": 1.0e-5})
    optimized = result.x.reshape(-1, 3)
    return {
        "converged": bool(result.success), "message": str(result.message), "iterations": int(result.nit),
        "aligned_rmsd_angstrom": validator._aligned_rmsd(start, optimized),
        "bond_mae_angstrom": validator._bond_mae(start, optimized, raw["bonds"]),
        "angle_mae_degree": _angle_mae_degree(start, optimized, raw["bonds"]),
        "maximum_coordinate_displacement_angstrom": float(np.max(np.abs(optimized - start))),
        "active_coordinate_bounds": int(np.count_nonzero(np.abs(optimized - start) >= 0.2 - 1e-8)),
        "optimized_coordinates_angstrom": optimized.tolist(),
    }


def main() -> None:
    payload = json.loads(DATA.read_text())
    cases = [gradmod._case_geometry(item) for item in payload["cases"]]
    train = [case for case in cases if case["split"] in {"train_geometry", "train"}]
    validation = [item for item in payload["cases"] if item["split"] in {"validation", "external_validation"}]
    ridge = 0.003
    model = gradmod._fit_shared(train, "synthon", ridge=ridge)
    family_medians, curvature_counts = _family_stiffness_prior(payload["cases"])
    baselines = json.loads(BASELINE_REPORT.read_text())
    baseline_by_id = {case["id"]: case["v3"] for case in baselines["cases"]}
    earlier = json.loads(EARLIER_GEOMETRY_REPORT.read_text())
    earlier_by_id = {case["id"]: case for case in earlier["cases"]}
    output_cases = []
    shifts = {"STRETCH": [], "BEND": []}
    for raw in validation:
        case = next(item for item in cases if item["id"] == raw["id"])
        raw_gfn2 = dict(earlier_by_id[raw["id"]]["baseline"])
        raw_gfn2["angle_mae_degree"] = _angle_mae_degree(
            np.asarray(raw["coordinates_angstrom"], dtype=float),
            np.asarray(raw_gfn2["optimized_coordinates_angstrom"], dtype=float), raw["bonds"])
        previous_v3 = dict(baseline_by_id[raw["id"]])
        previous_v3["angle_mae_degree"] = _angle_mae_degree(
            np.asarray(raw["coordinates_angstrom"], dtype=float),
            np.asarray(previous_v3["optimized_coordinates_angstrom"], dtype=float), raw["bonds"])
        p = gradmod._predict(case, model, "synthon")
        k = np.asarray([family_medians[family] for family in case["primitive_families"]])
        q0_shift = -p / k
        for value, family in zip(q0_shift, case["primitive_families"], strict=True):
            shifts[family].append(float(value))
        corrected = _optimize(raw, case, p, k, case["q"])
        output_cases.append({"id": raw["id"], "split": raw["split"],
                             "baseline_v3": previous_v3,
                             "gfn2_uncorrected": raw_gfn2,
                             "predicted_equilibrium_parameter_shift": {
                                 "mean_abs_stretch_angstrom": float(np.mean([
                                     abs(value) / BOHR_PER_ANGSTROM for value, family in zip(q0_shift, case["primitive_families"], strict=True)
                                     if family == "STRETCH"
                                 ])),
                                 "mean_abs_bend_radian": float(np.mean([
                                     abs(value) for value, family in zip(q0_shift, case["primitive_families"], strict=True)
                                     if family == "BEND"
                                 ])),
                             },
                             "corrected": corrected})
    report = {
        "schema": "matrix.gfn2_zaff_equilibrium_parameter_validation.v1",
        "data_source": str(DATA.relative_to(ROOT)),
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "training_geometry_count": len(train),
        "training_geometry_sources": {"lcb26_indexed": sum(c["split"] == "train_geometry" for c in train),
                                       "harmonic_training": sum(c["split"] == "train" for c in train)},
        "heldout_cases": len(validation),
        "parameterization": {
            "linear_term": "training-fitted local gradient p_i interpolated by typed atomic synthons and bond order",
            "curvature": "positive family medians from diagonal projections of existing GFN2 Cartesian Hessians onto bond/angle coordinates; unstable negative estimates excluded",
            "curvature_values_hartree_per_native_coordinate2": family_medians,
            "positive_curvature_observation_counts": curvature_counts,
            "equilibrium_coordinate": "q0_i = q_reference_i - p_i/k_i",
            "descriptors_frozen_at_reference": True,
            "caveat": "this is a geometry-parameter transfer test; the force constants are a fixed prior and are not inferred from gradient-only data",
        },
        "geometry_results": {"local_coordinate_bounds_angstrom": 0.2, "cases": output_cases},
    }
    for split in ("validation", "external_validation"):
        rows = [c for c in output_cases if c["split"] == split]
        report["geometry_results"][split + "_summary"] = {
            "count": len(rows), "all_converged": all(c["corrected"]["converged"] for c in rows),
            "mean_bond_mae_angstrom": {
                "gfn2_uncorrected": float(np.mean([c["gfn2_uncorrected"]["bond_mae_angstrom"] for c in rows])),
                "previous_v3_field": float(np.mean([c["baseline_v3"]["bond_mae_angstrom"] for c in rows])),
                "synthon_corrected": float(np.mean([c["corrected"]["bond_mae_angstrom"] for c in rows])),
            },
            "mean_aligned_rmsd_angstrom": {
                "gfn2_uncorrected": float(np.mean([c["gfn2_uncorrected"]["aligned_rmsd_angstrom"] for c in rows])),
                "previous_v3_field": float(np.mean([c["baseline_v3"]["aligned_rmsd_angstrom"] for c in rows])),
                "synthon_corrected": float(np.mean([c["corrected"]["aligned_rmsd_angstrom"] for c in rows])),
            },
            "mean_angle_mae_degree": {"synthon_corrected": float(np.mean([
                c["corrected"]["angle_mae_degree"] for c in rows
            ])),
                "gfn2_uncorrected": float(np.mean([c["gfn2_uncorrected"]["angle_mae_degree"] for c in rows])),
                "previous_v3_field": float(np.mean([c["baseline_v3"]["angle_mae_degree"] for c in rows])),
            },
        }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["geometry_results"], indent=2))


if __name__ == "__main__":
    main()
