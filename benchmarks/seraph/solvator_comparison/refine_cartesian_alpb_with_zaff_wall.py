"""External-comparator Cartesian GFN2-xTB/ALPB plus ZAFF-wall refinement.

This adapter exists only because the matched SOLVATOR Hamiltonian combines an
external xTB ALPB gradient with the ZAFF wall. Production SERAPH optimization
is owned by LINK; final ensemble reduction here is still owned by CYPHER.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_cypher import reduce_optimized_structure_records  # noqa: E402
from matrix_sentinel import feature_objective_hartree  # noqa: E402
from matrix_xtb import (  # noqa: E402
    read_xtb_point_result,
    run_xtb_job,
    write_xtb_point_input,
)
from matrix_zaff import ellipsoidal_repulsive_site_boundary  # noqa: E402

import run_sentinel_ga as benchmark  # noqa: E402


HERE = Path(__file__).resolve().parent
OUTPUT = Path(
    os.environ.get("SERAPH_CARTESIAN_OUTPUT", HERE / "ga_v3_cartesian_common")
).expanduser().resolve()
CASE = os.environ.get("SERAPH_CARTESIAN_CASE", "imidazole").strip().lower()
CASE_SPECIFICATIONS = {
    "imidazole": {"solute_atoms": 9, "solvent_count": 3},
    "uracil": {"solute_atoms": 12, "solvent_count": 5},
}
if CASE not in CASE_SPECIFICATIONS:
    raise ValueError(
        "SERAPH_CARTESIAN_CASE must be one of "
        + ", ".join(sorted(CASE_SPECIFICATIONS))
    )
SOLUTE_ATOMS = CASE_SPECIFICATIONS[CASE]["solute_atoms"]
SOLVENT_COUNT = CASE_SPECIFICATIONS[CASE]["solvent_count"]
HARTREE_TO_KCAL_MOL = 627.5094740631
GRADIENT_TOLERANCE_HARTREE_PER_BOHR = float(
    os.environ.get("SERAPH_CARTESIAN_GRADIENT_TOLERANCE", "3.0e-4")
)
MAX_ITERATIONS = int(os.environ.get("SERAPH_CARTESIAN_MAX_ITERATIONS", "500"))
RETENTION_MODE = os.environ.get(
    "SERAPH_CARTESIAN_RETENTION_MODE", "count"
).strip().lower()
if RETENTION_MODE not in {"count", "energy-window"}:
    raise ValueError(
        "SERAPH_CARTESIAN_RETENTION_MODE must be 'count' or 'energy-window'"
    )
RETAINED_MINIMA = int(os.environ.get("SERAPH_CARTESIAN_RETAINED_MINIMA", "24"))
RETENTION_ENERGY_WINDOW_KCAL_MOL = float(
    os.environ.get("SERAPH_CARTESIAN_RETENTION_WINDOW_KCAL_MOL", "5.0")
)
MINIMUM_RMSD_THRESHOLD_ANGSTROM = float(
    os.environ.get("SERAPH_CARTESIAN_MINIMUM_RMSD_THRESHOLD", "0.35")
)
SHELL_COVERAGE_MINIMUM = float(
    os.environ.get("SERAPH_CARTESIAN_SHELL_COVERAGE_MINIMUM", "0.50")
)
BOUNDARY_SAFETY = 0.999
BOUNDARY_PENALTY_HARTREE = 100.0
REFERENCE = Path(
    os.environ.get(
        "SERAPH_CARTESIAN_REFERENCE",
        HERE / f"{CASE}_{SOLVENT_COUNT}w_solvator_quickdock.xyz",
    )
).expanduser().resolve()
_candidate_glob = Path(
    os.environ.get(
        "SERAPH_CARTESIAN_CANDIDATE_GLOB",
        (
            HERE
            / "ga_v3_unconstrained"
            / (
                f"{CASE}_{SOLVENT_COUNT}w_"
                "sentinel_ga_unconstrained_candidate*.xyz"
            )
        ),
    )
).expanduser()
GA_CANDIDATE_GLOB = (
    _candidate_glob
    if _candidate_glob.is_absolute()
    else (ROOT / _candidate_glob)
)
REUSE_RESULTS = tuple(
    Path(value.strip()).expanduser().resolve()
    for value in os.environ.get("SERAPH_CARTESIAN_REUSE_RESULTS", "").split(",")
    if value.strip()
)


def _write_xyz(
    path: Path,
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    comment: str,
) -> None:
    lines = [str(len(elements)), comment]
    lines.extend(
        f"{symbol:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for symbol, xyz in zip(elements, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _xtb_energy_gradient(
    elements: tuple[str, ...],
    coordinates_angstrom: np.ndarray,
) -> tuple[float, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="seraph-cartesian-") as temporary:
        workdir = Path(temporary)
        input_path = write_xtb_point_input(
            workdir / "xtb.xyz",
            elements,
            coordinates_angstrom,
        )
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        run = run_xtb_job(
            workdir,
            executable=benchmark.XTB,
            input_path=input_path,
            timeout=120.0,
            env=environment,
            extra_args=("--gfn", "2", "--alpb", "water", "--grad"),
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        parsed = read_xtb_point_result(
            run.output_path,
            geometry=input_path,
            require_gradient=True,
        )
        gradient = np.asarray(parsed.gradient_hartree_per_bohr, dtype=float).reshape(
            -1, 3
        )
        return float(parsed.energy_hartree), gradient


def _outside_penalty(
    solvent_coordinates_angstrom: np.ndarray,
    *,
    center_angstrom: np.ndarray,
    semiaxes_angstrom: np.ndarray,
) -> tuple[float, np.ndarray] | None:
    delta = solvent_coordinates_angstrom - center_angstrom
    scaled = delta / semiaxes_angstrom
    rho = np.linalg.norm(scaled, axis=1)
    excess = rho - BOUNDARY_SAFETY
    active = excess > 0.0
    if not np.any(active):
        return None
    gradient = np.zeros_like(solvent_coordinates_angstrom)
    gradient[active] = (
        2.0
        * BOUNDARY_PENALTY_HARTREE
        * excess[active, None]
        * delta[active]
        / semiaxes_angstrom**2
        / rho[active, None]
    )
    energy = BOUNDARY_PENALTY_HARTREE * float(np.sum(excess[active] ** 2))
    return energy, gradient


def _geometry_metrics(reference: np.ndarray, mobile: np.ndarray) -> dict[str, object]:
    reference_waters = reference[SOLUTE_ATOMS:].reshape(SOLVENT_COUNT, 3, 3)
    mobile_waters = mobile[SOLUTE_ATOMS:].reshape(SOLVENT_COUNT, 3, 3)
    cost = np.linalg.norm(
        reference_waters[:, None, 0] - mobile_waters[None, :, 0],
        axis=2,
    )
    rows, columns = linear_sum_assignment(cost)
    order = columns[np.argsort(rows)]
    oxygen_displacements = np.linalg.norm(
        reference_waters[:, 0] - mobile_waters[order, 0],
        axis=1,
    )
    water_displacements = np.linalg.norm(
        reference_waters - mobile_waters[order],
        axis=2,
    )
    return {
        "oxygen_rmsd_angstrom": float(
            np.sqrt(np.mean(np.square(oxygen_displacements)))
        ),
        "all_water_rmsd_angstrom": float(
            np.sqrt(np.mean(np.square(water_displacements)))
        ),
        "oxygen_displacements_angstrom": oxygen_displacements.tolist(),
        "water_permutation": order.tolist(),
    }


def _candidate_method(source: Path) -> str:
    match = re.search(r"(?:candidate|free_|shell_)(\d+)", source.stem)
    if match is None:
        raise ValueError(f"cannot recover GA candidate number from {source.name}")
    profile = "free" if "unconstrained" in source.stem else "shell"
    return f"sentinel_ga_{profile}_{int(match.group(1)):02d}"


def _refine(name: str, source: Path) -> dict[str, object]:
    elements, coordinates, _comment = read_xyz_atoms_coords(source)
    all_elements = tuple(elements)
    initial = np.asarray(coordinates, dtype=float)
    solute = initial[:SOLUTE_ATOMS].copy()
    solvent_elements = tuple(all_elements[SOLUTE_ATOMS:])
    center = np.mean(solute, axis=0)
    axes = benchmark.ELLIPSOID_SEMIAXES_ANGSTROM[CASE]
    wall = ellipsoidal_repulsive_site_boundary(
        center * benchmark.BOHR_PER_ANGSTROM,
        axes * benchmark.BOHR_PER_ANGSTROM,
        np.eye(3),
        all_elements,
    )
    best_coordinates = initial.copy()
    best_total = float("inf")
    best_electronic = float("inf")
    best_wall = float("inf")
    best_gradient = np.full((len(all_elements), 3), np.nan)
    evaluations = 0
    started = time.perf_counter()

    def evaluate(values: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal best_coordinates
        nonlocal best_electronic
        nonlocal best_gradient
        nonlocal best_total
        nonlocal best_wall
        nonlocal evaluations
        solvent = np.asarray(values, dtype=float).reshape(-1, 3)
        outside = _outside_penalty(
            solvent,
            center_angstrom=center,
            semiaxes_angstrom=axes,
        )
        if outside is not None:
            penalty, penalty_gradient = outside
            return penalty, penalty_gradient.reshape(-1)
        trial = np.vstack((solute, solvent))
        electronic, electronic_gradient = _xtb_energy_gradient(all_elements, trial)
        wall_result = wall.evaluate(
            trial * benchmark.BOHR_PER_ANGSTROM,
            all_elements,
        )
        wall_gradient = np.asarray(
            wall_result.gradient_hartree_per_bohr,
            dtype=float,
        ).reshape(-1, 3)
        total = electronic + float(wall_result.energy_hartree)
        gradient_bohr = electronic_gradient + wall_gradient
        evaluations += 1
        if total < best_total:
            best_coordinates = trial.copy()
            best_electronic = electronic
            best_wall = float(wall_result.energy_hartree)
            best_total = total
            best_gradient = gradient_bohr.copy()
        gradient_angstrom = (
            gradient_bohr[SOLUTE_ATOMS:] * benchmark.BOHR_PER_ANGSTROM
        )
        return total, gradient_angstrom.reshape(-1)

    initial_values = initial[SOLUTE_ATOMS:].reshape(-1)
    optimized = minimize(
        evaluate,
        initial_values,
        method="L-BFGS-B",
        jac=True,
        options={
            "ftol": 1.0e-12,
            "gtol": (
                GRADIENT_TOLERANCE_HARTREE_PER_BOHR
                * benchmark.BOHR_PER_ANGSTROM
            ),
            "maxiter": MAX_ITERATIONS,
            "maxls": 40,
        },
    )
    elapsed = time.perf_counter() - started
    solvent_gradient = best_gradient[SOLUTE_ATOMS:]
    gradient_inf = float(np.max(np.abs(solvent_gradient)))
    gradient_rms = float(np.sqrt(np.mean(np.square(solvent_gradient))))
    config = benchmark._feature_config(
        tuple(all_elements[:SOLUTE_ATOMS]),
        solute,
        SOLVENT_COUNT,
        tuple(solvent_elements[:3]),
        best_coordinates[SOLUTE_ATOMS : SOLUTE_ATOMS + 3],
    )
    _feature_energy, features = feature_objective_hartree(
        {"cartesian": {"coordinates_angstrom": best_coordinates.tolist()}},
        config=config,
    )
    feature_values = {feature_name: value for feature_name, value, _ in features}
    target = (
        OUTPUT
        / f"{CASE}_{SOLVENT_COUNT}w_{name}_gfn2_alpb_wall_cartesian.xyz"
    )
    _write_xyz(
        target,
        all_elements,
        best_coordinates,
        (
            f"Cartesian GFN2-xTB ALPB(WATER) plus ZAFF wall; "
            f"E={best_total:.12f} Eh"
        ),
    )
    return {
        "method": name,
        "source": str(source.relative_to(ROOT)),
        "xyz": str(target.relative_to(ROOT)),
        "electronic_energy_hartree": best_electronic,
        "zaff_wall_energy_hartree": best_wall,
        "total_objective_hartree": best_total,
        "gradient_inf_hartree_per_bohr": gradient_inf,
        "gradient_rms_hartree_per_bohr": gradient_rms,
        "converged": gradient_inf <= GRADIENT_TOLERANCE_HARTREE_PER_BOHR,
        "optimizer_success": bool(optimized.success),
        "optimizer_message": str(optimized.message),
        "optimizer_iterations": int(optimized.nit),
        "physical_evaluations": evaluations,
        "wall_seconds": elapsed,
        "hydrogen_bond_network_score": float(
            feature_values["hydrogen-bond-network"]
        ),
        "network_coverage": float(feature_values["direct-shell-coverage"]),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if REUSE_RESULTS:
        records_by_method = {}
        for path in REUSE_RESULTS:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload["records"]:
                records_by_method[str(record["method"])] = dict(record)
        records = list(records_by_method.values())
    else:
        candidate_sources = sorted(
            GA_CANDIDATE_GLOB.parent.glob(GA_CANDIDATE_GLOB.name)
        )
        if not candidate_sources:
            raise FileNotFoundError(GA_CANDIDATE_GLOB)
        jobs = (
            ("solvator_quickdock", REFERENCE),
            *(
                (_candidate_method(source), source)
                for source in candidate_sources
            ),
        )
        with ThreadPoolExecutor(max_workers=4) as executor:
            records = list(executor.map(lambda item: _refine(*item), jobs))
    reference = next(
        record for record in records if record["method"] == "solvator_quickdock"
    )
    _elements, reference_coordinates, _comment = read_xyz_atoms_coords(
        ROOT / str(reference["xyz"])
    )
    reference_energy = float(reference["total_objective_hartree"])
    for record in records:
        _elements, coordinates, _comment = read_xyz_atoms_coords(
            ROOT / str(record["xyz"])
        )
        record.update(
            _geometry_metrics(
                np.asarray(reference_coordinates, dtype=float),
                np.asarray(coordinates, dtype=float),
            )
        )
        record["relative_to_solvator_kcal_per_mol"] = (
            float(record["total_objective_hartree"]) - reference_energy
        ) * HARTREE_TO_KCAL_MOL
    ga_records = []
    excluded_ga_records = []
    for record in records:
        method = str(record["method"])
        if not method.startswith("sentinel_ga"):
            continue
        reasons = []
        if not bool(record["converged"]):
            reasons.append("gradient-not-converged")
        if (
            "_shell_" in method
            and float(record["network_coverage"]) < SHELL_COVERAGE_MINIMUM
        ):
            reasons.append("shell-coverage-below-threshold")
        if reasons:
            excluded_ga_records.append(
                {"method": method, "reasons": reasons}
            )
            continue
        ga_records.append(
            {
                **record,
                "physical_energy_hartree": record["total_objective_hartree"],
                "xyz_path": str(ROOT / str(record["xyz"])),
            }
        )
    if not ga_records:
        raise RuntimeError("no converged, profile-feasible GA minima remain")
    water_path = (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
        / "water.xyz"
    )
    minimum_reduction = reduce_optimized_structure_records(
        ga_records,
        [
            {"xyz_path": str(benchmark._solute_path(CASE)), "count": 1},
            {"xyz_path": str(water_path), "count": SOLVENT_COUNT},
        ],
        rmsd_threshold_angstrom=MINIMUM_RMSD_THRESHOLD_ANGSTROM,
        maximum_minima=RETAINED_MINIMA if RETENTION_MODE == "count" else None,
        relative_energy_window=(
            RETENTION_ENERGY_WINDOW_KCAL_MOL / HARTREE_TO_KCAL_MOL
            if RETENTION_MODE == "energy-window"
            else None
        ),
    )
    retained_methods = [
        str(record["method"]) for record in minimum_reduction.records
    ]
    retained_records = [
        record for record in records if str(record["method"]) in retained_methods
    ]
    payload = {
        "schema": "matrix.seraph.solvator_comparison.cartesian_refinement.v2",
        "model": "GFN2-xTB ALPB(WATER) plus ZAFF analytic wall",
        "case": CASE,
        "fixed_atoms": list(range(1, SOLUTE_ATOMS + 1)),
        "optimized_atoms": list(
            range(
                SOLUTE_ATOMS + 1,
                SOLUTE_ATOMS + 3 * SOLVENT_COUNT + 1,
            )
        ),
        "gradient_tolerance_hartree_per_bohr": (
            GRADIENT_TOLERANCE_HARTREE_PER_BOHR
        ),
        "retention_mode": RETENTION_MODE,
        "retained_minima_target": (
            RETAINED_MINIMA if RETENTION_MODE == "count" else None
        ),
        "retention_energy_window_kcal_mol": (
            RETENTION_ENERGY_WINDOW_KCAL_MOL
            if RETENTION_MODE == "energy-window"
            else None
        ),
        "minimum_rmsd_threshold_angstrom": MINIMUM_RMSD_THRESHOLD_ANGSTROM,
        "shell_coverage_minimum": SHELL_COVERAGE_MINIMUM,
        "excluded_ga_records": excluded_ga_records,
        "retained_ga_methods": retained_methods,
        "optimized_ga_start_count": minimum_reduction.original_count,
        "retained_ga_minimum_count": minimum_reduction.unique_count,
        "records": records,
        "best_ga_energy_method": min(
            retained_records,
            key=lambda record: float(record["total_objective_hartree"]),
        )["method"],
        "best_ga_geometry_method": min(
            retained_records,
            key=lambda record: float(record["oxygen_rmsd_angstrom"]),
        )["method"],
    }
    path = OUTPUT / "results.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(path)
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
