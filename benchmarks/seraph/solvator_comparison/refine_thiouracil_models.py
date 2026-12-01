"""Refine the final 2-thiouracil gas and solution structures with GFN2-xTB."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_sentinel import feature_objective_hartree  # noqa: E402
from matrix_xtb import (  # noqa: E402
    read_xtb_point_result,
    run_xtb_job,
    write_xtb_point_input,
)
from matrix_zaff import ellipsoidal_repulsive_site_boundary  # noqa: E402
from matrix_zaff.cpcm import CPCMConfinement, CPCMReactionField  # noqa: E402

import run_sentinel_ga as benchmark  # noqa: E402


HERE = Path(__file__).resolve().parent
SOLUTE_ATOMS = 12
SOLVENT_COUNT = 5
TOLERANCE = float(os.environ.get("SERAPH_THIOURACIL_GRADIENT_TOLERANCE", "1e-5"))
MAX_ITERATIONS = int(os.environ.get("SERAPH_THIOURACIL_MAX_ITERATIONS", "1200"))
OUTPUT = Path(
    os.environ.get(
        "SERAPH_THIOURACIL_REFINEMENT_OUTPUT",
        HERE / "thiouracil_gas_solution_cartesian",
    )
).expanduser().resolve()
SOURCES = {
    "gas-phase": Path(
        os.environ.get(
            "SERAPH_THIOURACIL_GAS_XYZ",
            HERE
            / "thiouracil_gas_phase"
            / "2-thiouracil_5w_sentinel_ga_gas_phase.xyz",
        )
    ).expanduser().resolve(),
    "first-shell-cpcm": Path(
        os.environ.get(
            "SERAPH_THIOURACIL_SOLUTION_XYZ",
            HERE
            / "thiouracil_solution_cpcm"
            / "2-thiouracil_5w_sentinel_ga_cpcm_shell.xyz",
        )
    ).expanduser().resolve(),
}


def _xtb_energy_gradient(
    elements: tuple[str, ...],
    coordinates_angstrom: np.ndarray,
) -> tuple[float, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="seraph-thiouracil-") as temporary:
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
            extra_args=("--gfn", "2", "--grad"),
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        parsed = read_xtb_point_result(
            run.output_path,
            geometry=input_path,
            require_gradient=True,
        )
        gradient = np.asarray(
            parsed.gradient_hartree_per_bohr,
            dtype=float,
        ).reshape(-1, 3)
        return float(parsed.energy_hartree), gradient


def _outside_penalty(
    solvent_coordinates_angstrom: np.ndarray,
    center_angstrom: np.ndarray,
    axes_angstrom: np.ndarray,
) -> tuple[float, np.ndarray] | None:
    delta = solvent_coordinates_angstrom - center_angstrom
    rho = np.linalg.norm(delta / axes_angstrom, axis=1)
    excess = rho - 0.999
    active = excess > 0.0
    if not np.any(active):
        return None
    gradient = np.zeros_like(solvent_coordinates_angstrom)
    gradient[active] = (
        200.0
        * excess[active, None]
        * delta[active]
        / axes_angstrom**2
        / rho[active, None]
    )
    return 100.0 * float(np.sum(excess[active] ** 2)), gradient


def _refine(profile: str, source: Path) -> dict[str, object]:
    elements_raw, coordinates_raw, _comment = read_xyz_atoms_coords(source)
    elements = tuple(elements_raw)
    initial = np.asarray(coordinates_raw, dtype=float)
    solute = initial[:SOLUTE_ATOMS].copy()
    center = np.mean(solute, axis=0)
    shell_axes = benchmark.ELLIPSOID_SEMIAXES_ANGSTROM["2-thiouracil"]
    axes = (
        shell_axes + benchmark.GAS_PHASE_WALL_PADDING_ANGSTROM
        if profile == "gas-phase"
        else shell_axes
    )
    wall = ellipsoidal_repulsive_site_boundary(
        center * benchmark.BOHR_PER_ANGSTROM,
        axes * benchmark.BOHR_PER_ANGSTROM,
        np.eye(3),
        elements,
    )
    solute_cm5 = np.asarray(
        json.loads(
            (
                ROOT
                / "benchmarks/seraph/microsolvation/2-thiouracil_cm5_mayer.json"
            ).read_text(encoding="utf-8")
        )["cm5_charges_e"],
        dtype=float,
    )
    water_cm5 = np.asarray(
        json.loads(
            (
                ROOT / "benchmarks/seraph/microsolvation/water_cm5.json"
            ).read_text(encoding="utf-8")
        )["cm5_charges_e"],
        dtype=float,
    )
    charges = np.concatenate((solute_cm5, np.tile(water_cm5, SOLVENT_COUNT)))
    field = (
        CPCMReactionField.compile(
            CPCMConfinement(
                center_bohr=center * benchmark.BOHR_PER_ANGSTROM,
                semiaxes_bohr=shell_axes * benchmark.BOHR_PER_ANGSTROM,
                rotation=np.eye(3),
                dielectric=80.2,
                maximum_degree=6,
            )
        )
        if profile == "first-shell-cpcm"
        else None
    )
    best = {
        "total": float("inf"),
        "electronic": float("nan"),
        "wall": float("nan"),
        "cpcm": float("nan"),
        "coordinates": initial.copy(),
        "gradient": np.full_like(initial, np.nan),
    }
    evaluations = 0
    started = time.perf_counter()

    def evaluate(values: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evaluations
        solvent = np.asarray(values, dtype=float).reshape(-1, 3)
        outside = _outside_penalty(solvent, center, axes)
        if outside is not None:
            penalty, gradient = outside
            return penalty, gradient.reshape(-1)
        trial = np.vstack((solute, solvent))
        coordinates_bohr = trial * benchmark.BOHR_PER_ANGSTROM
        electronic, gradient = _xtb_energy_gradient(elements, trial)
        wall_result = wall.evaluate(coordinates_bohr, elements)
        wall_energy = float(wall_result.energy_hartree)
        wall_gradient = np.asarray(
            wall_result.gradient_hartree_per_bohr,
            dtype=float,
        ).reshape(-1, 3)
        cpcm_energy = 0.0
        cpcm_gradient = np.zeros_like(gradient)
        if field is not None:
            cpcm_energy, cpcm_gradient = field.reaction_energy_gradient(
                coordinates_bohr,
                charges,
            )
        total = electronic + wall_energy + cpcm_energy
        total_gradient = gradient + wall_gradient + cpcm_gradient
        evaluations += 1
        if total < float(best["total"]):
            best.update(
                {
                    "total": total,
                    "electronic": electronic,
                    "wall": wall_energy,
                    "cpcm": cpcm_energy,
                    "coordinates": trial.copy(),
                    "gradient": total_gradient.copy(),
                }
            )
        solvent_gradient_angstrom = (
            total_gradient[SOLUTE_ATOMS:] * benchmark.BOHR_PER_ANGSTROM
        )
        return total, solvent_gradient_angstrom.reshape(-1)

    optimized = minimize(
        evaluate,
        initial[SOLUTE_ATOMS:].reshape(-1),
        method="L-BFGS-B",
        jac=True,
        options={
            "ftol": 1.0e-12,
            "gtol": TOLERANCE * benchmark.BOHR_PER_ANGSTROM,
            "maxiter": MAX_ITERATIONS,
            "maxls": 40,
        },
    )
    best_coordinates = np.asarray(best["coordinates"], dtype=float)
    best_gradient = np.asarray(best["gradient"], dtype=float)
    config = benchmark._feature_config(
        elements[:SOLUTE_ATOMS],
        solute,
        SOLVENT_COUNT,
        ("O", "H", "H"),
        best_coordinates[SOLUTE_ATOMS : SOLUTE_ATOMS + 3],
    )
    _feature_energy, features = feature_objective_hartree(
        {"cartesian": {"coordinates_angstrom": best_coordinates.tolist()}},
        config=config,
    )
    feature_values = {name: value for name, value, _contribution in features}
    target = OUTPUT / f"2-thiouracil_5w_{profile}_gfn2_cartesian.xyz"
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        str(len(elements)),
        f"GFN2-xTB {profile}; E={float(best['total']):.12f} Eh",
    ]
    lines.extend(
        f"{element:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for element, xyz in zip(elements, best_coordinates, strict=True)
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    gradient_inf = float(np.max(np.abs(best_gradient[SOLUTE_ATOMS:])))
    return {
        "profile": profile,
        "source": str(source.relative_to(ROOT)),
        "xyz": str(target.relative_to(ROOT)),
        "electronic_energy_hartree": float(best["electronic"]),
        "wall_energy_hartree": float(best["wall"]),
        "cpcm_reaction_energy_hartree": float(best["cpcm"]),
        "total_energy_hartree": float(best["total"]),
        "gradient_inf_hartree_per_bohr": gradient_inf,
        "converged": gradient_inf <= TOLERANCE,
        "optimizer_success": bool(optimized.success),
        "optimizer_message": str(optimized.message),
        "optimizer_iterations": int(optimized.nit),
        "physical_evaluations": evaluations,
        "wall_seconds": time.perf_counter() - started,
        "direct_shell_coverage": float(
            feature_values["direct-shell-coverage"]
        ),
        "hydrogen_bond_network_score": float(
            feature_values["hydrogen-bond-network"]
        ),
    }


def main() -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        records = list(
            executor.map(
                lambda item: _refine(*item),
                SOURCES.items(),
            )
        )
    coordinates = {
        record["profile"]: np.asarray(
            read_xyz_atoms_coords(ROOT / str(record["xyz"]))[1],
            dtype=float,
        )
        for record in records
    }
    gas_oxygen = coordinates["gas-phase"][SOLUTE_ATOMS:].reshape(
        SOLVENT_COUNT, 3, 3
    )[:, 0]
    solution_oxygen = coordinates["first-shell-cpcm"][SOLUTE_ATOMS:].reshape(
        SOLVENT_COUNT, 3, 3
    )[:, 0]
    rows, columns = linear_sum_assignment(
        np.linalg.norm(
            gas_oxygen[:, None, :] - solution_oxygen[None, :, :],
            axis=2,
        )
    )
    oxygen_rmsd = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (gas_oxygen[rows] - solution_oxygen[columns]) ** 2,
                    axis=1,
                )
            )
        )
    )
    payload = {
        "schema": "matrix.seraph.thiouracil_environment_refinement.v1",
        "model": "GFN2-xTB vacuum plus profile-specific ZAFF boundary",
        "fixed_solute_atoms": list(range(1, SOLUTE_ATOMS + 1)),
        "optimized_solvent_atoms": list(
            range(SOLUTE_ATOMS + 1, SOLUTE_ATOMS + 3 * SOLVENT_COUNT + 1)
        ),
        "gradient_tolerance_hartree_per_bohr": TOLERANCE,
        "gas_solution_oxygen_rmsd_angstrom": oxygen_rmsd,
        "records": records,
    }
    path = OUTPUT / "results.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(path)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
