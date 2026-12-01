"""Large-system SYCART optimization followed by one audited SONIC step.

The expensive SYCART optimizations and native ANCopt references are read from
the frozen large-system campaign.  ORACLE and SMITH are rerun at both the
initial and final geometries.  The SONIC condition number is obtained from the
production sparse, matrix-free realization certificate; no global dense
pseudoinverse is formed.  Every executable MATRIX action is routed through
KeyMaker.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source in ROOT.glob("packages/*/src"):
    sys.path.insert(0, str(source))

DEFAULT_CAMPAIGN = (
    Path.home()
    / "Documents/git/manuscripts/LINK_FAST/data/campaign_robust_allsycart_20260912"
)
DEFAULT_CASES = (
    "g55-c60iso-1",
    "g55-c60iso-10",
    "g55-c60iso-2",
    "g55-c60iso-3",
    "g55-c60iso-4",
    "tmqm-qiqgom",
    "tmqm-zanmoq",
    "g55-isol24-i4e",
    "g55-isol24-i4p",
    "tmqm-goppeg",
)


def _environment(workers: int) -> dict[str, str]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in ROOT.glob("packages/*/src")
    )
    environment["MATRIX_KEYMAKER_APPROVED"] = "1"
    environment["MATRIX_COORDINATE_THREADS"] = str(workers)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        environment[name] = "1"
    return environment


def _keymaker(command: list[str], *, log: Path, environment: dict[str, str]) -> float:
    invocation = [sys.executable, "-m", "matrix_gui.keymaker_cli", "--command", *command]
    started = perf_counter()
    result = subprocess.run(
        invocation,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    elapsed = perf_counter() - started
    log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"KeyMaker command failed ({result.returncode}); see {log}")
    return elapsed


def _write_xyz(path: Path, atoms: list[str], coordinates: np.ndarray, title: str) -> None:
    lines = [str(len(atoms)), title]
    lines.extend(
        f"{atom:<3s} {xyz[0]: .14f} {xyz[1]: .14f} {xyz[2]: .14f}"
        for atom, xyz in zip(atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xyz_atoms(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    return [line.split()[0] for line in lines[2 : 2 + count]]


def _matrix_free_condition(xyzin: Path, run_dir: Path) -> tuple[float, str]:
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        coordinate_model_from_xyzin,
    )

    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        task_regime="MINIMUM",
        matrix_free=True,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=run_dir,
        coordinate_model=model,
        settings=OptimizerSettings(step_model="lbfgs"),
        engine_command="true",
    )
    status = service.coordinate_realization_status(
        service.reference_coordinates,
        service.settings,
    )
    match = re.search(r"condition=([^:]+)", status)
    if match is None:
        raise RuntimeError(f"SONIC condition unavailable: {status}")
    return float(match.group(1)), status


def _build_chart(
    source: Path,
    xyzin: Path,
    directory: Path,
    *,
    environment: dict[str, str],
) -> dict[str, float | str]:
    directory.mkdir(parents=True, exist_ok=True)
    oracle_seconds = _keymaker(
        [
            "oracle",
            "analyze",
            str(source),
            "-o",
            str(xyzin),
            "--source-kind",
            "xyz",
            "--cartesian-symmetrization",
            "retain",
            "--bond-order-model",
            "tblite",
            "--freeze-onic-contract",
            "--stationary-point",
            "minimum",
            "--json",
        ],
        log=directory / "oracle.log",
        environment=environment,
    )
    smith_seconds = _keymaker(
        [
            "smith",
            "build",
            str(xyzin),
            "--oracle-contract",
            "--symmetrize",
            "--sycart",
            "--stationary-point",
            "minimum",
            "--no-diagnostics",
        ],
        log=directory / "smith.log",
        environment=environment,
    )
    started = perf_counter()
    condition, status = _matrix_free_condition(xyzin, directory / "condition")
    return {
        "condition_number": condition,
        "condition_status": status,
        "oracle_seconds": oracle_seconds,
        "smith_seconds": smith_seconds,
        "condition_seconds": perf_counter() - started,
    }


def _native_record(case_dir: Path) -> dict[str, object]:
    result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
    native = result.get("xtb_native", {})
    return {
        "converged": native.get("converged"),
        "iterations": native.get("iterations"),
        "wall_seconds": native.get("wall_seconds", native.get("process_wall_seconds")),
        "final_gradient_inf_hartree_per_bohr": native.get(
            "final_gradient_inf_hartree_per_bohr",
            native.get("final_gradient_norm_hartree_per_bohr"),
        ),
    }


def run_case(
    name: str,
    campaign: Path,
    output: Path,
    *,
    workers: int,
) -> dict[str, object]:
    environment = _environment(workers)
    source_dir = campaign / name
    case_dir = output / name
    case_dir.mkdir(parents=True, exist_ok=False)
    start = source_dir / "start.xyz"
    sycart_summary_path = source_dir / "control_sycart/optimizer_summary.json"
    if not start.is_file() or not sycart_summary_path.is_file():
        raise FileNotFoundError(f"missing frozen SYCART campaign artifacts for {name}")
    sycart = json.loads(sycart_summary_path.read_text(encoding="utf-8"))
    if not sycart.get("converged"):
        raise RuntimeError(f"frozen SYCART route is not converged for {name}")
    atoms = _read_xyz_atoms(start)
    final_coordinates = np.asarray(sycart["final_coordinates_angstrom"], dtype=float)
    final_xyz = case_dir / "sycart_final.xyz"
    _write_xyz(final_xyz, atoms, final_coordinates, "converged matrix-free SYCART geometry")

    initial_xyzin = case_dir / "initial_sonic.xyzin"
    final_xyzin = case_dir / "final_sonic.xyzin"
    initial = _build_chart(
        start,
        initial_xyzin,
        case_dir / "initial_chart",
        environment=environment,
    )
    final = _build_chart(
        final_xyz,
        final_xyzin,
        case_dir / "final_chart",
        environment=environment,
    )

    terminal_dir = case_dir / "terminal_sonic"
    terminal_seconds = _keymaker(
        [
            "link",
            "optimize",
            str(final_xyzin),
            "--run-dir",
            str(terminal_dir),
            "--optimized-xyzin",
            str(terminal_dir / "optimized.xyzin"),
            "--backend",
            "tblite",
            "--method",
            "GFN2-xTB",
            "--gradient-mode",
            "analytic",
            "--coordinate-kind",
            "sonic",
            "--convergence",
            # The preceding SYCART route has already met the matched ANCopt
            # stopping role.  A tighter gate is used only to force exactly
            # one diagnostic SONIC trial; acceptance is decided below from
            # the Cartesian gradient, not from this auxiliary gate.
            "tight",
            "--stationary-point",
            "minimum",
            "--max-steps",
            "1",
            "--initial-hessian-model",
            "lindh_swart_special",
            "--initial-hessian-pair-tolerance",
            "1e-4",
            "--step-model",
            "lbfgs",
            "--backend-workers",
            "1",
            "--coordinate-workers",
            str(workers),
            "--timeout",
            "3600",
        ],
        log=case_dir / "terminal_sonic.log",
        environment=environment,
    )
    terminal = json.loads(
        (terminal_dir / "optimizer_summary.json").read_text(encoding="utf-8")
    )
    before = float(sycart["final_gradient_inf_norm"])
    after = float(terminal["final_gradient_inf_norm"])
    accepted = after <= before + max(1.0e-12, 1.0e-8 * before)
    attempted_steps = len(terminal["iterations"])
    if attempted_steps != 1:
        raise RuntimeError(
            f"terminal SONIC audit must contain exactly one step, got {attempted_steps}"
        )
    record = {
        "schema": "matrix.link.large_sycart_terminal_sonic.v1",
        "case": name,
        "atoms": len(atoms),
        "sycart": {
            "converged": True,
            "iterations": len(sycart["iterations"]),
            "energy_evaluations": sycart["energy_evaluations"],
            "wall_seconds": sycart["timing"]["optimizer_wall_seconds"],
            "final_gradient_inf_hartree_per_bohr": before,
        },
        "sonic_condition_initial": initial,
        "sonic_condition_final": final,
        "terminal_sonic": {
            "attempted_steps": attempted_steps,
            "energy_evaluations": terminal["energy_evaluations"],
            "wall_seconds": terminal_seconds,
            "gradient_before_hartree_per_bohr": before,
            "gradient_after_hartree_per_bohr": after,
            "accepted": accepted,
            "selection_rule": "accept_if_cartesian_gradient_inf_does_not_increase",
            "reported_geometry": "terminal_sonic" if accepted else "sycart_final",
        },
        "xtb_ancopt": _native_record(source_dir),
    }
    (case_dir / "result.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=DEFAULT_CASES)
    parser.add_argument("--coordinate-workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for name in args.case or DEFAULT_CASES:
        record = run_case(
            name,
            args.campaign.expanduser().resolve(),
            output,
            workers=args.coordinate_workers,
        )
        records.append(record)
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "schema": "matrix.link.large_sycart_terminal_sonic_campaign.v1",
                    "complete": len(records) == len(args.case or DEFAULT_CASES),
                    "records": records,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            "CASE_FINISHED",
            name,
            record["sonic_condition_initial"]["condition_number"],
            record["sonic_condition_final"]["condition_number"],
            record["terminal_sonic"]["accepted"],
            flush=True,
        )


if __name__ == "__main__":
    main()
