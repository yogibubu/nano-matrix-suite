#!/usr/bin/env python3
"""Qualify the native LOCK-to-MORPHEUS correlated handoff on water."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
for package_source in (ROOT / "packages").glob("*/src"):
    sys.path.insert(0, str(package_source))

from matrix_rovib import (  # noqa: E402
    NativeRotorParameters,
    SpinHyperfineModel,
    build_morpheus_handoff,
    fit_assigned_spectrum,
    solve_spin_hyperfine_rotor,
    write_morpheus_handoff,
    write_spectral_fit_result,
)

WATER = ROOT / "packages/matrix-morpheus/examples/semiexp/water"
DEFAULT_OUT = ROOT / "docs/reports/lock_morpheus_correlated_water_20261017.json"
SELECTED_LEVELS = (
    (1, 0, 1),
    (1, 1, 1),
    (1, 1, 0),
    (2, 0, 2),
    (2, 1, 2),
    (2, 2, 0),
)
LINE_OFFSETS_MHZ = (0.004, -0.003, 0.002, -0.001, 0.0035, -0.0025)


def _selector(level: object) -> dict[str, int]:
    return {
        name: int(getattr(level, name))
        for name in ("N", "two_J", "two_F", "Ka", "Kc")
    }


def _lock_fit(case: Path, item: dict, isotope_index: int) -> tuple[Path, dict]:
    constants = item["constants"]
    truth = NativeRotorParameters(*(float(constants[f"{axis}_MHz"]) for axis in "ABC"))
    solved = solve_spin_hyperfine_rotor(
        truth,
        SpinHyperfineModel(),
        n_values=(0, 1, 2),
        diagonalizer_backend="numpy",
    )
    levels = [level for block in solved.blocks for level in block.levels]
    ground = next(level for level in levels if (level.N, level.Ka, level.Kc) == (0, 0, 0))
    observations = []
    for line_index, quantum_numbers in enumerate(SELECTED_LEVELS):
        upper = next(
            level
            for level in levels
            if (level.N, level.Ka, level.Kc) == quantum_numbers
        )
        observations.append(
            {
                "label": f"{item['label']}-{line_index + 1}",
                "dataset": f"water-{item['label']}",
                "frequency_MHz": (
                    upper.energy_MHz
                    - ground.energy_MHz
                    + LINE_OFFSETS_MHZ[(line_index + isotope_index) % len(LINE_OFFSETS_MHZ)]
                ),
                "uncertainty_MHz": 0.02 + 0.003 * isotope_index,
                "lower": _selector(ground),
                "upper": _selector(upper),
            }
        )
    variables = [
        {
            "name": axis,
            "path": f"rotor.{axis}_MHz",
            "initial": float(constants[f"{axis}_MHz"]) * (1.0 + (0.004 if axis == "A" else -0.003)),
            "scale": float(constants[f"{axis}_MHz"]) * 0.01,
            "lower": 1.0,
        }
        for axis in "ABC"
    ]
    request = {
        "schema": "matrix.lock.spectral_fit.v1",
        "n_values": [0, 1, 2],
        "variables": variables,
        "observations": observations,
        "options": {
            "diagonalizer_backend": "numpy",
            "jacobian": "hellmann_feynman",
            "tracking": "labels",
            "max_nfev": 100,
        },
    }
    start = NativeRotorParameters(*(variable["initial"] for variable in variables))
    result = fit_assigned_spectrum(start, SpinHyperfineModel(), request)
    target = case / "lock" / f"{item['label']}_fit.json"
    write_spectral_fit_result(target, result)
    return target, result.to_dict()


def _build_handoff(case: Path) -> tuple[Path, list[dict]]:
    source = tomllib.loads((WATER / "isotopologues.toml").read_text(encoding="utf-8"))
    entries = []
    lock_fits = []
    for index, item in enumerate(source["isotopologues"]):
        fit_path, fit = _lock_fit(case, item, index)
        entries.append(
            {
                "label": item["label"],
                "substitutions": item.get("substitutions", ""),
                "fit_result": str(fit_path),
                "vibrational_correction": item["vibrational_correction"],
            }
        )
        lock_fits.append(
            {
                "label": item["label"],
                "status": fit["status"],
                "line_count": fit["metrics"]["observation_count"],
                "rank": fit["identifiability"]["data"]["rank"],
                "rms_residual_MHz": fit["metrics"]["rms_residual_MHz"],
                "fitted_constants_MHz": {
                    f"{axis}_MHz": fit["fitted_rotor"][f"{axis}_MHz"] for axis in "ABC"
                },
            }
        )
    request = {
        "schema": "matrix.lock.morpheus_handoff_request.v1",
        "isotopologues": entries,
    }
    handoff = build_morpheus_handoff(request, base_directory=case)
    path = write_morpheus_handoff(case / "lock_morpheus_handoff.json", handoff)
    return path, lock_fits


def _run(case: Path, observations: Path) -> dict:
    case.mkdir(parents=True, exist_ok=True)
    package_paths = [str(path) for path in (ROOT / "packages").glob("*/src")]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(package_paths + [environment.get("PYTHONPATH", "")])
    command = [
        sys.executable,
        "-c",
        "from matrix_cli.cli import matrix_main; raise SystemExit(matrix_main())",
        "semiexp",
        "--geometry",
        str(WATER / "parent.xyz"),
        "--observations",
        str(observations),
        "--xyzin",
        str(case / "water.xyzin"),
        "--outdir",
        str(case / "fit"),
        "--coordinate-model",
        "gic",
        "--max-iter",
        "20",
    ]
    subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    manifest = json.loads((case / "fit/semiexp_manifest.json").read_text(encoding="utf-8"))
    with (case / "fit/semiexp_parameters.csv").open(newline="", encoding="utf-8") as handle:
        parameters = list(csv.DictReader(handle))
    metrics = manifest["parameters"]
    return {
        "convergence": metrics["convergence_reason"],
        "rank": metrics["rank"],
        "condition_number": metrics["condition_number"],
        "weighted_rms": metrics["weighted_rms"],
        "reduced_chi_square": metrics["reduced_chi_square"],
        "rotational_rms_MHz": metrics["rotational_rms_MHz"],
        "active_parameter_sigma": [
            float(row["sigma"]) for row in parameters if int(row["active"])
        ],
        "xyzin_covariance_persisted": "COVARIANCE_MHZ2"
        in (case / "water.xyzin").read_text(encoding="utf-8"),
        "covariance_diagnostic_rows": sum(
            1 for _ in (case / "fit/semiexp_observation_covariance.csv").open()
        )
        - 1,
        "scientific_plot_written": (case / "fit/semiexp_rotational_constants.svg").is_file(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lock-morpheus-water-") as raw:
        work = Path(raw)
        handoff_path, lock_fits = _build_handoff(work)
        correlated_payload = json.loads(handoff_path.read_text(encoding="utf-8"))
        diagonal_payload = copy.deepcopy(correlated_payload)
        for item in diagonal_payload["isotopologues"]:
            item.pop("covariance_MHz2", None)
        diagonal_path = work / "lock_morpheus_handoff_diagonal.json"
        diagonal_path.write_text(json.dumps(diagonal_payload, indent=2) + "\n", encoding="utf-8")
        fits = {
            "correlated": _run(work / "correlated", handoff_path),
            "diagonal": _run(work / "diagonal", diagonal_path),
        }
        handoff = correlated_payload
    checks = {
        "three_native_lock_fits_converged": all(
            row["status"] == "converged" and row["rank"] == 3 for row in lock_fits
        ),
        "eighteen_assigned_lines_fitted": sum(row["line_count"] for row in lock_fits) == 18,
        "full_lock_covariance_handed_off": all(
            item["lock_correlations_preserved_in_handoff"]
            and item["correlations_used_by_morpheus"]
            for item in handoff["lock_provenance"]
        ),
        "both_morpheus_fits_converged": all(
            row["convergence"] == "rms_tolerance" for row in fits.values()
        ),
        "covariance_persisted": fits["correlated"]["xyzin_covariance_persisted"],
        "three_isotopologue_diagnostics": fits["correlated"]["covariance_diagnostic_rows"] == 3,
        "uncertainty_responds_to_correlation": (
            fits["correlated"]["active_parameter_sigma"]
            != fits["diagonal"]["active_parameter_sigma"]
        ),
        "scientific_plot_written": fits["correlated"]["scientific_plot_written"],
    }
    result = {
        "schema": "matrix.lock_morpheus.correlated_validation.v1",
        "case": "H2O parent plus two singly deuterated isotopologues",
        "source_geometry": str((WATER / "parent.xyz").relative_to(ROOT)),
        "source_constants": str((WATER / "isotopologues.toml").relative_to(ROOT)),
        "spectral_data_qualification": (
            "Assigned rigid-rotor transitions generated from the distributed real-molecule "
            "water constants with deterministic sub-uncertainty perturbations; this validates "
            "the numerical workflow and is not an experimental water determination."
        ),
        "workflow": "three native LOCK spectral fits -> typed covariance handoff -> MORPHEUS GLS",
        "lock_fits": lock_fits,
        "morpheus_fits": fits,
        "checks": checks,
        "status": "pass" if all(checks.values()) else "fail",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.out)
    if args.check and result["status"] != "pass":
        raise SystemExit("LOCK-to-MORPHEUS correlated validation failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
