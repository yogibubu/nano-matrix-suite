#!/usr/bin/env python3
"""Cross-check the common rigid limit of LOCK, WMS-Rot, and SPFIT."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from matrix_rovib import (
    NativeRotorParameters,
    RotationalSection,
    SpinHyperfineModel,
    parse_calpgm_fit,
    read_calpgm_parameters,
    solve_spin_hyperfine_rotor,
)
from matrix_rovib.wmsrot import (
    WMSRotSimulationOptions,
    load_wmsrot_reference_engine,
    simulate_wmsrot_spectrum,
)


TRUTH = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
START = (9700.0, 6200.0, 3900.0)


def _key(row):
    return tuple(int(row[name]) for name in ("Jl", "Ka_l", "Kc_l", "Ju", "Ka_u", "Kc_u"))


def _assigned_lines():
    solved = solve_spin_hyperfine_rotor(
        TRUTH, SpinHyperfineModel(), n_values=(0, 1, 2, 3)
    )
    levels = {
        (level.N, level.Ka, level.Kc): level.energy_MHz
        for block in solved.blocks
        for level in block.levels
    }
    rows = []
    for lower, lower_energy in levels.items():
        for upper, upper_energy in levels.items():
            frequency = upper_energy - lower_energy
            if upper[0] == lower[0] + 1 and 0.0 < frequency < 100_000.0:
                rows.append((*upper, *lower, frequency))
    # Thirty well-conditioned assigned lines are sufficient to determine A/B/C
    # while keeping the external-engine example quick and transparent.
    return rows[:30]


def _write_spfit_deck(work: Path, observations) -> None:
    parameter_text = f"""LOCK rigid cross benchmark
   3   {len(observations)}   8    0    1.0000E-12    1.0000E+09    1.0000E+00 1.0000000000
s   1   1   0  10   0   1   1   3         0     -1
        10000  {START[0]:.15E} 1.00000000E+004 /A
        20000  {START[1]:.15E} 1.00000000E+004 /B
        30000  {START[2]:.15E} 1.00000000E+004 /C
"""
    lines = []
    for *quantum, frequency in observations:
        prefix = "".join(f"{value:3d}" for value in quantum)
        lines.append(prefix + " " * (36 - len(prefix)) + f"{frequency:16.6f}{0.001:12.6f}")
    (work / "rigid.par").write_text(parameter_text, encoding="utf-8")
    (work / "rigid.lin").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_spfit(executable: Path, observations):
    with tempfile.TemporaryDirectory(prefix="matrix-lock-rigid-") as directory:
        work = Path(directory)
        _write_spfit_deck(work, observations)
        environment = dict(os.environ)
        environment.setdefault("SPECNAME", str(executable.parent) + os.sep)
        completed = subprocess.run(
            [str(executable), "rigid"],
            cwd=work,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120.0,
        )
        if completed.returncode:
            raise RuntimeError(f"SPFIT failed ({completed.returncode}): {completed.stdout[-2000:]}")
        result = parse_calpgm_fit(work / "rigid.fit")
        result["final_parameter_file"] = read_calpgm_parameters(work / "rigid.par")
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spfit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spfit = args.spfit.expanduser().resolve()
    if not spfit.is_file():
        raise FileNotFoundError(spfit)

    section = RotationalSection(
        rotor_type="asymmetric",
        representation="Ir",
        watson_reduction="S",
        temperature_K=10.0,
        A_MHz=TRUTH.A_MHz,
        B_MHz=TRUTH.B_MHz,
        C_MHz=TRUTH.C_MHz,
        dipole_debye=(1.0, 1.0, 1.0),
    )
    options = WMSRotSimulationOptions(j_min=0, j_max=3, intensity_cut=0.0)
    lock_rows = simulate_wmsrot_spectrum(section, options=options)
    wms_rows = simulate_wmsrot_spectrum(
        section, options=options, engine=load_wmsrot_reference_engine()
    ).to_dict("records")
    lock_by_assignment = {_key(row): float(row["Frequency (MHz)"]) for row in lock_rows}
    wms_by_assignment = {_key(row): float(row["Frequency (MHz)"]) for row in wms_rows}
    common = sorted(set(lock_by_assignment).intersection(wms_by_assignment))
    differences = [lock_by_assignment[key] - wms_by_assignment[key] for key in common]

    observations = _assigned_lines()
    spfit_result = _run_spfit(spfit, observations)
    fitted = {
        item["label"]: item
        for item in spfit_result["final_parameter_file"]["parameters"]
    }
    recovered = {name: float(fitted[name]["value"]) for name in ("A", "B", "C")}
    constant_errors = {
        name: recovered[name] - truth
        for name, truth in zip(("A", "B", "C"), (TRUTH.A_MHz, TRUTH.B_MHz, TRUTH.C_MHz))
    }
    maximum_wms_difference = max((abs(value) for value in differences), default=0.0)
    maximum_constant_error = max(abs(value) for value in constant_errors.values())
    passed = (
        len(common) >= 10
        and maximum_wms_difference < 1.0e-7
        and maximum_constant_error < 1.0e-6
        and float(spfit_result["rms_residual_MHz"]) < 1.0e-6
    )
    report = {
        "schema": "matrix.lock.cross_rigid.v1",
        "purpose": "common numerical rigid-rotor limit; generated noise-free lines",
        "experimental_validation": False,
        "constants_MHz": {"A": TRUTH.A_MHz, "B": TRUTH.B_MHz, "C": TRUTH.C_MHz},
        "distortion_and_spin_terms": "all zero",
        "lock_wms_rot": {
            "lock_catalog_lines": len(lock_rows),
            "wms_rot_catalog_lines": len(wms_rows),
            "common_assigned_lines": len(common),
            "maximum_absolute_frequency_difference_MHz": maximum_wms_difference,
            "rms_frequency_difference_MHz": (
                sum(value * value for value in differences) / len(differences)
            ) ** 0.5,
        },
        "spfit": {
            "source": "CALPGM/SPFIT external executable",
            "executable_sha256": hashlib.sha256(spfit.read_bytes()).hexdigest(),
            "generated_observations": len(observations),
            "initial_constants_MHz": dict(zip(("A", "B", "C"), START)),
            "fitted_constants_MHz": recovered,
            "fitted_minus_truth_MHz": constant_errors,
            "rms_residual_MHz": float(spfit_result["rms_residual_MHz"]),
        },
        "acceptance": {
            "minimum_common_lock_wms_lines": 10,
            "maximum_lock_wms_difference_MHz": 1.0e-7,
            "maximum_spfit_constant_error_MHz": 1.0e-6,
            "maximum_spfit_rms_MHz": 1.0e-6,
            "passed": passed,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"LOCK/WMS common={len(common)}, max |delta|={maximum_wms_difference:.3e} MHz; "
        f"SPFIT rms={spfit_result['rms_residual_MHz']:.3e} MHz; passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
