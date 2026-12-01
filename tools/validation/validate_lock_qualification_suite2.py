#!/usr/bin/env python3
"""Run the second LOCK spin/hyperfine qualification suite."""

from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import (  # noqa: E402
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    NuclearSpinSpinCoupling,
    SpinHyperfineModel,
    cartesian_rank2_spherical,
    coupled_nuclear_spin_paths,
    diagonalize_rotor,
    solve_spin_hyperfine_rotor,
    spin_hyperfine_native_available,
    spin_hyperfine_transitions,
)


DEFAULT_OUTPUT = ROOT / "docs/reports/lock_qualification_suite2_20261015.json"
PARAMETERS = NativeRotorParameters(10_000.0, 6_000.0, 4_000.0)


def all_energies(result):
    return np.sort(np.concatenate([block.energies_MHz for block in result.blocks]))


def six(tensor):
    return tuple(float(tensor[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))


def model():
    nuclei = (
        NuclearSpin("A", 2, (2.0, -1.0, -1.0, 0.2, 0.1, -0.1)),
        NuclearSpin("B", 1, fermi_contact_MHz=3.0),
        NuclearSpin("C", 3, (1.5, -0.4, -1.1, -0.1, 0.3, 0.2)),
    )
    pairs = (
        NuclearSpinSpinCoupling("A", "B", 0.4),
        NuclearSpinSpinCoupling("A", "C", -0.2),
        NuclearSpinSpinCoupling("B", "C", 0.1),
    )
    return SpinHyperfineModel(
        nuclei=nuclei,
        electron=ElectronSpin(
            two_S=2,
            isotropic_spin_rotation_MHz=12.0,
            zero_field_splitting_tensor_MHz=(-1.0, -1.0, 2.0, 0.2, 0.1, -0.1),
        ),
        nuclear_spin_spin=pairs,
    )


def exact_s_one_case():
    gamma = 10.0
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(electron=ElectronSpin(two_S=2, isotropic_spin_rotation_MHz=gamma)),
        n_values=(1,),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    parent = diagonalize_rotor(PARAMETERS, 1).energies_MHz
    error = max(
        float(np.max(np.abs(block.energies_MHz - parent - shift)))
        for block, shift in zip(result.blocks, (-20.0, -10.0, 10.0), strict=True)
    )
    return {"status": "pass" if error < 5.0e-10 else "fail", "maximum_error_MHz": error}


def rotational_covariance_case():
    rotor = NativeRotorParameters(6_000.0, 6_000.0, 6_000.0)
    tensor = np.asarray(((2.0, 0.2, 0.3), (0.2, -0.5, 0.4), (0.3, 0.4, -1.5)))
    rotation = np.roll(np.eye(3), 1, axis=0)
    spectra, norms = [], []
    for value in (tensor, rotation @ tensor @ rotation.T):
        components = six(value)
        norms.append(sum(abs(x) ** 2 for x in cartesian_rank2_spherical(components).values()))
        spectra.append(
            all_energies(
                solve_spin_hyperfine_rotor(
                    rotor,
                    SpinHyperfineModel(
                        electron=ElectronSpin(two_S=2, zero_field_splitting_tensor_MHz=components)
                    ),
                    n_values=(0, 1, 2),
                    assembly_backend="python",
                    diagonalizer_backend="numpy",
                )
            )
        )
    error = float(np.max(np.abs(spectra[0] - spectra[1])))
    norm_error = abs(norms[0] - norms[1])
    return {
        "status": "pass" if error < 5.0e-10 and norm_error < 5.0e-13 else "fail",
        "maximum_spectral_error_MHz": error,
        "spherical_norm_error": norm_error,
    }


def coupling_order_and_intensity_case():
    reference_model = model()
    reordered_model = SpinHyperfineModel(
        nuclei=(reference_model.nuclei[2], reference_model.nuclei[0], reference_model.nuclei[1]),
        electron=reference_model.electron,
        nuclear_spin_spin=reference_model.nuclear_spin_spin,
    )
    results = [
        solve_spin_hyperfine_rotor(
            PARAMETERS,
            candidate,
            n_values=(0, 1),
            assembly_backend="python",
            diagonalizer_backend="numpy",
        )
        for candidate in (reference_model, reordered_model)
    ]
    spectral_error = float(np.max(np.abs(all_energies(results[0]) - all_energies(results[1]))))
    strengths = [
        sum(line.line_strength_D2 for line in spin_hyperfine_transitions(result, (1.0, 0.0, 0.0)))
        for result in results
    ]
    strength_error = abs(strengths[0] - strengths[1])
    return {
        "status": "pass" if spectral_error < 5.0e-10 and strength_error < 5.0e-12 else "fail",
        "maximum_spectral_error_MHz": spectral_error,
        "transition_strength_sum_D2": strengths,
        "transition_strength_sum_error_D2": strength_error,
    }


def equivalent_spin_case():
    multiplicities = Counter(path[-1] for path in coupled_nuclear_spin_paths((1, 1, 1)))
    dimension = sum((two_I + 1) * count for two_I, count in multiplicities.items())
    return {
        "status": "pass" if multiplicities == {1: 2, 3: 1} and dimension == 8 else "fail",
        "multiplicity_by_two_I": {str(key): value for key, value in sorted(multiplicities.items())},
        "recovered_product_space_dimension": dimension,
    }


def backend_case():
    candidate = model()
    timings = {}
    spectra = {}
    for backend in ("python", "compiled"):
        samples = []
        result = None
        for _ in range(5):
            start = time.perf_counter()
            result = solve_spin_hyperfine_rotor(
                PARAMETERS,
                candidate,
                n_values=(0, 1, 2),
                assembly_backend=backend,
                diagonalizer_backend="numpy",
            )
            samples.append(time.perf_counter() - start)
        timings[backend] = statistics.median(samples[1:])
        spectra[backend] = all_energies(result)
    error = float(np.max(np.abs(spectra["python"] - spectra["compiled"])))
    speedup = timings["python"] / timings["compiled"]
    return {
        "status": "pass" if error < 1.0e-9 else "fail",
        "maximum_eigenvalue_error_MHz": error,
        "median_wall_seconds": timings,
        "compiled_end_to_end_speedup": speedup,
        "performance_target_5x_met": speedup >= 5.0,
        "note": "The timing includes cached angular algebra and dense diagonalization; it is recorded, not used as a scientific-correctness gate.",
    }


def build_report():
    cases = {
        "S_one_exact_case_b_limit": exact_s_one_case(),
        "rank2_ZFS_rotational_covariance": rotational_covariance_case(),
        "three_nucleus_coupling_order_and_intensity_sum": coupling_order_and_intensity_case(),
        "three_equivalent_spin_half_multiplicity": equivalent_spin_case(),
        "compiled_python_parity_and_timing": backend_case(),
    }
    return {
        "schema": "matrix.lock.qualification_suite2.v1",
        "status": "pass" if all(case["status"] == "pass" for case in cases.values()) else "fail",
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "compiled_extension_available": spin_hyperfine_native_available(),
        "cases": cases,
        "remaining_scope": {
            "exchange_symmetry_filtering": "requires a molecular permutation-inversion symmetry contract; multiplicity completeness is qualified here",
            "sparse_matrix_free_spin_solver": "not yet implemented; dense and compiled dense paths are qualified here",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(args.check and report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
