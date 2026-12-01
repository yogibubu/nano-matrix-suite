#!/usr/bin/env python3
"""Compare the glycine ZAFF normal QFF with a Gaussian Freq=Anharm reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZaffSonicTaylorRuntime,
    evaluate_promoted_k_ssbb,
    identify_local_symmetric_stretch_bend_pairs,
    load_force_field,
)
from matrix_chem import BOHR_TO_ANGSTROM, Structure  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    hessian_input_from_gaussian_fchk,
    read_gaussian_reduced_normal_qff,
)
from matrix_gf import cartesian_normal_modes_from_hessian  # noqa: E402
from matrix_smith import build_gic_b_matrix, evaluate_gic_values  # noqa: E402
from matrix_vpt2_vci import (  # noqa: E402
    NormalModeQFFFitConfig,
    compare_reduced_normal_qff,
    fit_normal_mode_qff,
    fit_normal_mode_qff_from_zaff,
    write_indexed_qff,
    write_normal_mode_qff_result,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xyzin", type=Path, required=True)
    parser.add_argument("--zaff", type=Path, required=True)
    parser.add_argument("--gaussian-log", type=Path, required=True)
    parser.add_argument("--gaussian-fchk", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--two-mode-quartic",
        type=Path,
        help="optional targeted XH2 K_ssbb report to promote before projection",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gaussian = read_gaussian_reduced_normal_qff(args.gaussian_log)
    force_field = load_force_field(args.zaff)
    runtime = ZaffSonicTaylorRuntime(force_field, args.xyzin)
    masses = np.asarray(
        Structure(
            list(force_field.atoms),
            [tuple(row) for row in force_field.reference_coordinates_angstrom],
        ).mass_isotope,
        dtype=float,
    )
    zaff_modes = cartesian_normal_modes_from_hessian(
        runtime.harmonic_cartesian_hessian_hartree_per_bohr2,
        masses,
        force_field.reference_coordinates_angstrom / BOHR_TO_ANGSTROM,
        source="ARCHITECT/ZAFF",
    )
    fit_config = NormalModeQFFFitConfig(holdout_pairs=4, workers=args.workers)
    promoted_metadata: dict[str, object] = {
        "enabled": False,
        "terms": {},
        "source": None,
    }
    baseline_fit = None
    targeted_pairs: tuple[object, ...] = ()
    if args.two_mode_quartic is None:
        fit = fit_normal_mode_qff_from_zaff(
            args.xyzin,
            args.zaff,
            config=fit_config,
        )
    else:
        targeted = json.loads(args.two_mode_quartic.read_text(encoding="utf-8"))
        coefficients = {
            str(row["pair_identifier"]): float(
                row["K_ssbb_hartree_per_angstrom2_radian2"]
            )
            for row in targeted["fits"]
            if bool(row.get("promotion", {}).get("recommended", True))
        }
        rejected = {
            str(row["pair_identifier"]): str("insufficient_gradient_signal")
            for row in targeted["fits"]
            if not bool(row.get("promotion", {}).get("recommended", True))
        }
        pairs = identify_local_symmetric_stretch_bend_pairs(
            runtime.definition, force_field.atoms
        )
        targeted_pairs = pairs
        known = {pair.identifier for pair in pairs}
        unknown = sorted(set(coefficients) - known)
        if unknown:
            raise ValueError(f"targeted K_ssbb report has unknown local pairs: {unknown}")

        def evaluate(coordinates: np.ndarray) -> tuple[float, np.ndarray]:
            base = runtime.evaluate(coordinates)
            values = np.asarray(
                evaluate_gic_values(runtime.definition, coordinates_angstrom=coordinates),
                dtype=float,
            )
            displacement = values - runtime.reference_values
            displacement[runtime.periodic] = (
                displacement[runtime.periodic] + np.pi
            ) % (2.0 * np.pi) - np.pi
            correction = evaluate_promoted_k_ssbb(displacement, pairs, coefficients)
            b_matrix = np.asarray(
                build_gic_b_matrix(
                    runtime.definition, coordinates_angstrom=coordinates
                ).rows,
                dtype=float,
            )
            correction_gradient_bohr = BOHR_TO_ANGSTROM * (
                b_matrix.T @ correction.gradient_internal
            )
            return (
                float(base.energy_hartree + correction.energy_hartree),
                np.asarray(base.gradient_hartree_per_bohr, dtype=float)
                + correction_gradient_bohr,
            )

        fit = fit_normal_mode_qff(
            reference_coordinates_angstrom=force_field.reference_coordinates_angstrom,
            frequencies_cm=zaff_modes.frequencies_cm,
            eigenvalues=zaff_modes.eigenvalues,
            mass_weighted_modes=zaff_modes.mass_weighted_modes,
            masses_amu=masses,
            evaluator=evaluate,
            config=fit_config,
            source="ARCHITECT/ZAFF_LOCAL_SONIC_TAYLOR_PLUS_TARGETED_K_SSBB",
        )
        baseline_fit = fit_normal_mode_qff_from_zaff(
            args.xyzin,
            args.zaff,
            config=fit_config,
        )
        promoted_metadata = {
            "enabled": True,
            "terms": coefficients,
            "unpromoted_terms": rejected,
            "source": str(args.two_mode_quartic),
            "hessians": 0,
            "gradient_points_per_pair": 4,
        }
    gaussian_input = hessian_input_from_gaussian_fchk(args.gaussian_fchk)
    gaussian_modes = cartesian_normal_modes_from_hessian(
        gaussian_input.cartesian_hessian,
        gaussian_input.masses_amu,
        gaussian_input.cartesian_coordinates_bohr,
        source="Gaussian Freq=Anharm",
    )
    overlaps = np.einsum(
        "ijk,ijk->i", zaff_modes.mass_weighted_modes, gaussian_modes.mass_weighted_modes
    )
    if np.any(np.abs(overlaps) < 0.8):
        raise ValueError(f"normal-mode order is not preserved; minimum overlap={np.min(np.abs(overlaps))}")
    signs = np.where(overlaps < 0.0, -1.0, 1.0)
    report = compare_reduced_normal_qff(
        fit.force_field,
        gaussian.cubic_cm,
        gaussian.quartic_cm,
        reference_frequencies_cm=np.asarray(gaussian.harmonic_frequencies_cm),
        reference_to_candidate_signs=signs,
    )
    if baseline_fit is not None:
        baseline_report = compare_reduced_normal_qff(
            baseline_fit.force_field,
            gaussian.cubic_cm,
            gaussian.quartic_cm,
            reference_frequencies_cm=np.asarray(gaussian.harmonic_frequencies_cm),
            reference_to_candidate_signs=signs,
        )
        q_per_dimensionless = runtime.reference_b_matrix_per_angstrom @ (
            fit.displacement_bohr_per_dimensionless * BOHR_TO_ANGSTROM
        )
        dominant_rows: list[dict[str, object]] = []
        promoted_terms = dict(promoted_metadata["terms"])
        for pair in targeted_pairs:
            stretch_projection = np.asarray(pair.stretch_direction) @ q_per_dimensionless
            bend_projection = q_per_dimensionless[pair.bend_coordinate_index]
            stretch_mode = int(np.argmax(np.abs(stretch_projection)))
            bend_mode = int(np.argmax(np.abs(bend_projection)))
            indices = tuple(sorted((stretch_mode, stretch_mode, bend_mode, bend_mode)))
            gauge = float(np.prod(signs[list(indices)]))
            reference_value = float(gaussian.quartic_cm.get(indices, 0.0) * gauge)
            baseline_value = float(baseline_fit.force_field.quartic_cm[indices])
            corrected_value = float(fit.force_field.quartic_cm[indices])
            dominant_rows.append(
                {
                    "pair_identifier": pair.identifier,
                    "promoted": pair.identifier in promoted_terms,
                    "bend_mode_one_based": bend_mode + 1,
                    "symmetric_stretch_mode_one_based": stretch_mode + 1,
                    "indices_zero_based": list(indices),
                    "reference_K_iijj_cm-1": reference_value,
                    "baseline_K_iijj_cm-1": baseline_value,
                    "corrected_K_iijj_cm-1": corrected_value,
                    "baseline_absolute_error_cm-1": abs(baseline_value - reference_value),
                    "corrected_absolute_error_cm-1": abs(corrected_value - reference_value),
                    "reference_direct_fundamental_contribution_cm-1": (
                        reference_value / 8.0
                    ),
                    "corrected_direct_fundamental_contribution_cm-1": (
                        corrected_value / 8.0
                    ),
                }
            )
        promoted_metadata["baseline_semidiagonal_quartic"] = baseline_report[
            "semidiagonal_quartic"
        ]
        promoted_metadata["dominant_normal_mode_pairs"] = dominant_rows
    report.update(
        {
            "schema": "matrix.architect.gaussian_normal_qff_comparison.v1",
            "method": "B3LYP/6-31+G(d) GD3BJ",
            "mode_overlap_minimum_absolute": float(np.min(np.abs(overlaps))),
            "mode_overlap_rms_deviation_from_unity": float(
                np.sqrt(np.mean((np.abs(overlaps) - 1.0) ** 2))
            ),
            "gaussian_printed_cubic_terms": len(gaussian.cubic_cm),
            "gaussian_printed_quartic_terms": len(gaussian.quartic_cm),
            "mode_gauge_signs_reference_to_candidate": signs.tolist(),
            "fit_diagnostics": fit.diagnostics.to_dict(),
            "targeted_local_symmetric_stretch_bend_quartics": promoted_metadata,
        }
    )
    write_indexed_qff(fit, args.out_dir / "zaff_normal_mode.qff")
    write_normal_mode_qff_result(fit, args.out_dir / "zaff_normal_mode_fit.json")
    target = args.out_dir / "gaussian_anharmonic_comparison.json"
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
