#!/usr/bin/env python3
"""Fit pole-safe TEAM+ valence--(PhiP1,PhiP2) terms from Gaussian Hessians."""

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
    ZaffAnharmonicPointRequest,
    ZaffTeamPlusValenceRingPhasePotential,
    build_zaff_local_sonic_definition,
    cartesian_gradient_to_internal,
    cartesian_hessian_to_internal,
    fit_team_plus_ring_phase_from_mixed_hessians,
    ring_puckering_charts_from_anharmonic_model,
    build_zaff_anharmonic_plan,
)
from matrix_chem import read_enriched_xyz  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_fchk,
    read_gaussian_log_cartesian_hessian,
    read_gaussian_point_result,
)
from matrix_smith import evaluate_gic_values  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ring-index", type=int, default=0)
    parser.add_argument("--valence-index", action="append", type=int)
    parser.add_argument("--b-derivative-workers", type=int, default=0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    directory = args.scan_directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    source = Path(str(manifest["source_xyzin"])).resolve()
    geometry = read_enriched_xyz(source)
    definition, definition_audit = build_zaff_local_sonic_definition(source)
    anharmonic = build_zaff_anharmonic_plan(
        definition, np.asarray(geometry.coordinates_angstrom, dtype=float)
    )
    charts = ring_puckering_charts_from_anharmonic_model(anharmonic)
    if args.ring_index < 0 or args.ring_index >= len(charts):
        raise ValueError("ring index is outside the available RPck charts")
    chart = charts[args.ring_index]
    ring_indices = np.asarray(chart.source_coordinate_indices, dtype=int)
    reference_values = evaluate_gic_values(
        definition, coordinates_angstrom=np.asarray(geometry.coordinates_angstrom, dtype=float)
    )
    selected_valences = (
        tuple(args.valence_index)
        if args.valence_index
        else tuple(
            index
            for index, coordinate in enumerate(definition.gics)
            if any(
                token in str(coordinate.family).upper() for token in ("STRETCH", "BEND", "ANGLE")
            )
            and index not in set(ring_indices.tolist())
        )
    )
    if not selected_valences:
        raise ValueError("no bond or angle SONIC was selected for TEAM+ fitting")

    points = []
    internal_gradients = []
    internal_hessians = []
    energies = []
    point_audits = []
    for record in manifest["points"]:
        request_path = directory / str(record["request"])
        request = ZaffAnharmonicPointRequest.from_dict(
            json.loads(request_path.read_text(encoding="utf-8"))
        )
        log_path = request_path.parent / f"{request.point_id}.log"
        if not log_path.is_file():
            raise FileNotFoundError(f"missing completed Gaussian log: {log_path}")
        point = read_gaussian_point_result(log_path)
        if not point.normal_termination or point.gradient_hartree_per_bohr is None:
            raise ValueError(f"incomplete Gaussian frequency job: {log_path}")
        try:
            cartesian_hessian = read_gaussian_log_cartesian_hessian(log_path)
            hessian_source = log_path.name
        except ValueError:
            fchk_path = log_path.with_suffix(".fchk")
            if not fchk_path.is_file():
                raise
            cartesian_hessian = read_gaussian_fchk(
                fchk_path
            ).to_hessian_input().cartesian_hessian
            hessian_source = fchk_path.name
        internal, audit = cartesian_hessian_to_internal(
            definition,
            request.coordinates_angstrom,
            point.gradient_hartree_per_bohr,
            cartesian_hessian,
            b_derivative_workers=args.b_derivative_workers,
        )
        internal_gradient = cartesian_gradient_to_internal(
            definition,
            request.coordinates_angstrom,
            point.gradient_hartree_per_bohr,
        )
        values = evaluate_gic_values(definition, coordinates_angstrom=request.coordinates_angstrom)
        points.append(np.asarray(values, dtype=float)[ring_indices])
        internal_gradients.append(internal_gradient)
        internal_hessians.append(internal)
        energies.append(point.energy_hartree)
        point_audits.append(
            {
                "identifier": request.point_id,
                "log": str(log_path.relative_to(directory)),
                "hessian_source": hessian_source,
                "energy_hartree": point.energy_hartree,
                "native_components": points[-1].tolist(),
                **dict(audit),
            }
        )

    fits = []
    for valence_index in selected_valences:
        if valence_index < 0 or valence_index >= len(definition.gics):
            raise ValueError(
                f"valence coordinate index is outside the SONIC basis: {valence_index}"
            )
        coordinate = definition.gics[valence_index]
        fit = fit_team_plus_ring_phase_from_mixed_hessians(
            reference_valence=float(reference_values[valence_index]),
            reference_components=np.asarray(reference_values)[ring_indices],
            native_components=points,
            mixed_valence_native_hessians=[
                hessian[valence_index, ring_indices] for hessian in internal_hessians
            ],
            valence_kind=("BOND" if "STRETCH" in str(coordinate.family).upper() else "ANGLE"),
            chair_sign=chart.chair_sign,
        )
        compact_fit = _fit_compact_valence_phase(
            reference_valence=float(reference_values[valence_index]),
            reference_components=np.asarray(reference_values)[ring_indices],
            native_components=points,
            valence_gradients=[gradient[valence_index] for gradient in internal_gradients],
            mixed_hessians=[
                hessian[valence_index, ring_indices] for hessian in internal_hessians
            ],
            valence_kind=(
                "BOND" if "STRETCH" in str(coordinate.family).upper() else "ANGLE"
            ),
            chair_sign=chart.chair_sign,
        )
        fits.append(
            {
                "coordinate_index": valence_index,
                "coordinate_identifier": coordinate.name,
                "coordinate_family": coordinate.family,
                "design_rank": fit.design_rank,
                "coefficient_count": fit.coefficient_count,
                "observation_count": fit.observation_count,
                "identifiable": fit.identifiable,
                "residual_rmse": fit.residual_rmse,
                "singular_values": list(fit.singular_values),
                "potential": fit.potential.to_dict(),
                "compact_global_fit": compact_fit,
            }
        )

    zero = min(energies)
    phase_information = _phase_information_audit(
        reference_components=np.asarray(reference_values)[ring_indices],
        native_components=points,
        chair_sign=chart.chair_sign,
    )
    payload = {
        "schema": "matrix.zaff.team_plus_ring_phase_fit.v1",
        "method": manifest["route"],
        "source_scan": str(directory),
        "definition_audit": dict(definition_audit),
        "ring_component_indices": ring_indices.tolist(),
        "ring_component_names": list(chart.source_coordinate_names),
        "phase_coordinates": {
            "phi1": "ATAN2(RPck2,RPck1)",
            "phi2": "ATAN2(SQRT(RPck1^2+RPck2^2),chair_sign*RPck3)",
        },
        "phase_information_audit": phase_information,
        "points": [
            {**audit, "relative_energy_hartree": energy - zero}
            for audit, energy in zip(point_audits, energies, strict=True)
        ],
        "fits": fits,
        "all_fits_identifiable": all(item["identifiable"] for item in fits),
        "all_compact_fits_identifiable": all(
            item["compact_global_fit"]["identifiable"] for item in fits
        ),
    }
    args.output.resolve().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "point_count": len(points),
                "fit_count": len(fits),
                "all_fits_identifiable": payload["all_fits_identifiable"],
                "all_compact_fits_identifiable": payload[
                    "all_compact_fits_identifiable"
                ],
            },
            indent=2,
        )
    )
    return 0


def _phase_information_audit(
    *,
    reference_components: np.ndarray,
    native_components: list[np.ndarray],
    chair_sign: float,
) -> dict[str, object]:
    columns = []
    for coefficients in np.eye(9):
        potential = ZaffTeamPlusValenceRingPhasePotential(
            reference_valence=1.0,
            reference_components=tuple(float(value) for value in reference_components),
            polar_coefficients=tuple(float(value) for value in coefficients[:3]),
            azimuth_cosine_coefficients=tuple(float(value) for value in coefficients[3:6]),
            azimuth_sine_coefficients=tuple(float(value) for value in coefficients[6:]),
            valence_kind="BOND",
            chair_sign=chair_sign,
        )
        columns.append(
            np.concatenate(
                [
                    np.concatenate(
                        (
                            (potential.derivatives(1.0, point).gradient[0],),
                            potential.derivatives(1.0, point).hessian[0, 1:],
                        )
                    )
                    for point in native_components
                ]
            )
        )
    design = np.column_stack(columns)
    singular_values = np.linalg.svd(design, compute_uv=False)
    leading = float(singular_values[0])
    effective_rank = int(np.count_nonzero(singular_values > leading * 1.0e-8))
    mathematical_rank = int(np.count_nonzero(singular_values > leading * 1.0e-11))
    recommended_indices = (0, 1, 2, 3, 4, 6, 7)
    recommended = design[:, recommended_indices]
    recommended_singular = np.linalg.svd(recommended, compute_uv=False)
    return {
        "observables_per_geometry": ["valence_gradient", "three_mixed_hessian_elements"],
        "design_shape": list(design.shape),
        "coefficient_count": design.shape[1],
        "mathematical_rank_rcond_1e-11": mathematical_rank,
        "effective_rank_rcond_1e-8": effective_rank,
        "condition_number": float(singular_values[0] / singular_values[-1]),
        "singular_values": [float(value) for value in singular_values],
        "promotion_policy": "TSVD_EFFECTIVE_RANK_OR_REMOVE_LEAST_OBSERVABLE_HARMONIC",
        "recommended_compact_basis": [
            "cos(PhiP2)",
            "cos(2*PhiP2)",
            "cos(3*PhiP2)",
            "sin(PhiP2)*cos(PhiP1)",
            "sin(PhiP2)^2*cos(2*PhiP1)",
            "sin(PhiP2)*sin(PhiP1)",
            "sin(PhiP2)^2*sin(2*PhiP1)",
        ],
        "recommended_compact_rank": int(
            np.count_nonzero(recommended_singular > recommended_singular[0] * 1.0e-8)
        ),
        "recommended_compact_condition_number": float(
            recommended_singular[0] / recommended_singular[-1]
        ),
        "fixed_zero_coefficients": ["azimuth_cosine_order_3", "azimuth_sine_order_3"],
        "additional_hessians_required": False,
    }


def _fit_compact_valence_phase(
    *,
    reference_valence: float,
    reference_components: np.ndarray,
    native_components: list[np.ndarray],
    valence_gradients: list[float],
    mixed_hessians: list[np.ndarray],
    valence_kind: str,
    chair_sign: float,
) -> dict[str, object]:
    del reference_components
    active_indices = (0, 1, 2, 3, 7)
    anchor_components = np.asarray(native_components[-1], dtype=float)
    anchor_gradient = float(valence_gradients[-1])
    anchor_hessian = np.asarray(mixed_hessians[-1], dtype=float)
    phase_columns = []
    for coefficient_index in active_indices:
        coefficients = np.eye(9)[coefficient_index]
        potential = ZaffTeamPlusValenceRingPhasePotential(
            reference_valence=reference_valence,
            reference_components=tuple(float(value) for value in anchor_components),
            polar_coefficients=tuple(float(value) for value in coefficients[:3]),
            azimuth_cosine_coefficients=tuple(float(value) for value in coefficients[3:6]),
            azimuth_sine_coefficients=tuple(float(value) for value in coefficients[6:]),
            valence_kind=valence_kind,
            chair_sign=chair_sign,
        )
        anchor = potential.derivatives(reference_valence, anchor_components)
        phase_columns.append(
            np.concatenate(
                [
                    np.concatenate(
                        (
                            (
                                potential.derivatives(reference_valence, point).gradient[0]
                                - anchor.gradient[0],
                            ),
                            potential.derivatives(reference_valence, point).hessian[0, 1:]
                            - anchor.hessian[0, 1:],
                        )
                    )
                    for point in native_components[:-1]
                ]
            )
        )
    phase_design = np.column_stack(phase_columns)
    target = []
    for _point, gradient, hessian in zip(
        native_components[:-1], valence_gradients[:-1], mixed_hessians[:-1], strict=True
    ):
        target.append(float(gradient) - anchor_gradient)
        for component in range(3):
            target.append(float(hessian[component]) - anchor_hessian[component])
    design = phase_design
    coefficients, _residuals, rank, singular_values = np.linalg.lstsq(
        design, np.asarray(target), rcond=1.0e-10
    )
    residual = design @ coefficients - np.asarray(target)
    target_rms = float(np.sqrt(np.mean(np.asarray(target) ** 2)))
    residual_rmse = float(np.sqrt(np.mean(residual**2)))
    phase_coefficients = np.zeros(9)
    phase_coefficients[np.asarray(active_indices)] = coefficients
    potential = ZaffTeamPlusValenceRingPhasePotential(
        reference_valence=reference_valence,
        reference_components=tuple(float(value) for value in anchor_components),
        polar_coefficients=tuple(float(value) for value in phase_coefficients[:3]),
        azimuth_cosine_coefficients=tuple(float(value) for value in phase_coefficients[3:6]),
        azimuth_sine_coefficients=tuple(float(value) for value in phase_coefficients[6:]),
        valence_kind=valence_kind,
        chair_sign=chair_sign,
    )
    return {
        "schema": "matrix.zaff.team_plus_ring_phase_compact_fit.v1",
        "identifiable": int(rank) == design.shape[1],
        "design_rank": int(rank),
        "parameter_count": design.shape[1],
        "observation_count": design.shape[0],
        "condition_number": float(singular_values[0] / singular_values[-1]),
        "target_rms": target_rms,
        "residual_rmse": residual_rmse,
        "relative_residual_rmse": residual_rmse / max(target_rms, 1.0e-30),
        "promotion_recommended": residual_rmse / max(target_rms, 1.0e-30) <= 0.20,
        "maximum_residual": float(np.max(np.abs(residual))),
        "reference_anchor": "LAST_POINT_LOWEST_CHAIR",
        "reference_native_components": anchor_components.tolist(),
        "active_phase_coefficients": [
            "polar_1",
            "polar_2",
            "polar_3",
            "azimuth_cosine_1",
            "azimuth_sine_2",
        ],
        "fixed_zero_coefficients": [
            "azimuth_cosine_2",
            "azimuth_cosine_3",
            "azimuth_sine_1",
            "azimuth_sine_3",
        ],
        "potential": potential.to_dict(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
