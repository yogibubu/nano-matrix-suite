#!/usr/bin/env python3
"""Build and validate a reproducible five- or six-ring ZAFF field."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZaffAnharmonicPointRequest,
    ZaffAnharmonicTerm,
    ZaffForceField,
    ZaffSonicRuntime,
    attach_zaff_coupled_terms,
    build_zaff_anharmonic_plan,
    build_zaff_local_sonic_definition,
    cartesian_gradient_to_internal,
    cartesian_hessian_to_internal,
    ring_puckering_charts_from_anharmonic_model,
    save_force_field,
)
from matrix_chem import read_enriched_xyz  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_fchk,
    read_gaussian_log_cartesian_hessian,
    read_gaussian_point_result,
)
from matrix_smith import evaluate_gic_values  # noqa: E402
from matrix_architect.ring_puckering import (  # noqa: E402
    ZaffRingPuckeringSurface,
    _surface_basis_jets,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("landmark_scan", type=Path)
    parser.add_argument("radial_scan", type=Path)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--ring-index", type=int, default=0)
    parser.add_argument("--molecule-label")
    parser.add_argument("--method-label")
    parser.add_argument("--spherical-harmonic-degree", type=int, default=2)
    parser.add_argument("--inverse-radial-order-count", type=int, default=1)
    parser.add_argument("--energy-weight", type=float, default=10.0)
    parser.add_argument("--gradient-weight", type=float, default=0.15)
    parser.add_argument("--hessian-weight", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=0)
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_point(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    request_path = directory / str(record["request"])
    request = ZaffAnharmonicPointRequest.from_dict(
        json.loads(request_path.read_text(encoding="utf-8"))
    )
    log_path = request_path.parent / f"{request.point_id}.log"
    result = read_gaussian_point_result(log_path)
    if result.gradient_hartree_per_bohr is None:
        raise ValueError(f"missing Gaussian gradient in {log_path}")
    try:
        hessian = read_gaussian_log_cartesian_hessian(log_path)
        hessian_path = log_path
    except ValueError:
        hessian_path = log_path.with_suffix(".fchk")
        hessian = read_gaussian_fchk(hessian_path).to_hessian_input().cartesian_hessian
    return {
        "request": request,
        "request_path": request_path,
        "log_path": log_path,
        "hessian_path": hessian_path,
        "energy": float(result.energy_hartree),
        "gradient": np.asarray(result.gradient_hartree_per_bohr, dtype=float),
        "hessian": np.asarray(hessian, dtype=float),
    }


def _atom_typing(source: Path, definition: Any, coordinate: Any) -> dict[str, Any]:
    text = source.read_text(encoding="utf-8")
    synthons: dict[int, dict[str, Any]] = {}
    in_synthons = False
    for line in text.splitlines():
        if line == "#SYNTHONS":
            in_synthons = True
            continue
        if in_synthons and line.startswith("#"):
            break
        fields = line.split()
        if in_synthons and len(fields) >= 11 and fields[0].isdigit():
            atom = int(fields[0])
            synthons[atom] = {
                "element": fields[1],
                "zeff": float(fields[2]),
                "charge": float(fields[3]),
                "covalency": float(fields[4]),
                "delocalization": float(fields[5]),
                "strain": float(fields[6]),
                "sigma_index": float(fields[7]),
                "pi_index": float(fields[8]),
                "pi_pi_index": float(fields[9]),
                "signature": fields[10],
            }
    atom_classes: dict[int, int] = {}
    in_classes = False
    for line in text.splitlines():
        if line == "[ATOM_CLASSES]":
            in_classes = True
            continue
        if in_classes and (line.startswith("[") or line.startswith("#")):
            break
        fields = line.split()
        if in_classes and len(fields) == 2 and fields[0].isdigit() and fields[1].startswith("ATOMS="):
            class_id = int(fields[0])
            for atom in fields[1].split("=", 1)[1].split(","):
                atom_classes[int(atom)] = class_id

    primitives = {primitive.identifier: primitive for primitive in definition.primitives}
    support = []
    support_atoms: set[int] = set()
    for primitive_id, coefficient in coordinate.coefficients:
        primitive = primitives[primitive_id]
        atoms = [int(value) for value in primitive.atoms]
        support_atoms.update(atoms)
        support.append(
            {
                "primitive": primitive_id,
                "function": primitive.function,
                "atoms_one_based": atoms,
                "coefficient": float(coefficient),
            }
        )
    return {
        "source": "ORACLE_CONTINUOUS_SYNTHON_DESCRIPTORS_AND_LOCAL_ATOM_CLASSES",
        "local_sonic_support": support,
        "atoms": {
            str(atom): {
                "atom_class": atom_classes.get(atom),
                "synthon": synthons.get(atom),
            }
            for atom in sorted(support_atoms)
        },
        "transfer_policy": (
            "share only after matching element, local atom class, continuous synthon "
            "descriptor distance, primitive function and ring role"
        ),
    }


def _coupled_record(
    fit: dict[str, Any],
    ring_indices: tuple[int, int, int],
    typing: dict[str, Any],
    *,
    molecule_label: str,
    method_label: str,
    landmark_hessian_count: int,
) -> dict[str, Any]:
    compact = fit["compact_global_fit"]
    return {
        "schema": "matrix.zaff.coupled_term.v1",
        "identifier": f"{molecule_label}-{fit['coordinate_identifier']}-team-plus-ring-phases",
        "coordinate_indices_zero_based": {
            "valence": int(fit["coordinate_index"]),
            "ring_components": list(ring_indices),
        },
        "potential": dict(compact["potential"]),
        "selection": {
            "status": "PRELIMINARY_MIXED_HESSIAN_SCREEN",
            "method": method_label,
            "landmark_hessian_count": landmark_hessian_count,
            "relative_mixed_block_residual_rmse": float(compact["relative_residual_rmse"]),
            "threshold": 0.20,
            "design_rank": int(compact["design_rank"]),
            "parameter_count": int(compact["parameter_count"]),
            "condition_number": float(compact["condition_number"]),
        },
        "typing": typing,
        "runtime_embedding": {
            "reference_energy_gradient_hessian": "SUBTRACTED_ANALYTICALLY",
            "added_by_coupled_kernel": "OFF_REFERENCE_TEAM_PLUS_PHASE_RESPONSE",
            "double_counting": False,
        },
    }


def _fit_ring_correction_surface(
    chart: Any,
    native_components: list[np.ndarray],
    energy_residuals: list[float],
    gradient_residuals: list[np.ndarray],
    hessian_residuals: list[np.ndarray | None],
    reference_components: np.ndarray,
    *,
    spherical_harmonic_degree: int,
    inverse_radial_order_count: int,
    energy_weight: float,
    gradient_weight: float,
    hessian_weight: float,
) -> ZaffRingPuckeringSurface:
    """Fit the beyond-harmonic RPck correction, not the full local surface."""

    from scipy.optimize import lsq_linear

    radial_scale = max(float(np.linalg.norm(reference_components)), 0.1)
    beta = 1.0 / radial_scale**2
    reference_jets = _surface_basis_jets(
        reference_components,
        chart,
        basis_kind="INVERSE_RADIAL_SPHERICAL_HARMONICS",
        polynomial_degree=spherical_harmonic_degree,
        radial_scale=radial_scale,
        confinement_beta=beta,
        inverse_radial_order_count=inverse_radial_order_count,
    )
    rows = []
    targets = []
    if min(energy_weight, gradient_weight, hessian_weight) <= 0.0:
        raise ValueError("ring-surface E/G/H weights must be positive")
    component_count = len(reference_components)
    for values, energy, gradient, hessian in zip(
        native_components,
        energy_residuals,
        gradient_residuals,
        hessian_residuals,
        strict=True,
    ):
        jets = _surface_basis_jets(
            values,
            chart,
            basis_kind="INVERSE_RADIAL_SPHERICAL_HARMONICS",
            polynomial_degree=spherical_harmonic_degree,
            radial_scale=radial_scale,
            confinement_beta=beta,
            inverse_radial_order_count=inverse_radial_order_count,
        )
        delta = np.asarray(values) - reference_components
        rows.append(
            [
                energy_weight
                * (
                    jet.value
                    - origin.value
                    - float(origin.gradient @ delta)
                    - 0.5 * float(delta @ origin.hessian @ delta)
                )
                for jet, origin in zip(jets, reference_jets, strict=True)
            ]
        )
        targets.append(energy_weight * float(energy))
        for component in range(component_count):
            rows.append(
                [
                    gradient_weight
                    * float(
                        jet.gradient[component]
                        - origin.gradient[component]
                        - origin.hessian[component] @ delta
                    )
                    for jet, origin in zip(jets, reference_jets, strict=True)
                ]
            )
            targets.append(gradient_weight * float(gradient[component]))
        if hessian is not None:
            for left in range(component_count):
                for right in range(left, component_count):
                    rows.append(
                        [
                            hessian_weight
                            * float(jet.hessian[left, right] - origin.hessian[left, right])
                            for jet, origin in zip(jets, reference_jets, strict=True)
                        ]
                    )
                    targets.append(hessian_weight * float(hessian[left, right]))
    design = np.asarray(rows, dtype=float)
    target = np.asarray(targets, dtype=float)
    lower = np.full(design.shape[1], -np.inf)
    upper = np.full(design.shape[1], np.inf)
    lower[0] = 0.0
    coefficients = lsq_linear(design, target, bounds=(lower, upper), lsmr_tol="auto").x
    residual = design @ coefficients - target
    return ZaffRingPuckeringSurface(
        chart=chart,
        reference_components=tuple(float(value) for value in reference_components),
        coefficients_hartree=tuple(float(value) for value in coefficients),
        fit_rmse_hartree=float(np.sqrt(np.mean(residual**2))),
        maximum_residual_hartree=float(np.max(np.abs(residual))),
        fit_gradient_rmse_hartree_per_radian=float(
            np.sqrt(np.mean(residual**2)) / gradient_weight
        ),
        gradient_observation_weight_radian=gradient_weight,
        basis_kind="INVERSE_RADIAL_SPHERICAL_HARMONICS",
        polynomial_degree=spherical_harmonic_degree,
        enforced_symmetry_number=1,
        radial_scale=radial_scale,
        confinement_beta=beta,
        inverse_radial_order_count=inverse_radial_order_count,
    )


def _errors(prediction: Any, point: dict[str, Any], anchor_energy: float) -> dict[str, float]:
    gradient_delta = np.asarray(prediction.gradient_hartree_per_bohr) - point["gradient"]
    hessian_delta = np.asarray(prediction.hessian_hartree_per_bohr2) - point["hessian"]
    hessian_norm = float(np.linalg.norm(point["hessian"]))
    return {
        "relative_energy_error_kcal_mol": float(
            (prediction.energy_hartree - (point["energy"] - anchor_energy)) * 627.5094740631
        ),
        "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient_delta**2))),
        "gradient_max_hartree_per_bohr": float(np.max(np.abs(gradient_delta))),
        "hessian_rms_hartree_per_bohr2": float(np.sqrt(np.mean(hessian_delta**2))),
        "hessian_relative_frobenius": float(
            np.linalg.norm(hessian_delta) / max(hessian_norm, 1.0e-30)
        ),
        "hessian_max_hartree_per_bohr2": float(np.max(np.abs(hessian_delta))),
    }


def main() -> int:
    args = _parser().parse_args()
    directory = args.landmark_scan.resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    default_fit = directory / "mixed_fit_diagnostic.json"
    fit_path = args.fit.resolve() if args.fit is not None else default_fit.resolve()
    fit_payload = (
        json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.is_file() else None
    )
    source = Path(str(manifest["source_xyzin"])).resolve()
    geometry = read_enriched_xyz(source)
    definition, definition_audit = build_zaff_local_sonic_definition(source)
    points = [_read_point(directory, record) for record in manifest["points"]]
    radial_directory = args.radial_scan.resolve()
    radial_manifest = json.loads(
        (radial_directory / "manifest.json").read_text(encoding="utf-8")
    )
    radial_points = []
    for record in radial_manifest["points"]:
        request_path = radial_directory / str(record["request"])
        response_path = radial_directory / str(record["response"])
        request = ZaffAnharmonicPointRequest.from_dict(
            json.loads(request_path.read_text(encoding="utf-8"))
        )
        response = json.loads(response_path.read_text(encoding="utf-8"))
        log_path = request_path.parent / f"{request.point_id}.log"
        correlated = read_gaussian_point_result(log_path)
        radial_points.append(
            {
                "request": request,
                "request_path": request_path,
                "log_path": log_path,
                "hessian_path": None,
                "energy": float(correlated.energy_hartree),
                "gradient": np.asarray(
                    response["cartesian_gradient_hartree_per_bohr"], dtype=float
                ),
                "hessian": None,
            }
        )
    anchor = min(points, key=lambda point: point["energy"])
    reference_coordinates = np.asarray(anchor["request"].coordinates_angstrom, dtype=float)
    plan = build_zaff_anharmonic_plan(definition, reference_coordinates)
    molecule_label = str(args.molecule_label or source.stem).replace(" ", "-")
    method_label = str(args.method_label or manifest.get("route", "UNSPECIFIED_QM_METHOD"))
    internal_hessian, transform_audit = cartesian_hessian_to_internal(
        definition,
        reference_coordinates,
        anchor["gradient"],
        anchor["hessian"],
        b_derivative_workers=args.workers,
    )
    internal_gradient = cartesian_gradient_to_internal(
        definition, reference_coordinates, anchor["gradient"]
    )
    surface_points = [*points, *radial_points]
    point_internal_gradients = [
        cartesian_gradient_to_internal(
            definition,
            np.asarray(point["request"].coordinates_angstrom, dtype=float),
            point["gradient"],
        )
        for point in surface_points
    ]
    point_internal_hessians = [
        (
            None
            if point["hessian"] is None
            else cartesian_hessian_to_internal(
                definition,
                np.asarray(point["request"].coordinates_angstrom, dtype=float),
                point["gradient"],
                point["hessian"],
                b_derivative_workers=args.workers,
            )[0]
        )
        for point in surface_points
    ]
    charts = ring_puckering_charts_from_anharmonic_model(plan)
    if args.ring_index < 0 or args.ring_index >= len(charts):
        raise ValueError("ring index is outside the frozen SONIC ring charts")
    chart = charts[args.ring_index]
    chart_indices = np.asarray(chart.source_coordinate_indices, dtype=int)
    point_values = [
        np.asarray(
            evaluate_gic_values(
                definition,
                coordinates_angstrom=np.asarray(
                    point["request"].coordinates_angstrom, dtype=float
                ),
            ),
            dtype=float,
        )
        for point in surface_points
    ]
    native_components = [values[chart_indices] for values in point_values]
    anchor_components = np.asarray(
        evaluate_gic_values(definition, coordinates_angstrom=reference_coordinates),
        dtype=float,
    )[chart_indices]
    reference_values = np.asarray(
        evaluate_gic_values(definition, coordinates_angstrom=reference_coordinates),
        dtype=float,
    )
    energy_residuals = []
    gradient_residuals = []
    hessian_residuals = []
    for point, values, point_gradient, point_hessian in zip(
        surface_points,
        point_values,
        point_internal_gradients,
        point_internal_hessians,
        strict=True,
    ):
        displacement = values - reference_values
        base_energy = float(
            internal_gradient @ displacement
            + 0.5 * displacement @ internal_hessian @ displacement
        )
        base_gradient = internal_gradient + internal_hessian @ displacement
        energy_residuals.append(float(point["energy"] - anchor["energy"] - base_energy))
        gradient_residuals.append(point_gradient[chart_indices] - base_gradient[chart_indices])
        hessian_residuals.append(
            None
            if point_hessian is None
            else point_hessian[np.ix_(chart_indices, chart_indices)]
            - internal_hessian[np.ix_(chart_indices, chart_indices)]
        )
    ring_surface = _fit_ring_correction_surface(
        chart,
        native_components,
        energy_residuals,
        gradient_residuals,
        hessian_residuals,
        anchor_components,
        spherical_harmonic_degree=args.spherical_harmonic_degree,
        inverse_radial_order_count=args.inverse_radial_order_count,
        energy_weight=args.energy_weight,
        gradient_weight=args.gradient_weight,
        hessian_weight=args.hessian_weight,
    )
    terms = tuple(
        ZaffAnharmonicTerm(
            coordinate_index=coordinate.index,
            coordinate_identifier=coordinate.identifier,
            family=coordinate.family,
            functional_form="LOCAL_TAYLOR_QM_HESSIAN_ONLY",
            quadratic=float(internal_hessian[coordinate.index, coordinate.index]),
            cubic=0.0,
            quartic=0.0,
            parameters={"source": f"{method_label} analytic Cartesian Hessian"},
            acquisition_point_ids=(anchor["request"].point_id,),
        )
        for coordinate in plan.coordinates
    )
    base_model = replace(
        plan,
        terms=terms,
        linear_gradient_internal=internal_gradient,
        quadratic_matrix=internal_hessian,
        quadratic_matrix_directed=internal_hessian,
        harmonic_reciprocity_audit={
            "policy": "ANALYTIC_CARTESIAN_HESSIAN_TRANSFORM",
            **dict(transform_audit),
        },
        semidiagonal_cubic_i_j_j=np.zeros_like(internal_hessian),
        ring_puckering_surfaces=(ring_surface,),
        status="COMPILED",
    )
    ring_indices = tuple(int(value) for value in chart.source_coordinate_indices)
    if fit_payload is not None and tuple(
        int(value) for value in fit_payload["ring_component_indices"]
    ) != ring_indices:
        raise ValueError("TEAM+ fit ring components differ from the selected ring chart")
    selected = [
        fit
        for fit in (() if fit_payload is None else fit_payload["fits"])
        if bool(fit["compact_global_fit"]["promotion_recommended"])
    ]
    if selected and len(ring_indices) != 3:
        raise ValueError(
            "serialized two-phase TEAM+ couplings require a six-ring; five-rings "
            "use the directly periodic RPck surface without this optional screen"
        )
    coupled = tuple(
        _coupled_record(
            fit,
            ring_indices,
            _atom_typing(source, definition, definition.gics[int(fit["coordinate_index"])]),
            molecule_label=molecule_label,
            method_label=method_label,
            landmark_hessian_count=len(points),
        )
        for fit in selected
    )
    metadata = {
        "source_xyzin": str(source),
        "source_xyzin_sha256": _sha256(source),
        "molecule_label": molecule_label,
        "ring_size": chart.ring_size,
        "puckering_dimension": len(ring_indices),
        "qm_method": method_label,
        "qm_reference_point": anchor["request"].point_id,
        "qm_reference_log": str(anchor["log_path"]),
        "qm_reference_hessian": str(anchor["hessian_path"]),
        "radial_energy_gradient_scan": str(radial_directory),
        "vertical_nonstationary_reference": True,
        "local_sonic_definition_audit": dict(definition_audit),
        "team_plus_fit": None if fit_payload is None else str(fit_path),
        "team_plus_screened_term_count": len(coupled),
        "ring_surface": {
            "basis": ring_surface.basis_kind,
            "spherical_harmonic_degree": ring_surface.polynomial_degree,
            "inverse_radial_order_count": ring_surface.inverse_radial_order_count,
            "confinement": "Q^2*exp(beta*Q^2)",
            "coefficient_count": len(ring_surface.coefficients_hartree),
            "fit_observation_weights": {
                "energy": args.energy_weight,
                "internal_gradient": args.gradient_weight,
                "internal_hessian": args.hessian_weight,
            },
            "fit_energy_rmse_hartree": ring_surface.fit_rmse_hartree,
            "native_component_unit": ring_surface.native_component_unit,
            "fit_gradient_rmse_hartree_per_native_unit": (
                ring_surface.fit_gradient_rmse_hartree_per_native_unit
            ),
        },
        "promotion_status": "CANDIDATE_REQUIRES_COMPLETE_FIELD_VALIDATION",
    }
    base_field = ZaffForceField(
        atoms=tuple(geometry.atoms),
        reference_coordinates_angstrom=reference_coordinates,
        energy_reference_hartree=0.0,
        gradient_reference_hartree_per_bohr=anchor["gradient"],
        hessian_hartree_per_bohr2=anchor["hessian"],
        coordinate_contract={
            "selected_basis": "SONIC_LOCAL",
            "reference": "VERTICAL_QM_LANDMARK",
            "ring_components": list(ring_indices),
        },
        metadata=metadata,
        anharmonic_model=base_model,
    )
    base_runtime = ZaffSonicRuntime(base_field, source)
    base_predictions = []
    for point in points:
        coordinates = np.asarray(point["request"].coordinates_angstrom, dtype=float)
        base_predictions.append(
            base_runtime.evaluate(
                coordinates, include_hessian=True, b_derivative_workers=args.workers
            )
        )
    metrics = (
        "gradient_rms_hartree_per_bohr",
        "hessian_relative_frobenius",
    )
    subset_audits = []
    for count in range(1, len(coupled) + 1):
        for indices in combinations(range(len(coupled)), count):
            records = tuple(coupled[index] for index in indices)
            candidate_model = attach_zaff_coupled_terms(base_model, *records)
            candidate_runtime = ZaffSonicRuntime(
                replace(base_field, anharmonic_model=candidate_model), source
            )
            candidate_errors = []
            for point in points:
                coordinates = np.asarray(point["request"].coordinates_angstrom, dtype=float)
                prediction = candidate_runtime.evaluate(
                    coordinates, include_hessian=True, b_derivative_workers=args.workers
                )
                candidate_errors.append(_errors(prediction, point, anchor["energy"]))
            nonreference_indices = [
                index
                for index, point in enumerate(points)
                if point["request"].point_id != anchor["request"].point_id
            ]
            improvement = {
                metric: float(
                    np.mean(
                        [
                            _errors(base_predictions[index], points[index], anchor["energy"])[
                                metric
                            ]
                            for index in nonreference_indices
                        ]
                    )
                    - np.mean(
                        [candidate_errors[index][metric] for index in nonreference_indices]
                    )
                )
                for metric in metrics
            }
            subset_audits.append(
                {
                    "term_indices": list(indices),
                    "terms": [record["identifier"] for record in records],
                    "mean_nonreference_improvement": improvement,
                    "passes_joint_gradient_hessian_gate": all(
                        value > 0.0 for value in improvement.values()
                    ),
                    "point_errors": candidate_errors,
                }
            )
    accepted = [audit for audit in subset_audits if audit["passes_joint_gradient_hessian_gate"]]
    chosen = (
        max(
            accepted,
            key=lambda audit: sum(audit["mean_nonreference_improvement"].values()),
        )
        if accepted
        else None
    )
    active_records = (
        () if chosen is None else tuple(coupled[index] for index in chosen["term_indices"])
    )
    active_model = attach_zaff_coupled_terms(base_model, *active_records)
    promotion_status = (
        "PROMOTED_FOR_SOURCE_MOLECULE_ONLY_REQUIRES_INTERMOLECULAR_TRANSFER_TESTS"
        if active_records
        else "RING_SURFACE_COMPILED_NO_TEAM_TERMS_SCREENED"
        if not coupled
        else "TEAM_TERMS_NOT_PROMOTED_FULL_FIELD_VALIDATION_FAILED"
    )
    final_metadata = dict(base_field.metadata)
    final_metadata.update(
        {
            "promotion_status": promotion_status,
            "team_plus_active_term_count": len(active_records),
            "team_plus_active_terms": [record["identifier"] for record in active_records],
            "team_plus_rejected_terms": [
                record["identifier"] for record in coupled if record not in active_records
            ],
        }
    )
    final_field = replace(
        base_field, anharmonic_model=active_model, metadata=final_metadata
    )
    field_path = save_force_field(args.field.resolve(), final_field)
    active_errors = (
        [
            _errors(prediction, point, anchor["energy"])
            for prediction, point in zip(base_predictions, points, strict=True)
        ]
        if chosen is None
        else chosen["point_errors"]
    )
    point_records = [
        {
            "point_id": point["request"].point_id,
            "relative_qm_energy_kcal_mol": float(
                (point["energy"] - anchor["energy"]) * 627.5094740631
            ),
            "base_ring_surface": _errors(base_prediction, point, anchor["energy"]),
            "selected_team_plus_field": active_error,
        }
        for point, base_prediction, active_error in zip(
            points, base_predictions, active_errors, strict=True
        )
    ]
    validation = {
        "schema": "matrix.zaff.ring_force_field_validation.v1",
        "field": str(field_path),
        "molecule_label": molecule_label,
        "ring_size": chart.ring_size,
        "puckering_dimension": len(ring_indices),
        "method": method_label,
        "reference_point": anchor["request"].point_id,
        "landmark_count": len(points),
        "hessian_count": len(points),
        "team_plus_screened_terms": [record["identifier"] for record in coupled],
        "team_plus_active_terms": [record["identifier"] for record in active_records],
        "promotion_status": promotion_status,
        "subset_screen": subset_audits,
        "points": point_records,
        "scope": (
            "source-molecule validation only; transfer requires additional molecules with "
            "matching ORACLE atom/synthon, bond/angle and ring-role types"
        ),
    }
    args.validation.resolve().write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
