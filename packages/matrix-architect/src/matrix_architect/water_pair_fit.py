"""Water-referenced fitting of selected nonbonded pairs from saved E/G data.

The host provides its unchanged remainder after subtracting the original
selected pair. ZAFF owns scalar evaluation and ARCHITECT's existing constrained
linear solver owns coefficient determination. No electronic acquisition,
automatic change of radial family, or solvent--solvent refit occurs here.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import socket

import numpy as np

from matrix_qm.surface_fit import (
    ArchitectLinearConstraint, ArchitectLinearFitProblem, fit_architect_linear_surface,
)
from matrix_zaff.radial import (
    SignedInversePowerPotential, inverse_distance_potential_from_jets,
    signed_radial_from_fit_record,
)
from matrix_zaff.radial_shape import audit_signed_radial_shape
from matrix_zaff.selected_pair import pair_parameter_id


def _row(problem, point, order):
    radius = float(point["pair_distance_bohr"])
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("positive finite selected-pair distances are required")
    powers = np.asarray(problem["powers"], dtype=float)
    values = (float(problem["reference_bohr"]) / radius) ** powers
    return values if order == 0 else -powers * values / radius


def _target(point, factor, order):
    suffix = "energy_hartree" if order == 0 else "gradient_hartree_bohr"
    value = factor * float(point["QM_" + suffix]) - float(point["remainder_" + suffix])
    if order:
        jacobian = float(point["pair_derivative_along_scan"])
        if not np.isfinite(jacobian) or abs(jacobian) < 1e-8:
            raise ValueError("the scan must resolve the selected-pair radial derivative")
        value /= jacobian
    if not np.isfinite(value):
        raise ValueError("finite quantum and fixed-remainder observations are required")
    return value


def fit_water_referenced_pair(problem: dict) -> dict:
    """Fit only the declared radial support and immutable retained geometries.

    Quantum gradients are derivatives along the physical scan coordinate.
    The geometric Jacobian converts them to the selected pair distance. The
    fixed remainder includes all Coulomb terms, which must not be fitted again.
    Optional exact minimum constraints must originate from retained data only.
    """
    if problem.get("schema") != "matrix.architect.water_pair_fit.problem.v1":
        raise ValueError("unsupported water-referenced pair request")
    if problem.get("units") != {"energy": "hartree", "distance": "bohr"}:
        raise ValueError("water pair fits require explicit hartree/bohr units")
    if socket.getfqdn() != problem["compute_host"]:
        raise ValueError("run the fit on its declared remote compute host")
    depths = np.asarray([problem["water_QM_depth_hartree"],
                         problem["water_MM_depth_hartree"]], dtype=float)
    if not np.isfinite(depths).all() or np.any(depths <= 0):
        raise ValueError("water reference depths must be finite and positive")
    factor = float(depths[1] / depths[0])
    parent = SignedInversePowerPotential(**problem["parent"])
    if parent.asymptote != 0.0:
        raise ValueError("a nonbonded pair must have a zero dissociation limit")
    powers = tuple(float(p) for p in problem["powers"])
    reference = float(problem["reference_bohr"])
    SignedInversePowerPotential(reference, 0.0, powers, (0.0,) * len(powers))
    if len(set(powers)) != len(powers):
        raise ValueError("merge duplicate radial powers before fitting")
    retained = problem["training"]
    controls = problem["controls"]
    if not retained or not controls:
        raise ValueError("both retained and independent control geometries are required")
    ids = [point["id"] for point in retained + controls]
    if len(set(ids)) != len(ids):
        raise ValueError("training and control identities must remain disjoint")
    radii = [float(p["pair_distance_bohr"]) for p in retained + controls]
    if len(set(radii)) != len(radii):
        raise ValueError("the same radial geometry cannot enter both roles")
    labels = tuple(f"power_{p:g}" for p in powers)
    matrix, observed, names, weights = [], [], [], []
    energy_limit = float(problem["energy_tolerance_hartree"])
    gradient_limit = float(problem["gradient_tolerance_hartree_bohr"])
    if not 0 < energy_limit <= 1e-4 or not 0 < gradient_limit <= 1e-4:
        raise ValueError("the existing 1e-4 energy and gradient gates cannot be weakened")
    for point in retained:
        for order, limit in [(0, energy_limit), (1, gradient_limit)]:
            matrix.append(_row(problem, point, order))
            observed.append(_target(point, factor, order))
            names.append(f"{point['id']}:{order}")
            weights.append(1.0 / limit**2)
    radial_result = None
    constraints = []
    for point in problem.get("minimum_constraints", []):
        if not point["source_training_ids"] or not set(point["source_training_ids"]).issubset({p["id"] for p in retained}):
            raise ValueError("minimum constraints cannot import control observations")
        for order in [0, 1]:
            constraints.append(ArchitectLinearConstraint(
                f"minimum:{order}", dict(zip(labels, _row(problem, point, order))),
                _target(point, factor, order)))
    piecewise = problem.get("representation") == "C2_inverse_distance"
    shape_record = None
    if piecewise:
        # This is the same conservative radial reconstruction used by the
        # demonstrated contact-field procedure. Only retained E/G rows enter
        # its curvature construction; excluded values are opened afterwards.
        from .contact_scan import ContactScanResponse

        derived = problem.get("minimum_constraints", [])
        ordered = sorted(retained + derived, key=lambda p: p["pair_distance_bohr"])
        if np.any(np.diff([p["pair_distance_bohr"] for p in ordered]) <= 1e-12):
            raise ValueError("a derived constraint must not duplicate an observed radial node")
        angstrom_to_bohr = 1.8897261254578281
        radii = np.array([p["pair_distance_bohr"] for p in ordered], dtype=float)
        energies = np.array([_target(p, factor, 0) for p in ordered])
        gradients = np.array([_target(p, factor, 1) for p in ordered])
        response = ContactScanResponse(
            radii/angstrom_to_bohr, energies, gradients*angstrom_to_bohr,
            np.zeros((len(radii), 1)), np.zeros(len(radii), dtype=int), coordinate="inverse")
        _, _, second = response.jets(radii/angstrom_to_bohr, np.zeros((len(radii), 1)))
        curvature = second[:, 0, 0]/angstrom_to_bohr**2
        c6 = -sum(c*parent.reference**6 for p, c in zip(parent.powers, parent.coefficients) if p == 6)
        if c6 < 0:
            raise ValueError("the inherited pair dispersion tail must be nonnegative")
        potential = inverse_distance_potential_from_jets(
            reference, radii, np.column_stack((energies, gradients, curvature)),
            dissociation_energy=0.0, c6=c6)
        replacement_record = asdict(potential)
        # The complete dimer contains the fixed remainder. An effective
        # component is not required to be a single isolated physical well;
        # qualify the composed dimer separately on its declared radial path.
        fd_error = 0.0
        for point in ordered + controls:
            radius = float(point["pair_distance_bohr"])
            if radius-1e-5 <= min(radii):
                continue
            numeric = (potential.energy(radius+1e-5)-potential.energy(radius-1e-5))/2e-5
            fd_error = max(fd_error, abs(numeric-potential.derivative(radius, 1)))
        shape_record = dict(accepted=fd_error <= 1e-6,
            scope="C2 selected component on the acquired radial interval and inherited long-range tail",
            minimum_qualified_pair_distance_bohr=float(min(radii)),
            asymptote_hartree=0.0, inherited_c6_hartree_bohr6=c6,
            scalar_force_fd_max_hartree_bohr=fd_error,
            short_range_extrapolation="rejected by the resident radial owner",
            composed_host_minimum_requires_separate_check=True)
        fit_record = dict(owner="matrix_architect.contact_scan.ContactScanResponse",
            runtime="matrix_zaff.radial.inverse_distance_potential_from_jets",
            retained_ids=[p["id"] for p in retained], coordinate="inverse_distance",
            derived_minimum_constraints=[dict(id=p["id"],
                source_training_ids=p["source_training_ids"]) for p in derived],
            curvature_source="retained radial derivatives only")
    elif "radial_selection_ids" in problem:
        # Delegate support selection, anchored evaluation and global shape
        # qualification to the existing ARCHITECT owner, not another solver.
        from .radial_fit import fit_signed_radial_surface

        selected = set(problem["radial_selection_ids"])
        retained_ids = {p["id"] for p in retained}
        if not selected or not selected < retained_ids:
            raise ValueError("radial selection must be a strict subset of retained geometries")
        if not set(problem["reference_jet_source_training_ids"]) <= retained_ids - selected:
            raise ValueError("reference jets must originate from radial training geometries")

        def radial_rows(points):
            return [dict(id=p["id"], distance=p["pair_distance_bohr"],
                         energy=_target(p, factor, 0), gradient=_target(p, factor, 1))
                    for p in points]

        radial_parent = asdict(parent)
        if parent.reference != reference:
            radial_parent.update(reference=reference, coefficients=[
                c*(parent.reference/reference)**p for c, p in zip(parent.coefficients, parent.powers)])
        request = dict(schema="matrix.architect.signed_radial_fit.problem.v1",
            units=problem["units"], parent=radial_parent,
            reference_derivatives=problem["reference_pair_jet_hartree"],
            training=radial_rows([p for p in retained if p["id"] not in selected]),
            selection=radial_rows([p for p in retained if p["id"] in selected]),
            holdout=radial_rows(controls), settings=problem["radial_settings"])
        # The established owner uses the original 1e-4 gates. Reject any
        # request that attempts to weaken them through the nested settings.
        if (float(request["settings"]["energy_tolerance"]) > energy_limit or
                float(request["settings"]["gradient_tolerance"]) > gradient_limit):
            raise ValueError("radial-owner tolerances cannot weaken the declared gates")
        radial_result = fit_signed_radial_surface(request)
        if not radial_result["accepted"]:
            return dict(schema="matrix.architect.water_pair_fit.result.v1", accepted=False,
                reason="existing_radial_owner_rejected_candidate", radial_fit=radial_result,
                water_energy_factor=factor, site_index=int(problem["site_index"]),
                new_electronic_jobs=0, water_water_changed=False, charges_changed=False)
        potential = signed_radial_from_fit_record(radial_result)
        fit_record = radial_result
        signed = potential.as_signed_inverse_power() if hasattr(potential, "as_signed_inverse_power") else potential
        replacement_record = asdict(signed)
    else:
        fit = fit_architect_linear_surface(ArchitectLinearFitProblem(
            labels, np.asarray(matrix), np.asarray(observed), tuple(names),
            base_weights=np.asarray(weights), constraints=tuple(constraints)))
        potential = SignedInversePowerPotential(reference, 0.0, powers, tuple(fit.coefficients))
        replacement_record = asdict(potential)
        fit_record = fit.to_dict()
    statistics = {}
    for role, points in [("training", retained), ("controls", controls)]:
        error = []
        for point in points:
            r = float(point["pair_distance_bohr"])
            e = potential.derivative(r) - _target(point, factor, 0)
            # Qualify the physical scan derivative rather than dividing its gate
            # by a small geometric projection onto the selected site--site pair.
            g = (potential.derivative(r, 1) - _target(point, factor, 1)) * float(point["pair_derivative_along_scan"])
            error.append(dict(id=point["id"], energy_hartree=e, gradient_hartree_bohr=g))
        statistics[role] = dict(count=len(points), rows=error,
            energy_max_hartree=max(abs(e["energy_hartree"]) for e in error),
            gradient_max_hartree_bohr=max(abs(e["gradient_hartree_bohr"]) for e in error))
    shape = shape_record if shape_record is not None else audit_signed_radial_shape(potential)
    accepted = bool(shape["accepted"] and all(
        s["energy_max_hartree"] <= energy_limit and
        s["gradient_max_hartree_bohr"] <= gradient_limit for s in statistics.values()))
    result = dict(schema="matrix.architect.water_pair_fit.result.v1", accepted=accepted,
        site_index=int(problem["site_index"]), parent=asdict(parent), replacement=replacement_record,
        units=problem["units"], water_energy_factor=factor, statistics=statistics, shape=shape,
        fit=fit_record, training_ids=[p["id"] for p in retained],
        control_ids=[p["id"] for p in controls], new_electronic_jobs=0,
        water_water_changed=False, charges_changed=False,
        distance_rule="direct QM radial minimum; no water-derived distance translation",
        input_provenance=problem.get("input_provenance", {}))
    if radial_result is not None:
        result["replacement_evaluation"] = radial_result
    if piecewise:
        result["replacement_kind"] = "piecewise_inverse_distance"
        result["qualification_scope"] = "saved one-dimensional contact channel; not an unrestricted MD validation"
    result["parameter_id"] = pair_parameter_id(result)
    return result


def run_water_pair_fit(request_path):
    """Saved-data KeyMaker owner; never launches an electronic calculation."""
    source = Path(request_path).resolve()
    problem = json.loads(source.read_text())
    if "keymaker_protocol_sha256" in problem:
        from matrix_core import resolve_keymaker_protocol

        protocol = resolve_keymaker_protocol("water-referenced-pair-fit.v1")
        if problem["keymaker_protocol_sha256"] != protocol.sha256:
            raise ValueError("the frozen KeyMaker pair-fit protocol changed")
    result = fit_water_referenced_pair(problem)
    if result["accepted"] and "runtime_validation" in problem:
        from .water_pair_validation import qualify_water_pair_host

        evidence = qualify_water_pair_host(result, problem["runtime_validation"])
        result["runtime_qualification"] = evidence
        result["accepted"] = bool(evidence["passed"])
    return result
