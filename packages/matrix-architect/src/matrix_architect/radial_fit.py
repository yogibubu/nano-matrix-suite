"""Automatic residual fitting and numerical promotion of ZAFF radial fields.

Uses the shared matrix-qm constrained solver.  Training determines coefficients;
selection determines the smallest passing *tested nested* support.  Holdout
data are opened once after selection and can reject, never retune, that field.
No QM program, molecule name or fixed chemical exponent enters this tool.
"""

from __future__ import annotations

from dataclasses import asdict
from math import comb, factorial, isfinite
from typing import Mapping

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import LinearConstraint, linprog, minimize

from matrix_qm.surface_fit import (
    ArchitectLinearConstraint, ArchitectLinearFitProblem, fit_architect_linear_surface,
)
from matrix_zaff.radial import (
    AnchoredSignedInversePowerPotential, SignedInversePowerPotential, signed_radial_from_fit_record,
)
from matrix_zaff.radial_shape import audit_signed_radial_shape

RADIAL_FIT_PROBLEM_SCHEMA = "matrix.architect.signed_radial_fit.problem.v1"
RADIAL_FIT_RESULT_SCHEMA = "matrix.architect.signed_radial_fit.result.v1"


def _field(payload):
    return SignedInversePowerPotential(
        float(payload["reference"]), float(payload["asymptote"]),
        tuple(payload["powers"]), tuple(payload["coefficients"]))


def radial_potential_from_fit_result(payload: Mapping):
    """Load only a promoted component, using its cancellation-safe evaluator."""
    return signed_radial_from_fit_record(payload)


def _records(rows, name):
    result = []
    for index, row in enumerate(rows):
        record = {"id": str(row.get("id", f"{name}_{index}")),
                  "distance": float(row["distance"])}
        if not isfinite(record["distance"]) or record["distance"] <= 0:
            raise ValueError("radial observation distances must be finite and positive")
        for key in ("energy", "gradient"):
            if key in row:
                record[key] = float(row[key])
                if not isfinite(record[key]):
                    raise ValueError("radial observations must be finite")
        if not any(key in record for key in ("energy", "gradient")):
            raise ValueError("each radial point requires energy or radial gradient")
        result.append(record)
    return result


def radial_fit_metrics(potential, records):
    """Energy and force errors in the declared units; force = -gradient."""
    result = {}
    for key, order in (("energy", 0), ("gradient", 1)):
        errors = [potential.derivative(row["distance"], order)-row[key]
                  for row in records if key in row]
        result[key] = {"count": len(errors),
            "rms": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "maximum": float(np.max(np.abs(errors))) if errors else None}
    return result


def radial_fit_summary(report: Mapping) -> dict:
    """Compact acceptance evidence, separating local, sampled and global checks.

    This is a view of an existing fit, not another fitting or acceptance step.
    Rejected holdouts and absent holdouts must remain distinguishable.
    """
    selected = report.get("selected_candidate")
    candidate = report["candidates"][selected] if selected is not None else {}
    shape = candidate.get("shape", {})
    diagnostics = candidate.get("diagnostics", {})
    field = report.get("field") or {}
    relative_error = candidate.get("relative_jet_error")
    if field and relative_error is None:
        runtime = (_field(field) if not report.get("anchored_evaluation") else
            AnchoredSignedInversePowerPotential(
                _field(report["anchored_evaluation"]["parent"]),
                report["anchored_evaluation"]["decay"],
                tuple(report["anchored_evaluation"]["amplitudes"])))
        parent = _field(report["parent"])
        relative_error = max(abs(runtime.derivative(parent.reference,j)-value)/
            max(abs(value),abs(parent.asymptote)/parent.reference**j,1e-12)
            for j,value in enumerate(report["reference_derivatives"]))
    return {
        "schema": "matrix.architect.signed_radial_summary.v1",
        "accepted": bool(report["accepted"]),
        "reasons": list(report.get("reasons", [])),
        "units": dict(report["units"]),
        "basis_size": candidate.get("term_count"),
        "condition_number": diagnostics.get("effective_condition_number"),
        "local_constraints": {
            "highest_derivative_order": len(report["reference_derivatives"])-1,
            "maximum_scaled_error": relative_error,
            "fixed_asymptote": field.get("asymptote")},
        "sampled_accuracy": {
            "domains": report.get("observation_domains", {}),
            "counts": report["split_counts"],
            "errors": {name: (report.get(name) if name == "holdout" else candidate.get(name))
                       for name in ("training", "selection", "holdout")},
            "holdout_evaluated": "holdout" in report,
            "maximum_error_limits": {key: report["settings"][key+"_tolerance"]
                                     for key in ("energy", "gradient")}},
        "global_shape": {
            "accepted": shape.get("accepted", False),
            "scope": shape.get("scope"),
            "stationary_points": shape.get("stationary_points", []),
            "tail_power": shape.get("tail_power"),
            "reasons": shape.get("reasons", [])},
        "interpretation": "local jet closure; sampled point accuracy; separate global shape qualification",
    }


def _finalize_radial_report(report):
    report["summary"] = radial_fit_summary(report)
    return report


def _monotone_refit(field, parent, jet, design, weights, constraints, fixed, labels, transform,
                    decay, initial_amplitudes, observations, force_fraction):
    """Add linear force-sign cuts inside the exact-jet null space.

    A declared radial minimum at the reference is required.  Nonstationary
    component references retain the general audit-only route.  The final
    decision always comes from global root isolation, never the cut grid.
    """
    if abs(jet[1]) > 1e-12*max(abs(jet[2])*parent.reference, 1e-12):
        return field, {"method": "audit_only_nonstationary_reference"}
    c = np.array([[row.coefficients.get(label,0.) for label in labels] for row in constraints])
    if fixed:
        c = np.vstack((c, [[float(label == key) for label in labels] for key in fixed]))
    null = null_space(c, rcond=1e-12)
    if null.shape[1] == 0:
        return field, {"method": "no_remaining_shape_freedom"}
    weighted = np.asarray(design)*np.sqrt(weights)[:,None]
    reduced = weighted@null
    column_scales = np.linalg.norm(reduced,axis=0)
    if np.any(column_scales == 0):
        return field, {"method": "unidentifiable_shape_freedom"}
    _, singular, vt = np.linalg.svd(reduced/column_scales,full_matrices=False)
    if len(singular) != null.shape[1] or singular[-1] <= 1e-12*singular[0]:
        return field, {"method": "unidentifiable_shape_freedom"}
    amplitude_basis = ((null/column_scales)@vt.T)/singular
    basis = transform@amplitude_basis
    initial = np.array(field.coefficients)
    powers = np.array(field.powers)
    parent_coefficients = np.array([sum(a for p,a in zip(parent.powers,parent.coefficients)
                                        if p == power) for power in powers])
    points = list(np.linspace(-8,8,65)) + [-.1,-.01,.01,.1]
    points = [point for point in points if abs(point) > 1e-8]
    last = field
    last_update = np.zeros(len(labels))
    for iteration in range(12):
        rows, lower, constants = [], [], []
        for point in sorted(set(points)):
            x = float(np.exp(point)); y = 1-x
            # -r*dV/dr in the anchored amplitudes.  Never subtract large
            # expanded signed coefficients to decide a small force sign.
            row = np.array([np.sign(point)*x**decay*(decay*y**n
                -(n*x*y**(n-1) if n else 0.)) for n in range(len(labels))])
            constant = float(np.sign(point)*sum(p*a*x**p
                for p,a in zip(parent.powers,parent.coefficients)))
            scale = max(float(np.max(np.abs(row))),abs(constant),1e-30)
            rows.append(row/scale); constants.append(constant/scale)
            lower.append(force_fraction*abs(constant)/scale)
        # Tail and core signs are affine constraints in the same amplitudes.
        active = [i for i in range(len(powers)) if np.any(transform[i]) or initial[i] != 0]
        for index,sign in ((max(active,key=lambda i:powers[i]),1.),
                           (min(active,key=lambda i:powers[i]),-1.)):
            rows.append(sign*transform[index]); constants.append(sign*parent_coefficients[index])
            lower.append(1e-10*max(abs(parent.asymptote),1e-12))
        inequalities = np.asarray(rows)@amplitude_basis
        targets = np.asarray(lower)-np.asarray(constants)-np.asarray(rows)@initial_amplitudes
        # The acceptance limits are maximum errors, not merely an RMS score.
        # Enforce them on training rows; selection rows never enter this solve.
        training_jacobian = weighted@amplitude_basis
        training_residual = np.sqrt(weights)*(np.asarray(design)@initial_amplitudes-observations)
        inequalities = np.vstack((inequalities,training_jacobian,-training_jacobian))
        targets = np.concatenate((targets,-1-training_residual,-1+training_residual))
        scales = np.maximum(np.linalg.norm(inequalities,axis=1),1e-30)
        inequalities /= scales[:,None]; targets /= scales
        feasible = linprog(np.zeros(basis.shape[1]), A_ub=-inequalities,b_ub=-targets,
                          bounds=[(None,None)]*basis.shape[1],method="highs")
        if not feasible.success:
            return last, {"method": "linear_force_sign_constraints", "rounds": iteration+1,
                          "reason": "no_feasible_shape_with_current_support", "amplitude_update":last_update.tolist()}
        variable_scale = max(1.0,float(np.linalg.norm(feasible.x)))
        scaled_targets = targets/variable_scale
        solved = minimize(lambda z: .5*float(z@z), feasible.x/variable_scale, jac=lambda z:z,
            constraints=[LinearConstraint(inequalities,scaled_targets,np.inf)],method="SLSQP",
            options={"ftol":1e-12,"maxiter":500})
        if not solved.success:
            solved = minimize(lambda z:.5*float(z@z),solved.x,jac=lambda z:z,
                hess=lambda z:np.eye(len(z)),
                constraints=[LinearConstraint(inequalities,scaled_targets,np.inf)],
                method="trust-constr",options={"gtol":1e-10,"xtol":1e-12,
                    "barrier_tol":1e-12,"maxiter":600})
        update = solved.x*variable_scale
        if np.any(inequalities@update < targets-1e-7):
            return last, {"method":"linear_force_sign_constraints", "rounds":iteration+1,
                          "reason":"shape_optimizer_failed", "optimizer_message": str(solved.message),
                          "amplitude_update":last_update.tolist()}
        coefficients = initial+basis@update
        last_update = amplitude_basis@update
        last = SignedInversePowerPotential(field.reference,field.asymptote,
                                           field.powers,tuple(coefficients))
        stable = AnchoredSignedInversePowerPotential(parent,decay,tuple(initial_amplitudes+last_update))
        audit = audit_signed_radial_shape(stable)
        if audit["accepted"]:
            return last, {"method":"linear_force_sign_constraints", "rounds":iteration+1,
                          "cut_count":len(rows),"weighted_objective_increment":float(solved.fun)*variable_scale**2,
                          "amplitude_update": (amplitude_basis@update).tolist()}
        roots = sorted(-np.log(p["distance"]/field.reference) for p in audit["stationary_points"])
        boundaries = sorted(set([0.,*roots]))
        points += [(a+b)/2 for a,b in zip(boundaries[:-1],boundaries[1:]) if abs(a+b)>1e-10]
        if roots:
            points += [roots[0]-1,roots[-1]+1]
    return last, {"method":"linear_force_sign_constraints", "rounds":12,
                  "reason":"global_root_audit_not_closed", "amplitude_update":last_update.tolist()}


def fit_signed_radial_surface(payload: Mapping) -> dict:
    """Fit a local radial residual, with exact inherited/new derivative rows."""
    if payload.get("schema") != RADIAL_FIT_PROBLEM_SCHEMA:
        raise ValueError("unsupported signed radial fit schema")
    if not all(payload.get("units", {}).get(key) for key in ("energy", "distance")):
        raise ValueError("declare consistent energy and distance units")
    parent = _field(payload["parent"])
    if len(set(parent.powers)) != len(parent.powers):
        raise ValueError("merge duplicate parent powers before radial fitting")
    jet = tuple(float(value) for value in payload["reference_derivatives"])
    if not 3 <= len(jet) <= 5 or not all(isfinite(v) for v in jet):
        raise ValueError("supply contiguous finite energy/gradient/curvature rows through F3 or F4")
    splits = {name: _records(payload.get(name, ()), name)
              for name in ("training", "selection", "holdout")}
    if not splits["training"] or not splits["selection"]:
        raise ValueError("radial fitting requires separate training and selection points")
    for left, right in (("training", "selection"), ("training", "holdout"), ("selection", "holdout")):
        for a in splits[left]:
            for b in splits[right]:
                if a["id"] == b["id"] or abs(a["distance"]-b["distance"]) <= 1e-12:
                    raise ValueError("radial training, selection and holdout geometries must be disjoint")
    settings = payload.get("settings", {})
    tolerances = {key: float(settings[f"{key}_tolerance"]) for key in ("energy", "gradient")}
    condition_limit = float(settings.get("maximum_condition_number", 1e10))
    force_fraction = float(settings.get("minimum_force_fraction",1e-3))
    if not all(isfinite(v) and v > 0 for v in (*tolerances.values(), condition_limit)):
        raise ValueError("radial tolerances and condition bound must be positive and finite")
    if not isfinite(force_fraction) or not 0 < force_fraction < 1:
        raise ValueError("minimum_force_fraction must lie strictly between zero and one")
    maximum = settings.get("maximum_terms", 24)
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < len(parent.powers):
        raise ValueError("maximum_terms must cover the parent support")
    # Preserve the parent's leading inverse-power order unless a different
    # physical tail has been declared explicitly; do not introduce 1/r by default.
    decay = float(settings.get("correction_decay", min(parent.powers)))
    if not isfinite(decay) or decay <= 0:
        raise ValueError("correction_decay must be finite and positive")
    tail = settings.get("required_tail_power")
    if tail is not None:
        tail = float(tail)
        if not isfinite(tail) or tail <= 0:
            raise ValueError("required tail power must be finite and positive")
        decay = max(decay,tail)
    report = {"schema": RADIAL_FIT_RESULT_SCHEMA, "accepted": False,
        "units": dict(payload["units"]), "reference_derivatives": list(jet),
        "parent": asdict(parent), "settings": {**settings,
            "maximum_terms":maximum,"maximum_condition_number":condition_limit,
            "minimum_force_fraction":force_fraction,"correction_decay":decay,
            **{f"{k}_tolerance": v for k,v in tolerances.items()}},
        "selection_policy": "first passing identifiable nested support; no global sparsity claim",
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "observation_domains": {name: ([min(row["distance"] for row in rows),
                                       max(row["distance"] for row in rows)] if rows else None)
                                for name, rows in splits.items()},
        "candidates": [], "field": None, "reasons": []}

    parameterization = settings.get("shape_parameterization", "auto")
    if parameterization not in {"auto", "linear_signed", "positive_force"}:
        raise ValueError("unknown radial shape_parameterization")
    if parameterization == "positive_force":
        from .radial_positive_fit import fit_positive_force_report
        return _finalize_radial_report(fit_positive_force_report(report, parent, jet, splits))

    def passes(metrics):
        return all(values["maximum"] is None or values["maximum"] <= tolerances[key]
                   for key, values in metrics.items())

    parent_attempt = {"term_count":len(parent.powers),"powers":list(parent.powers),
        "anchored_count":0,"accepted":False,
        "training":radial_fit_metrics(parent,splits["training"]),
        "selection":radial_fit_metrics(parent,splits["selection"]),
        "shape":audit_signed_radial_shape(parent,required_tail_power=tail)}
    report["candidates"].append(parent_attempt)
    parent_error = max(abs(parent.derivative(parent.reference,j)-v)/
                       max(abs(v),abs(parent.asymptote)/parent.reference**j,1e-12)
                       for j,v in enumerate(jet))
    if parent_error <= 1e-8 and parent_attempt["shape"]["accepted"] and all(
        passes(parent_attempt[name]) for name in ("training","selection")):
        parent_attempt["accepted"] = report["accepted"] = True
        report["field"] = asdict(parent)
        report["selected_candidate"] = 0
        if splits["holdout"]:
            report["holdout"] = radial_fit_metrics(parent,splits["holdout"])
            if not passes(report["holdout"]):
                report["accepted"] = False
                report["reasons"].append("frozen_model_failed_holdout; no automatic retuning")
        return _finalize_radial_report(report)
    parent_attempt["reason"] = "parent_requires_refinement"

    # Fit in the anchored basis, then compile its exact binomial signed view.
    # This avoids deriving a noisy null space from nearly cancelling powers.
    for count in range(1, maximum+1):
        support = sorted(set(parent.powers) | {decay+j for j in range(count)})
        if len(support) > maximum:
            break
        labels = tuple(f"anchored_{index}" for index in range(count))
        transform = np.zeros((len(support),count))
        for order in range(count):
            for j in range(order+1):
                transform[support.index(decay+j),order] += (-1)**j*comb(order,j)
        design, observed, weights = [], [], []
        for row in splits["training"]:
            x = parent.reference/row["distance"]
            y = 1-x
            basis = np.array([[y**n*x**decay for n in range(count)],
                [(n*x*y**(n-1) if n else 0)-decay*y**n for n in range(count)]])
            basis[1] *= x**decay/row["distance"]
            for key, order in (("energy", 0), ("gradient", 1)):
                if key in row:
                    design.append(basis[order])
                    observed.append(row[key]-parent.derivative(row["distance"], order))
                    weights.append(1/tolerances[key]**2)
        rows = np.zeros((len(jet),count))
        for j in range(len(jet)):
            for n in range(min(j+1,count)):
                rising = np.prod([n+decay+k for k in range(j-n)])
                rows[j,n] = factorial(j)*(-1)**(j-n)*rising/factorial(j-n)/parent.reference**j
        constraints = []
        for order, target in enumerate(jet):
            scale = max(abs(target), abs(parent.derivative(parent.reference, order)),
                        abs(parent.asymptote)/parent.reference**order, 1e-12)
            constraints.append(ArchitectLinearConstraint(
                f"reference_derivative_{order}",
                dict(zip(labels, rows[order]/scale)),
                (target-parent.derivative(parent.reference, order))/scale))
        attempt = {"term_count": len(support), "powers": list(support),
                   "anchored_count":count, "accepted": False}
        report["candidates"].append(attempt)
        try:
            fixed = {}
            amplitudes = np.zeros(count)
            for order in range(min(count,len(jet))):
                value = (jet[order]-parent.derivative(parent.reference,order)
                         -rows[order]@amplitudes)/rows[order,order]
                amplitudes[order] = value
                fixed[labels[order]] = value
            fitted = fit_architect_linear_surface(ArchitectLinearFitProblem(
                labels, np.asarray(design), np.asarray(observed),
                base_weights=np.asarray(weights), constraints=tuple(constraints),
                fixed_coefficients=fixed))
            diagnostic = fitted.diagnostics
            attempt["diagnostics"] = diagnostic.to_dict()
            condition = diagnostic.effective_condition_number
            if diagnostic.rank_deficient or (condition is not None and condition > condition_limit):
                attempt["reason"] = "unidentifiable_or_ill_conditioned"
                continue
            coefficients = transform@fitted.coefficients
            for power, value in zip(parent.powers, parent.coefficients):
                coefficients[support.index(power)] += value
            field = SignedInversePowerPotential(parent.reference, parent.asymptote,
                                                tuple(support), tuple(coefficients))
            stable_initial = AnchoredSignedInversePowerPotential(parent,decay,tuple(fitted.coefficients))
            if not audit_signed_radial_shape(stable_initial)["accepted"]:
                field, repair = _monotone_refit(field,parent,jet,design,weights,
                    constraints,fixed,labels,transform,decay,fitted.coefficients,
                    np.asarray(observed),force_fraction)
                attempt["shape_fit"] = repair
            anchored = AnchoredSignedInversePowerPotential(parent,decay,tuple(
                fitted.coefficients+np.array(attempt.get("shape_fit",{}).get("amplitude_update",[0.]*count))))
            errors = [abs(anchored.derivative(parent.reference, j)-value) /
                      max(abs(value), abs(parent.asymptote)/parent.reference**j, 1e-12)
                      for j, value in enumerate(jet)]
            attempt["relative_jet_error"] = max(errors)
            if max(errors) > 1e-8:
                attempt["reason"] = "reference_constraints_failed"
                continue
            attempt["training"] = radial_fit_metrics(anchored, splits["training"])
            attempt["selection"] = radial_fit_metrics(anchored, splits["selection"])
            attempt["shape"] = audit_signed_radial_shape(anchored,
                required_tail_power=settings.get("required_tail_power"))
            if not attempt["shape"]["accepted"]:
                attempt["reason"] = "global_shape_failed"
                continue
            if not passes(attempt["training"]) or not passes(attempt["selection"]):
                attempt["reason"] = "point_tolerances_failed"
                continue
            attempt["accepted"] = True
            report["field"] = asdict(field)
            report["anchored_evaluation"] = {"parent":asdict(parent), "decay":decay,
                "amplitudes": (fitted.coefficients + np.array(
                    attempt.get("shape_fit",{}).get("amplitude_update",[0.]*count))).tolist()}
            report["selected_candidate"] = len(report["candidates"])-1
            report["accepted"] = True
            if splits["holdout"]:
                report["holdout"] = radial_fit_metrics(anchored, splits["holdout"])
                if not passes(report["holdout"]):
                    report["accepted"] = False
                    report["reasons"].append("frozen_model_failed_holdout; no automatic retuning")
            break
        except (ValueError, np.linalg.LinAlgError, OverflowError, FloatingPointError) as error:
            attempt["reason"] = "fit_failed: " + str(error)
    if report["field"] is None:
        report["reasons"].append("no_identifiable_shape_valid_support_met_selection_tolerances")
        if parameterization == "auto":
            from .radial_positive_fit import fit_positive_force_report
            report = fit_positive_force_report(report, parent, jet, splits)
    return _finalize_radial_report(report)
