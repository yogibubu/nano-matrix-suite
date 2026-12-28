import json

import pytest

from matrix_architect.radial_fit import fit_signed_radial_surface, radial_potential_from_fit_result
from matrix_zaff.radial import InversePowerStretchPotential, SignedInversePowerPotential
from matrix_zaff.radial_shape import audit_signed_radial_shape


def _problem():
    parent = InversePowerStretchPotential(0.2, 1.0, 2.0).as_signed_inverse_power()
    target = parent.with_anchored_correction(3, 2, -0.005)
    def records(distances, prefix):
        return [{"id": f"{prefix}_{i}", "distance": r, "energy": target.energy(r),
                 "gradient": target.derivative(r, 1)} for i,r in enumerate(distances)]
    return {"schema": "matrix.architect.signed_radial_fit.problem.v1",
        "units": {"energy": "hartree", "distance": "bohr"},
        "parent": {"reference": 1., "asymptote": .2,
                   "powers": parent.powers, "coefficients": parent.coefficients},
        "reference_derivatives": [target.derivative(1.,i) for i in range(5)],
        "training": records([.9,1.1,1.3], "train"),
        "selection": records([.95,1.2], "select"),
        "holdout": records([.85,1.4], "holdout"),
        "settings": {"energy_tolerance": 1e-8, "gradient_tolerance": 1e-7,
                     "maximum_terms": 8, "required_tail_power": 2}}


def test_global_shape_detects_extra_wells_without_a_grid():
    base = InversePowerStretchPotential(.2, 1.5, 2.3).as_signed_inverse_power()
    assert audit_signed_radial_shape(base)["accepted"]
    audit = audit_signed_radial_shape(SignedInversePowerPotential(
        1., .2, (1.,2.,3.,4.), (-1.,1.75,-3.5/3.,.25)))
    assert not audit["accepted"]
    assert len(audit["stationary_points"]) == 3
    assert "not_a_single_physical_well" in audit["reasons"]


def test_root_isolation_finds_a_minimum_outside_ordinary_scan_ranges():
    # V=.2-2a*x+a*x^2 has its minimum at r=1e5 after rescaling.
    field = SignedInversePowerPotential(1.,.2,(1.,2.),(-2e-5,1.))
    audit = audit_signed_radial_shape(field)
    assert audit["accepted"]
    assert audit["stationary_points"][0]["distance"] == pytest.approx(1e5)


def test_minimal_identifiable_support_and_parent_jet():
    result = fit_signed_radial_surface(_problem())
    assert result["accepted"], result
    assert result["field"]["asymptote"] == .2
    assert result["candidates"][-1]["shape"]["accepted"]
    assert result["holdout"]["gradient"]["maximum"] < 1e-7
    runtime = radial_potential_from_fit_result(result)
    assert runtime.derivative(1.,2) == pytest.approx(result["reference_derivatives"][2])
    json.dumps(result, allow_nan=False)


def test_holdout_failure_rejects_without_automatic_retuning():
    problem = _problem()
    clean = fit_signed_radial_surface(problem)
    assert clean["accepted"]
    problem["holdout"][0]["energy"] += .1
    failed = fit_signed_radial_surface(problem)
    assert not failed["accepted"]
    with pytest.raises(ValueError,match="promotion"):
        radial_potential_from_fit_result(failed)
    assert failed["field"] == clean["field"]
    assert len(failed["candidates"]) == len(clean["candidates"])


def test_geometry_leakage_between_splits_is_rejected():
    problem = _problem()
    problem["holdout"][0]["distance"] = problem["training"][0]["distance"]
    with pytest.raises(ValueError, match="disjoint"):
        fit_signed_radial_surface(problem)


def test_no_claim_of_acceptance_when_no_support_passes():
    problem = _problem()
    problem["settings"]["maximum_terms"] = 2
    result = fit_signed_radial_surface(problem)
    assert not result["accepted"]
    assert result["field"] is None
    assert not result["summary"]["accepted"]
    assert result["summary"]["basis_size"] is None
    assert result["summary"]["reasons"]


def test_nonstationary_component_reference_and_unchanged_parent():
    problem = _problem()
    field = SignedInversePowerPotential(1.2,.2,(2.,4.),
        (-.4/1.2**2,.2/1.2**4))
    problem["parent"] = {"reference":1.2,"asymptote":.2,
                         "powers":field.powers,"coefficients":field.coefficients}
    problem["reference_derivatives"] = [field.derivative(1.2,j) for j in range(5)]
    assert problem["reference_derivatives"][1] != 0
    for split in ("training","selection","holdout"):
        for row in problem[split]:
            row["energy"] = field.energy(row["distance"])
            row["gradient"] = field.derivative(row["distance"],1)
    result = fit_signed_radial_surface(problem)
    assert result["accepted"]
    assert result["selected_candidate"] == 0
    assert result["candidates"][0]["term_count"] == 2


def test_acceptance_summary_keeps_local_sampled_and_global_evidence_separate():
    problem = _problem()
    result = fit_signed_radial_surface(problem)
    summary = result["summary"]
    assert summary["accepted"]
    assert summary["local_constraints"]["highest_derivative_order"] == 4
    assert summary["local_constraints"]["maximum_scaled_error"] < 1e-8
    assert summary["sampled_accuracy"]["domains"]["training"] == [.9, 1.3]
    assert summary["sampled_accuracy"]["holdout_evaluated"]
    assert len(summary["global_shape"]["stationary_points"]) == 1
    problem["holdout"][0]["energy"] += .1
    rejected = fit_signed_radial_surface(problem)["summary"]
    assert not rejected["accepted"]
    assert rejected["global_shape"]["accepted"]
    assert rejected["reasons"]
    problem["holdout"] = []
    absent = fit_signed_radial_surface(problem)["summary"]
    assert not absent["sampled_accuracy"]["holdout_evaluated"]
    assert absent["sampled_accuracy"]["errors"]["holdout"] is None


def test_accepted_radial_fit_routes_through_resident_molecular_kernel():
    from types import SimpleNamespace
    from matrix_zaff.sonic_runtime import _build_physical_diagonal_term
    problem = _problem()
    problem["units"]["distance"] = "angstrom"
    result = fit_signed_radial_surface(problem)
    jet = result["reference_derivatives"]
    term = SimpleNamespace(status="COMPILED",functional_form="SIGNED_INVERSE_POWER_STRETCH",
        parameters={"radial_fit":result},coordinate_index=0,coordinate_identifier="bond",
        quadratic=jet[2],cubic=jet[3],quartic=jet[4])
    runtime = _build_physical_diagonal_term(term,1.)
    correction = runtime.correction(1.)
    assert correction.value == pytest.approx(0.,abs=1e-12)
    assert correction.first == pytest.approx(0.,abs=1e-12)
    assert correction.second == pytest.approx(0.,abs=1e-12)
    term.quartic += .1
    with pytest.raises(ValueError,match="local derivatives"):
        _build_physical_diagonal_term(term,1.)
    term.quartic = jet[4]
    result["units"]["distance"] = "bohr"
    with pytest.raises(ValueError,match="Angstrom"):
        _build_physical_diagonal_term(term,1.)
    result["units"]["distance"] = "angstrom"
    result["accepted"] = False
    with pytest.raises(ValueError,match="promotion"):
        _build_physical_diagonal_term(term,1.)
