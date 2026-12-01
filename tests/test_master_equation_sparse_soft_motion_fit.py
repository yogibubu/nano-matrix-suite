"""Sparse E-only fits retain real reference jets and independent hold-outs."""

from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest
from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
from matrix_dvr.rational_periodic_eg import fit_rational_periodic_eg

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


OWNER = load(
    "_sparse_soft_capture_fit",
    ROOT / "packages/matrix-architect/src/matrix_architect/capture_refit.py",
)


def test_energy_only_even_fourier_preserves_real_nonzero_reference_torque():
    q = np.deg2rad([0, 60, 150, 300])
    curvature = 50.0
    gradient = 0.01
    energy = (
        curvature * (1 - np.cos(q))
        + 2 * (2 * np.sin(q / 2)) ** 4
        + 0.3 * (2 * np.sin(q / 2)) ** 6
        + gradient * np.sin(q)
    )
    model, audit = fit_anchored_periodic_eg(
        q,
        energy,
        None,
        reference_energy_cm=0.0,
        reference_torque_cm=gradient,
        reference_curvature_cm=curvature,
        fourier_degree=3,
        reflection_even=True,
    )
    grid = np.linspace(-np.pi, np.pi, 51)
    exact = (
        curvature * (1 - np.cos(grid))
        + 2 * (2 * np.sin(grid / 2)) ** 4
        + 0.3 * (2 * np.sin(grid / 2)) ** 6
        + gradient * np.sin(grid)
    )
    np.testing.assert_allclose(model.evaluate(grid), exact, atol=1e-9)
    assert audit["torque_observations_supplied"] is False
    assert abs(model.evaluate(np.array([0.0]), derivative=1)[0] - gradient) < 1e-12


def test_energy_only_underdetermined_full_fourier_rejected():
    q = np.deg2rad([0, 60, 150, 300])
    with pytest.raises(ValueError, match="insufficient independent"):
        fit_anchored_periodic_eg(
            q,
            1 - np.cos(q),
            None,
            reference_energy_cm=0.0,
            reference_torque_cm=0.0,
            reference_curvature_cm=1.0,
            fourier_degree=3,
        )


def test_energy_only_rational_reduces_to_identifiable_degree_two():
    q = np.deg2rad([0, 60, 150, 300])
    energy = 10 * (1 - np.cos(q)) / (1 + 0.2 * (1 - np.cos(q)))
    model, audit = fit_rational_periodic_eg(
        q, energy, None, origin=0.0, gradient=0.0, curvature=10.0, fourier_degree=2
    )
    np.testing.assert_allclose(model.evaluate(q), energy, atol=1e-6)
    assert audit["minimum_denominator"] > 0
    assert audit["torque_observations_supplied"] is False


def test_inverse_power_held_out_energy_never_fits_coefficients(monkeypatch):
    radial = load("_sparse_soft_radial", ROOT / "packages/matrix-zaff/src/matrix_zaff/radial.py")
    monkeypatch.setitem(sys.modules, "matrix_zaff.radial", radial)
    radii = np.array([0.9, 0.98, 1.03, 1.1, 1.8])
    energy = 100 - 3 / radii**3 - 200 / radii**6 + 100 / radii**12
    kwargs = dict(
        asymptote_cm=100.0,
        c3_cm_angstrom3=-3.0,
        validation_indices=[2],
        provenance="synthetic exact physical inverse-power model",
        tolerance_cm=1e-6,
    )
    model, audit = OWNER.fit_inverse_power_capture_energies(radii, energy, **kwargs)
    assert audit["qualified"]
    changed = energy.copy()
    changed[2] += 100
    other, rejected = OWNER.fit_inverse_power_capture_energies(radii, changed, **kwargs)
    np.testing.assert_allclose(model.coefficients, other.coefficients, atol=0, rtol=0)
    assert not rejected["qualified"]
    assert abs(rejected["held_out_error_cm"] - 100) < 1e-6
    assert audit["source_evaluations"] == 0
    assert abs(model.derivatives(1e5).energy - 100) < 1e-10


def test_inverse_power_rejects_undeclared_budget():
    with pytest.raises(ValueError, match="budget"):
        OWNER.fit_inverse_power_capture_energies(
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            asymptote_cm=0.0,
            c3_cm_angstrom3=-1.0,
            validation_indices=[2],
            provenance="test",
            sample_budget=4,
        )


def test_shared_typed_request_accepts_energy_only_without_invented_torques(tmp_path):
    import json
    from matrix_dvr.anchored_periodic_eg import run_anchored_periodic_eg_request

    q = np.deg2rad([0, 60, 150, 210, 300])
    energy = 50 * (1 - np.cos(q)) + 2 * (2 * np.sin(q / 2)) ** 4 + 0.3 * (2 * np.sin(q / 2)) ** 6
    request = dict(
        schema="matrix.dvr.analytic_surface_request.v1",
        family="anchored_periodic_eg",
        angles_radian=q.tolist(),
        energies_cm=energy.tolist(),
        sample_budget=5,
        validation_indices=[3],
        max_validation_error_cm=1e-7,
        reference_energy_cm=0.0,
        reference_torque_cm_per_rad=0.0,
        reference_curvature_cm_per_rad2=50.0,
        fourier_degree=3,
        reflection_even=True,
    )
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    result = json.loads(run_anchored_periodic_eg_request(path).read_text())
    assert result["status"] == "fit_validated"
    assert result["fit_audit"]["torque_observations_supplied"] is False
    assert result["held_out_geometries_excluded_from_fit"]


def test_positive_stiffness_reference_jets_periodicity_and_roundtrip():
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG
    model=PositiveStiffnessPeriodicEG(4.,.03,2751.,1.69,-.97,2/3)
    restored=PositiveStiffnessPeriodicEG.from_dict(model.to_dict())
    q=np.linspace(-np.pi,np.pi,73);step=2e-5
    for order,value in enumerate((4.,.03,2751.)):
        assert abs(model.evaluate(0.,derivative=order)-value)<1e-10
        np.testing.assert_allclose(model.evaluate(q,derivative=order),
            restored.evaluate(q+2*np.pi,derivative=order),atol=1e-9)
    np.testing.assert_allclose((model.evaluate(q+step)-model.evaluate(q-step))/(2*step),
        model.evaluate(q,derivative=1),atol=1e-5)
    np.testing.assert_allclose((model.evaluate(q+step,derivative=1)-model.evaluate(q-step,derivative=1))/(2*step),
        model.evaluate(q,derivative=2),atol=2e-5)


def test_positive_stiffness_training_only_exponent_selection():
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG,fit_positive_stiffness_periodic_eg
    source=PositiveStiffnessPeriodicEG(0.,.02,200.,1.5,-.7,2/3)
    q=np.deg2rad([0,60,150,300]);energy=source.evaluate(q)
    model,audit=fit_positive_stiffness_periodic_eg(q,energy,origin=0.,gradient=.02,curvature=200.)
    assert audit['selected_exponent']==2/3
    assert audit['training_leave_one_out_max_error_cm']<1e-8
    assert audit['training_energy_max_error_cm']<1e-8
    np.testing.assert_allclose(model.evaluate(np.linspace(0,7,51)),
        source.evaluate(np.linspace(0,7,51)),atol=1e-8)


def test_positive_stiffness_rejects_poles_and_unidentified_training():
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG,fit_positive_stiffness_periodic_eg
    with pytest.raises(ValueError,match='pole-free'):
        PositiveStiffnessPeriodicEG(0.,0.,1.,0.,2.,1.)
    with pytest.raises(ValueError,match='three nonreference'):
        fit_positive_stiffness_periodic_eg([0.,1.,2.],[0.,1.,2.],origin=0.,gradient=0.,curvature=1.)


def test_positive_stiffness_minimax_reduces_worst_training_error_without_extra_coefficients():
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG,fit_positive_stiffness_periodic_eg
    source=PositiveStiffnessPeriodicEG(0.,.02,200.,1.5,-.7,2/3)
    q=np.deg2rad([0,60,150,300])
    energy=source.evaluate(q)+np.array([0.,.05,-.08,.15])
    default,ordinary=fit_positive_stiffness_periodic_eg(q,energy,origin=0.,gradient=.02,curvature=200.)
    robust,audit=fit_positive_stiffness_periodic_eg(q,energy,origin=0.,gradient=.02,
        curvature=200.,coefficient_loss='minimax')
    assert audit['coefficient_loss']=='minimax'
    assert audit['free_coefficients']==ordinary['free_coefficients']==2
    assert audit['selected_exponent']==ordinary['selected_exponent']
    assert audit['training_energy_max_error_cm']<=ordinary['training_energy_max_error_cm']+1e-8
    assert audit['minimum_denominator']>0
    for derivative,expected in enumerate((0.,.02,200.)):
        assert abs(robust.evaluate(0.,derivative=derivative)-expected)<1e-10


def test_contact_capture_analytic_jets_and_restricted_domain(monkeypatch):
    radial=load('_contact_soft_radial_jets',ROOT/'packages/matrix-zaff/src/matrix_zaff/radial.py')
    monkeypatch.setitem(sys.modules,'matrix_zaff.radial',radial)
    ContactCapturePotential=radial.ContactCapturePotential
    model=ContactCapturePotential(1767.,1210.,-1.4,.05,2.47,3.86,3.24,13415.,175.,13182.)
    restored=ContactCapturePotential.from_dict(model.to_dict())
    for r in (4.,4.3,5.,8.):
        h=1e-5;jet=model.derivatives(r);plus=model.derivatives(r+h);minus=model.derivatives(r-h)
        assert jet==restored.derivatives(r)
        for actual,reference in (((plus.energy-minus.energy)/(2*h),jet.first),
                                 ((plus.first-minus.first)/(2*h),jet.second),
                                 ((plus.second-minus.second)/(2*h),jet.third)):
            np.testing.assert_allclose(actual,reference,rtol=1e-7,atol=1e-5)
    with pytest.raises(ValueError,match='extrapolate'):
        model.derivatives(3.)
    assert abs(model.derivatives(1e6).energy-1767.)<1e-10


def test_contact_capture_fit_excludes_checking_energy(monkeypatch):
    radial=load('_contact_soft_radial_fit',ROOT/'packages/matrix-zaff/src/matrix_zaff/radial.py')
    monkeypatch.setitem(sys.modules,'matrix_zaff.radial',radial)
    ContactCapturePotential=radial.ContactCapturePotential
    source=ContactCapturePotential(1767.,1210.,-1.4,.05,2.47,3.86,3.24,13415.,175.,13182.)
    r=np.array([3.86,4.05,4.33,4.84,8.])
    energy=np.array([source.derivatives(x).energy for x in r])
    kwargs=dict(asymptote_cm=1767.,c3_cm_angstrom3=1210.,contact_parallel_offset=-1.4,
        contact_perpendicular_squared=.05,validation_indices=[2],provenance='synthetic analytic test')
    model,audit=OWNER.fit_contact_capture_energies(r,energy,**kwargs)
    changed=energy.copy();changed[2]+=100.
    other,rejected=OWNER.fit_contact_capture_energies(r,changed,**kwargs)
    assert model.to_dict()==other.to_dict()
    assert audit['held_out_error_cm']<1e-3
    assert not rejected['qualified']
    assert audit['new_source_evaluations']==0
    with pytest.raises(ValueError,match='budget'):
        OWNER.fit_contact_capture_energies(r,energy,sample_budget=4,**kwargs)
