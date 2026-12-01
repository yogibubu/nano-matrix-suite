import numpy as np


def test_isolated_fragment_subtraction_transports_gradients_and_rejects_deformation():
    import pytest
    from scipy.spatial.transform import Rotation
    from matrix_pyscf.parameter_response import rigid_fragment_interaction
    reference = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    gradient = np.array([[.1, -.2, .3], [-.2, .3, .1], [.1, -.1, -.4]])
    rotation = Rotation.from_rotvec([.4, -.2, .8]).as_matrix()
    xyz = reference@rotation+[3., -2., 1.]
    fragment = dict(atom_indices_zero_based=[0, 1, 2], coordinates_angstrom=reference,
                    gradient_hartree_per_bohr=gradient, energy_hartree=-10.)
    e, g = rigid_fragment_interaction(-10.02, gradient@rotation+.001, xyz, [fragment])
    np.testing.assert_allclose(e, -.02, atol=1e-14)
    np.testing.assert_allclose(g, .001, atol=1e-14)
    xyz[0, 0] += .01
    with pytest.raises(ValueError, match='deformed'):
        rigid_fragment_interaction(-10.02, gradient, xyz, [fragment])


def test_bounded_hybrid_and_radial_derivatives():
    from matrix_architect.capture_refit import BoundedRadialHybrid, fit_bounded_radial_hybrid
    model = BoundedRadialHybrid((.1, .8, .4), 3., 'independent synthetic calibration')
    radii = np.array([1.6, 2.5, 3.6, 4.4, 6.4])
    e0 = -.01/radii**4; e1 = -.02/radii**2
    target = e0+model.jets(radii)[:, 0]*(e1-e0)
    fitted, report = fit_bounded_radial_hybrid(radii, e0, e1, target, provenance=model.provenance,
                                              scale_angstrom=model.scale_angstrom)
    np.testing.assert_allclose(fitted.coefficients, model.coefficients, atol=1e-7)
    values = fitted.jets(np.geomspace(.01, 1e5, 300))[:, 0]
    assert np.all((values >= 0)&(values <= 1))
    h = 1e-4; r = 3.4
    jets = fitted.jets(r)
    np.testing.assert_allclose(jets[1], (fitted.jets(r+h)[0]-fitted.jets(r-h)[0])/(2*h), atol=1e-9)
    np.testing.assert_allclose(jets[2], (fitted.jets(r+h)[1]-fitted.jets(r-h)[1])/(2*h), atol=1e-9)
    assert max(abs(np.array(report['residual_hartree']))) < 1e-12


def test_endpoint_energy_gradient_includes_parameter_response():
    from matrix_pyscf.parameter_response import linear_parameter_energy_gradient
    x = .7
    a = lambda q: .2+.1*q*q
    e = lambda q: (1-a(q))*q*q+a(q)*(q**3+1)
    value, gradient = linear_parameter_energy_gradient(x*x, [2*x], x**3+1, [3*x*x], a(x), [.2*x])
    assert abs(value-e(x)) < 1e-14
    np.testing.assert_allclose(gradient, [(e(x+1e-5)-e(x-1e-5))/2e-5], atol=1e-9)


def test_resident_analytic_service_keeps_owner_hessian_symmetric():
    from types import SimpleNamespace
    from matrix_link.analytic_potential import AnalyticPotentialGeometryService
    service = object.__new__(AnalyticPotentialGeometryService)
    service.analytic_potential_id = 'independent-control'
    service.analytic_potential = lambda x: SimpleNamespace(energy_hartree=2.,
        gradient_hartree_per_bohr=np.arange(3.),
        hessian_hartree_per_bohr2=np.array([[1., 2., 0.], [2.+1e-10, 3., 0.], [0., 0., 4.]]))
    point = SimpleNamespace(index=3, displacement=0., coordinates_angstrom=np.zeros((1, 3)))
    result = service._evaluate_external_command(point, tag='test', requested_properties=('energy', 'gradient', 'hessian'))
    np.testing.assert_array_equal(result.hessian_hartree_per_bohr2, result.hessian_hartree_per_bohr2.T)
    assert result.execution['electronic_jobs'] == 0


def test_reference_correction_closure_and_full_cartesian_chain_rule():
    from matrix_architect.capture_refit import interpolate_capture_radial_residual
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from matrix_kinetics.vrc_workflow import RadiallyCorrectedInteraction
    radii = np.array([1.6, 2.5, 3.6, 4.4, 6.4]); residual = -.003*np.exp(-radii)
    correction = interpolate_capture_radial_residual(radii, residual, provenance='independent acquired reference')
    np.testing.assert_allclose([correction.jets(r, [1.])[0]/219474.6313705 for r in radii], residual, atol=1e-14)
    assert abs(correction.jets(1000., [1.])[0]) < 1e-50
    base = InterfragmentInversePower(((0, 1),), (0,), [[-.001, .0002]], powers=(6, 12), provenance='base')
    field = RadiallyCorrectedInteraction(base, correction, (0, 1), 'electronic reference hash')
    x = np.array([[.1, -.2, .3], [3.4, .3, -.4]])
    _, g, h = field.cartesian_jet(x)
    steps = np.eye(6)*1e-4
    e = lambda d: field((x.ravel()+d).reshape(1, 2, 3))[0]
    fdg = [(e(d)-e(-d))/(2e-4) for d in steps]
    fdh = [[(e(a+b)-e(a-b)-e(-a+b)+e(-a-b))/(4e-8) for b in steps] for a in steps]
    np.testing.assert_allclose(g, np.array(fdg)*.529177210903, atol=1e-10)
    np.testing.assert_allclose(h, np.array(fdh)*.529177210903**2, atol=1e-10)


def test_radial_calibration_operator_and_batch_are_consistent():
    from matrix_architect.capture_refit import radial_reference_operators,interpolate_capture_radial_residual
    reference=np.array([1.6,2.5,3.6,4.4,6.4]);target=np.array([.01,-.001,-.0003,-.0001,-.00002])
    np.testing.assert_allclose(radial_reference_operators(reference,reference)[0],np.eye(5),atol=1e-10)
    radii=np.array([2.7,3.9,5.2]);value,first=radial_reference_operators(reference,radii)
    step=1e-5
    fd=(radial_reference_operators(reference,radii+step)[0]-radial_reference_operators(reference,radii-step)[0])/(2*step)
    np.testing.assert_allclose(first@target,fd@target,atol=1e-9)
    field=interpolate_capture_radial_residual(reference,target,provenance='fixed calibration samples')
    batch=field.batch_jets(radii,np.ones((len(radii),1)))
    np.testing.assert_allclose(batch,np.array([field.jets(r,[1.])for r in radii]),atol=1e-9)
    np.testing.assert_allclose(batch[:,0]/219474.6313705,value@target,atol=1e-14)


def test_unqualified_electronic_fit_cannot_be_loaded_for_production(tmp_path):
    import json,pytest
    from matrix_kinetics.vrc_workflow import load_electronic_capture_interaction
    path=tmp_path/'failed.json';path.write_text(json.dumps(dict(schema='matrix.zaff.vrc-electronic-fit.v1',report=dict(qualified=False))))
    with pytest.raises(ValueError,match='unqualified'):
        load_electronic_capture_interaction(path)
