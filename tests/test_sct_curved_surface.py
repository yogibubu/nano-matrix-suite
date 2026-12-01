"""Curved dividing surfaces with independent radial/angle path references."""
from dataclasses import asdict, replace
from itertools import permutations
import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_gf.tunneling_path import internal_path_geometry
from matrix_kinetics.advanced_tunneling import (
    build_sct_path, kinetic_scale_cm, sct_transmission, sct_thermal_correction,
)
from matrix_kinetics.tunneling_workflow import run_advanced_tunneling_workflow
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.vibronic_workflow import vibronic_json_value


def circular_nodes(points=201, *, mass=1., radius=10., definition='curvilinear_surface'):
    """r=R+v, R*theta=u*(1-c*v**2), physical IRC v=0.

    V=1000-h*(R*theta)**2/2+omega*(r-R)**2/2 in hartree derivatives.
    The actual circle curvature is 1/(R*sqrt(m)), for either surface choice.
    """
    h, omega, c = 1e-4, 5e-4, .2
    u = np.linspace(-4., 4., points)
    nodes = []
    for s in u:
        dG = np.zeros((2,)*3)
        dG[0, 0, 1] = -2/radius/mass
        dG[0, 1, 1] = dG[1, 0, 1] = 2*c*s/mass
        node = dict(gradient_hartree=[-h*s, 0.],
            hessian_hartree=np.diag([-h, omega+2*c*h*s*s]),
            metric_inverse_amu=np.eye(2)/mass, metric_first_inverse_amu=dG,
            tangent=[1., 0.])
        if s == 0:
            node['cubic_hartree'] = np.zeros((2,)*3)
        nodes.append(node)
    geometry = [internal_path_geometry(**node, transverse_mode_definition=definition) for node in nodes]
    electronic = 1000-.5*h*CM_PER_HARTREE*u*u
    path = build_sct_path(u*np.sqrt(mass), electronic, geometry, basis_id='polar-curved-surface')
    return u, nodes, geometry, path


def analytic_values(u, mass=1., radius=10., definition='curvilinear_surface'):
    u = np.asarray(u)
    D = 5e-4 + (4e-5*u*u if definition == 'curvilinear_surface' else 0*u)
    w = HESSIAN_EIGENVALUE_TO_CM*np.sqrt(D/mass)
    turn = np.sqrt(kinetic_scale_cm()/w)
    derivative = (-turn*2e-5*u/D/np.sqrt(mass)
                  if definition == 'curvilinear_surface' else np.zeros_like(u))
    curvature = 1/(radius*np.sqrt(mass))
    a = curvature*turn
    meff = np.exp(np.minimum(-2*a-a*a+derivative*derivative, 0.))
    potential = 1000-.5e-4*CM_PER_HARTREE*u*u+.5*w
    return w, meff, potential


def analytic_transmission(energy, mass=1., radius=10., definition='curvilinear_surface'):
    top = float(analytic_values(0., mass, radius, definition)[2])
    floor = float(analytic_values(4., mass, radius, definition)[2])
    if energy <= floor:
        return 0.
    if energy == top:
        return .5
    if energy > top:
        return 1-analytic_transmission(2*top-energy, mass, radius, definition)
    root = brentq(lambda u: analytic_values(u, mass, radius, definition)[2]-energy, 0., 4.)
    def integrand(u):
        _, meff, v = analytic_values(u, mass, radius, definition)
        return np.sqrt(max(0., 2*mass*meff*(v-energy)/kinetic_scale_cm()))
    action = 2*quad(integrand, 0., root, epsabs=1e-11, epsrel=1e-11)[0]
    return float(expit(-2*action))


@pytest.mark.parametrize('definition', ['curvilinear_surface', 'covariant'])
@pytest.mark.parametrize('mass', [1., 2.])
def test_circular_path_modes_curvature_mass_and_transmission(definition, mass):
    u, _nodes, geometry, path = circular_nodes(401, mass=mass, definition=definition)
    expected_w, expected_m, expected_v = analytic_values(u, mass=mass, definition=definition)
    np.testing.assert_allclose([g.frequencies_cm[0] for g in geometry], expected_w, rtol=2e-13)
    np.testing.assert_allclose([g.curvature_norm for g in geometry], 1/(10*np.sqrt(mass)), rtol=2e-13)
    np.testing.assert_allclose(path.adiabatic_potential_cm, expected_v, rtol=2e-13)
    np.testing.assert_allclose(path.effective_mass_ratio, expected_m, rtol=2e-7, atol=1e-9)
    energies = np.array([1020., 1040., 1060.])
    reference = [analytic_transmission(E, mass=mass, definition=definition) for E in energies]
    np.testing.assert_allclose(sct_transmission(path, energies), reference, rtol=2e-5, atol=2e-8)
    thermal = sct_thermal_correction(path, [300.])
    assert thermal['transverse_mode_definition'] == definition


def test_transverse_hessian_is_derivative_on_declared_curved_surface():
    # Finite difference of physical V(r,theta) on u=constant, not of H_cov.
    u = 1.7; c = .2; h = 1e-4; omega = 5e-4
    def potential(v):
        z = u*(1-c*v*v)
        return -.5*h*z*z+.5*omega*v*v
    expected = omega+2*c*h*u*u
    for step in (1e-2, 5e-3, 2.5e-3):
        measured = (potential(step)-2*potential(0)+potential(-step))/step**2
        assert measured == pytest.approx(expected, rel=3e-6)


def test_surface_choice_changes_sct_but_not_physical_curvature():
    _, _, a, surface = circular_nodes()
    _, _, b, covariant = circular_nodes(definition='covariant')
    np.testing.assert_allclose([g.curvature_norm for g in a], [g.curvature_norm for g in b])
    assert max(abs(surface.adiabatic_potential_cm-covariant.adiabatic_potential_cm)) > 20
    assert abs(sct_transmission(surface, [1040.])[0]-sct_transmission(covariant, [1040.])[0]) > .005


def test_mixed_surface_definitions_rejected():
    u, _, geometry, path = circular_nodes(9)
    geometry[0] = replace(geometry[0], transverse_mode_definition='covariant')
    with pytest.raises(ValueError, match='consistent transverse'):
        build_sct_path(u, path.adiabatic_potential_cm, geometry, basis_id='mixed')


@pytest.mark.parametrize('bad', ['cartesian', '', None, [], {}])
def test_invalid_surface_definition_rejected(bad):
    _, nodes, _, _ = circular_nodes(5)
    with pytest.raises(ValueError, match='transverse_mode_definition'):
        internal_path_geometry(**nodes[0], transverse_mode_definition=bad)


def request(definition='curvilinear_surface'):
    u, nodes, _, _ = circular_nodes(9, definition=definition)
    c = .2; h = 1e-4; radius = 10.
    quartic = np.zeros((2,)*4)
    for key in set(permutations((0, 0, 1, 1))):
        quartic[key] = 4*h*c
    g2 = np.zeros((2,)*4)
    g2[0, 0, 1, 1] = 6/radius**2+4*c
    for i, j in ((0, 1), (1, 0)):
        g2[i, j, 0, 1] = g2[i, j, 1, 0] = 2*c
    saddle = nodes[4]
    field = SonicVPT2Input(saddle['hessian_hartree'], np.zeros((2,)*3), quartic,
        np.eye(2), saddle['metric_first_inverse_amu'], g2,
        -kinetic_scale_cm()*(1/(8*radius**2)+c/2), 'complete')
    return vibronic_json_value(dict(schema='matrix.kinetics.advanced_tunneling_request.v1',
        method='sct', basis_id='polar-curved-surface', saddle_field=asdict(field),
        electronic_barrier_cm=1000., energies_cm=[1040.],
        path=dict(arc_bohr_sqrt_amu=u, electronic_potential_cm=1000-.5*h*CM_PER_HARTREE*u*u,
                  nodes=nodes, transverse_mode_definition=definition, asymptotes_confirmed=True)))


@pytest.mark.parametrize('definition', ['curvilinear_surface', 'covariant'])
def test_native_request_carries_definition_and_frequencies(definition):
    response = run_advanced_tunneling_workflow(request(definition))['result']
    assert response['path']['transverse_mode_definition'] == definition
    assert all(g['transverse_mode_definition'] == definition for g in response['geometry'])
    expected = analytic_values(np.linspace(-4, 4, 9), definition=definition)[0]
    np.testing.assert_allclose([g['frequencies_cm'][0] for g in response['geometry']], expected)


def test_workflow_defaults_to_curvilinear_surface():
    configuration = request()
    del configuration['path']['transverse_mode_definition']
    result = run_advanced_tunneling_workflow(configuration)['result']
    assert result['path']['transverse_mode_definition'] == 'curvilinear_surface'


def test_workflow_rejects_local_surface_override():
    configuration = request()
    configuration['path']['nodes'][0]['transverse_mode_definition'] = 'covariant'
    with pytest.raises(ValueError, match='belongs to the path'):
        run_advanced_tunneling_workflow(configuration)


@pytest.mark.parametrize('partial,definition', [(1e-4, 'covariant'), (-1e-4, 'curvilinear_surface')])
def test_stability_is_checked_in_the_selected_surface(partial, definition):
    dG = np.zeros((2,)*3); dG[0, 1, 1] = dG[1, 0, 1] = -.6
    node = dict(gradient_hartree=[2e-4, 0.], hessian_hartree=np.diag([-1e-4, partial]),
                metric_inverse_amu=np.eye(2), metric_first_inverse_amu=dG)
    with pytest.raises(ValueError, match='stable path-transverse'):
        internal_path_geometry(**node, transverse_mode_definition=definition)
    if partial > 0:
        assert internal_path_geometry(**node).frequencies_cm[0] > 0


def test_transverse_fields_must_match_selected_surface_not_covariant_spectrum():
    configuration = request()
    fields = []
    for s in np.linspace(-4., 4., 9):
        # Owner-supplied harmonic-only transverse model on the declared surface.
        f = SonicVPT2Input([[5e-4+4e-5*s*s]], np.zeros((1,)*3), np.zeros((1,)*4),
                          [[1.]], np.zeros((1,)*3), np.zeros((1,)*4), 0., 'complete')
        fields.append(asdict(f))
    configuration['path']['transverse_fields'] = vibronic_json_value(fields)
    answer = run_advanced_tunneling_workflow(configuration)['result']
    assert answer['path']['transverse_energy_model'] == 'unregularized_perturbative_transverse_ground_state'
    configuration['path']['transverse_mode_definition'] = 'covariant'
    with pytest.raises(ValueError, match='frequencies disagree'):
        run_advanced_tunneling_workflow(configuration)


def test_multimode_curvature_is_projected_into_selected_surface_eigenvectors():
    force, radius = 2e-4, 10.
    B = np.array([[.3, .16], [.16, -.1]])
    stable = np.diag([5e-4, 8e-4])+2*force*B
    hessian = np.zeros((3, 3)); hessian[0, 0] = -1e-4; hessian[1:, 1:] = stable
    dG = np.zeros((3,)*3); dG[0, 0, 1] = -2/radius
    for i in range(2):
        for j in range(2):
            dG[0, i+1, j+1] = dG[i+1, 0, j+1] = -2*B[i, j]
    geometry = internal_path_geometry([force, 0., 0.], hessian, np.eye(3), dG)
    np.testing.assert_allclose(geometry.curvature, [0., -1/radius, 0.], atol=1e-15)
    np.testing.assert_allclose(geometry.frequencies_cm,
                              np.sqrt(np.linalg.eigvalsh(stable))*HESSIAN_EIGENVALUE_TO_CM)
    assert np.count_nonzero(abs(geometry.curvature_components) > 1e-5) == 2
    effective = np.sqrt(np.sum((geometry.curvature_components/geometry.curvature_norm)**2
                                *geometry.frequencies_cm**2))
    assert effective == pytest.approx(np.sqrt(stable[0, 0])*HESSIAN_EIGENVALUE_TO_CM, rel=1e-13)


@pytest.mark.parametrize('definition', ['curvilinear_surface', 'covariant'])
def test_keymaker_cli_executes_curved_surface_request(definition, tmp_path, capsys):
    from matrix_gui.keymaker_cli import run
    path = tmp_path/'request.json'
    path.write_text(json.dumps(request(definition)))
    assert run(['--kinetics-tunneling', str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['result']['path']['transverse_mode_definition'] == definition
    assert len(result['result']['probabilities']) == 1
