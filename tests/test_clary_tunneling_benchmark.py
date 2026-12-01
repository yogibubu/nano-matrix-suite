"""Literature-model gates and independent quantum propagation checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks/clary_tunneling'))
from published_surface import surface, saddle, symbolic_derivatives, DELTA_MAX
from quantum_scattering import boundary_self_energy, scattering
from molecular_benchmark import saddle_audit, molecular_path
from matrix_kinetics.advanced_tunneling import build_sct_path


@pytest.mark.parametrize('variant', ['curvilinear_zpe', 'rectilinear_zpe'])
def test_reconstructed_surface_symmetry_and_exact_stationary_point(variant):
    rho = np.linspace(8., 15., 20); delta = np.linspace(.08, .15, 20)
    np.testing.assert_allclose(surface(rho, delta, variant),
                               surface(rho, DELTA_MAX-delta, variant), atol=2e-14)
    q = saddle(variant)
    _, gradient, hessian, _, _ = symbolic_derivatives(variant)(q)
    assert np.linalg.norm(gradient) < 1e-10
    assert np.count_nonzero(np.linalg.eigvalsh(hessian)<0) == 1


@pytest.mark.parametrize('variant', ['curvilinear_zpe', 'rectilinear_zpe'])
def test_full_qnf_agrees_in_three_native_charts(variant):
    assert saddle_audit(variant, 1600.)['full_coordinate_difference_cm'] < 2e-9


@pytest.mark.parametrize('energy', [.6, 1.5, 2.5, 3.5])
def test_two_site_scattering_matches_analytic_retarded_solution(energy):
    hopping = 1.; coupling = .4
    blocks = np.array([[[2.3, coupling], [coupling, 2.8]]])
    result = scattering(energy, blocks, hopping, np.array([[.3]]), np.array([[.8]]), eta=1e-12)
    def sigma(epsilon):
        z = energy-epsilon-2*hopping
        if abs(z)<2*hopping:
            return .5*(z-1j*np.sqrt(4*hopping*hopping-z*z))
        return .5*(z-np.sign(z)*np.sqrt(z*z-4*hopping*hopping))
    a, b = sigma(.3), sigma(.8)
    denominator = (energy-2.3-a)*(energy-2.8-b)-coupling**2
    expected = (-2*a.imag)*(-2*b.imag)*coupling**2/abs(denominator)**2
    assert result['cumulative_probability'] == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert result['unitarity_error'] < 1e-9


def test_radial_recursion_matches_dense_green_function():
    rng = np.random.default_rng(20261024)
    blocks = np.array([np.diag([2.3, 2.8])+.08*(m+m.T)
                       for m in rng.normal(size=(5, 2, 2))])
    E = 1.7; hopping = .9; eta = 1e-12
    left = np.array([[.3]]); right = np.array([[.8]])
    result = scattering(E, blocks, hopping, left, right, eta)
    dense = np.zeros((10, 10), complex)
    for i, h in enumerate(blocks):
        dense[2*i:2*i+2, 2*i:2*i+2] = h
        if i:
            dense[2*i-2:2*i, 2*i:2*i+2] = -hopping*np.eye(2)
            dense[2*i:2*i+2, 2*i-2:2*i] = -hopping*np.eye(2)
    sl = boundary_self_energy(E, left, hopping)[0][0, 0]
    sr = boundary_self_energy(E, right, hopping)[0][0, 0]
    dense[-2, -2] += sl; dense[-1, -1] += sr
    G = np.linalg.inv((E+1j*eta)*np.eye(10)-dense)
    expected = 4*sl.imag*sr.imag*abs(G[-1, -2])**2
    assert result['cumulative_probability'] == pytest.approx(expected, rel=1e-11)


def test_closed_leads_have_no_incoming_flux():
    result = scattering(-1., np.array([[[2.3, .4], [.4, 2.8]]]), 1.,
                        np.array([[.3]]), np.array([[.8]]))
    assert result['cumulative_probability'] == 0.
    assert result['open_reactant_channels'] == result['open_product_channels'] == 0


@pytest.mark.parametrize('chart,definition', [('polar', 'covariant'),
    ('polar', 'curvilinear_surface'), ('valley_adapted', 'curvilinear_surface')])
def test_real_model_adiabatic_shoulders_are_not_smoothed_away(chart, definition):
    arc, _, geometry, electronic = molecular_path(chart=chart, mode_definition=definition,
                                                 points=201, raw=True)
    with pytest.raises(ValueError, match='monotone'):
        build_sct_path(arc, electronic, geometry, basis_id=chart)
