"""Frozen molecular traces: reflection and incident-channel thresholds."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from matrix_kinetics.advanced_tunneling import SCTPath
from qualify_frozen_reaction_cores import oriented_input, frozen_channel_thermal
from qualify_hch4_switch import thermal_flux


def sample():
    x = np.linspace(-2., 3., 21)
    v = 1000.-80*x*x
    return SCTPath(x, v, np.full(len(x), .8), np.ones(len(x)),
                   np.zeros(len(x)), 'test', 'test', 'curvilinear_surface')


def test_orienting_twice_restores_every_spatial_array():
    p = sample()
    d = dict(path=p, values=np.stack([p.adiabatic_potential_cm, p.adiabatic_potential_cm+10], axis=1),
             B=np.array([100., 200.]), weights=np.array([[1., 2.]]))
    reflected = oriented_input(d, 1)
    restored = oriented_input(reflected, 1)
    for key in ('arc_bohr_sqrt_amu', 'adiabatic_potential_cm', 'effective_mass_ratio',
                'turning_distance_bohr_sqrt_amu', 'curvature_norm'):
        np.testing.assert_array_equal(getattr(restored['path'], key), getattr(p, key))
    np.testing.assert_array_equal(restored['values'], d['values'])
    assert reflected['weights'] is d['weights']
    assert reflected['B'] is d['B']


def test_declared_orientation_is_required():
    with pytest.raises(ValueError, match='explicit reactant side'):
        oriented_input({}, 0)


def quadrature():
    q, w = np.polynomial.legendre.leggauss(384)
    return (q+1)/2, w/2


def test_open_integration_matches_resident_methane_kernel():
    p = sample()
    q, w = quadrature()
    beta = np.array([.001, .005, .01])
    floor = max(p.adiabatic_potential_cm[[0, -1]])
    expected = thermal_flux(p.arc_bohr_sqrt_amu, p.adiabatic_potential_cm,
                            q, w, beta, 500., .2)
    actual = frozen_channel_thermal(p.arc_bohr_sqrt_amu, p.adiabatic_potential_cm,
                                   q, w, beta, 500., floor, .2)
    np.testing.assert_allclose(actual, expected, rtol=5e-13)


def test_reactant_above_uniform_end_has_analytic_step_integral():
    p = sample()
    q, w = quadrature()
    beta = np.array([.001, .005])
    actual = frozen_channel_thermal(p.arc_bohr_sqrt_amu, p.adiabatic_potential_cm,
                                   q, w, beta, 0., 3000., .2)
    np.testing.assert_allclose(actual, np.exp(-3000*beta)/beta, rtol=1e-14)


def test_raise_incident_threshold_only_removes_closed_flux():
    p = sample()
    q, w = quadrature()
    beta = np.array([.001, .005])
    values = [frozen_channel_thermal(p.arc_bohr_sqrt_amu, p.adiabatic_potential_cm,
                                    q, w, beta, 0., threshold, .2)
              for threshold in (600., 800., 1100., 3000.)]
    assert np.all(np.diff(values, axis=0) < 0)
