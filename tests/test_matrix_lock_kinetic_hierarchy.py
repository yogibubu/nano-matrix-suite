"""Molecule-independent quadratic kinetic approximation contracts."""
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib.api import reduce_lam_kinetic_dependence, compare_lam_kinetic_models
from matrix_rovib import LAMRotationSurface


def surface(d=1, periodic=True):
    coordinates = tuple(np.arange(9)*2*np.pi/9 if periodic else np.linspace(-2,2,9) for _ in range(d))
    shape = (9,)*d
    q = np.meshgrid(*coordinates, indexing='ij')
    modulation = sum(np.cos(x) for x in q) / d
    f = np.broadcast_to(np.eye(d)*100., shape+(d,d)).copy()
    f *= (1+.1*modulation)[...,None,None]
    rho = np.zeros(shape+(3,d));rho[...,0,0] = .1+.03*modulation
    r = np.broadcast_to(np.diag([1000.,700.,500.]),shape+(3,3)).copy()
    return LAMRotationSurface(coordinates=coordinates, potential_MHz=20*(1-modulation),
        F_MHz=f, rho=rho, R_MHz=r, periodic=(periodic,)*d)


def quadratic(s):
    f,rho,r=s.F_MHz,s.rho,s.R_MHz
    mixed=-f@rho.swapaxes(-1,-2)
    return np.concatenate((np.concatenate((f,mixed),axis=-1),
        np.concatenate((mixed.swapaxes(-1,-2),r+rho@f@rho.swapaxes(-1,-2)),axis=-1)),axis=-2)


@pytest.mark.parametrize('d,periodic',[(1,True),(2,True),(1,False)])
def test_mean_is_joint_quadratic_average_and_remains_positive(d,periodic):
    full=surface(d,periodic); reduced=reduce_lam_kinetic_dependence(full)
    expected=quadratic(full).reshape(-1,d+3,d+3).mean(axis=0)
    np.testing.assert_allclose(quadratic(reduced),np.broadcast_to(expected,quadratic(full).shape),atol=1e-12)
    assert np.min(np.linalg.eigvalsh(quadratic(reduced))) > 0
    assert reduced.potential_MHz is full.potential_MHz
    assert not np.allclose(reduced.rho.reshape(-1,3,d)[0],full.rho.reshape(-1,3,d).mean(axis=0))


def test_continuous_reduction_and_explicit_weights():
    full=surface(2);weights=np.arange(1,82,dtype=float).reshape(9,9)
    reduced=reduce_lam_kinetic_dependence(full,retained_fraction=.3,weights=weights)
    original=quadratic(full)
    mean=np.einsum('ab,abij->ij',weights/weights.sum(),original)
    np.testing.assert_allclose(quadratic(reduced),.3*original+.7*mean,atol=1e-12)
    np.testing.assert_allclose(quadratic(reduce_lam_kinetic_dependence(full,retained_fraction=1)),original,atol=1e-12)


@pytest.mark.parametrize('kwargs',[dict(retained_fraction=-1),dict(retained_fraction=float('nan')),
    dict(weights=np.zeros(9)),dict(weights=np.ones((9,1))),dict(weights=-np.ones(9))])
def test_invalid_reduction_is_rejected(kwargs):
    with pytest.raises(ValueError):reduce_lam_kinetic_dependence(surface(),**kwargs)


def test_fixed_coefficient_comparison_tracks_assigned_states():
    full=surface()
    request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=5,variables=[],
        observations=[dict(lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=k),
            frequency_MHz=0,uncertainty_MHz=.01) for k in (0,1,2)])
    exact=compare_lam_kinetic_models(full,request,frequency_tolerance_MHz=.001,retained_fraction=1)
    assert exact['maximum_frequency_change_MHz'] < 1e-8
    assert exact['within_approximation_budget']
    reduced=compare_lam_kinetic_models(full,request,frequency_tolerance_MHz=1e-8)
    assert reduced['maximum_frequency_change_MHz'] > 1e-4
    assert not reduced['within_approximation_budget']
    assert not reduced['basis_convergence_certified'] and not reduced['refitted']


def test_fit_comparison_does_not_apply_accepted_offsets_twice():
    from matrix_rovib import fit_lam_assigned_spectrum
    s,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options']['kinetic_comparison']=dict(frequency_tolerance_MHz=1e-7)
    result=fit_lam_assigned_spectrum(s,request).payload
    audit=result['kinetic_comparison']
    assert audit['within_approximation_budget']
    np.testing.assert_allclose(audit['full_frequencies_MHz'],[c['calculated_MHz'] for c in result['comparisons']],atol=1e-8)
