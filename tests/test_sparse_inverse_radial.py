"""Finite energy-only radial plan, local-jet and no-leakage controls."""
from dataclasses import replace
from math import exp
import numpy as np
import pytest
from matrix_zaff.sparse_radial import (SparseInverseDistancePotential,
    plan_sparse_inverse_radial,fit_sparse_inverse_radial)


@pytest.fixture
def source():
    # Monotone physical model used only as a synthetic implementation oracle.
    return SparseInverseDistancePotential(40000.,1.4,6,2*40000.*1.4**6*exp(8),(-8.,0.,0.,0.,0.))


def local_data(model):
    r=model.r0;h=1e-5;v=model.derivatives(r)
    k4=(model.derivatives(r+h).third-model.derivatives(r-h).third)/(2*h)
    return dict(depth=model.depth,curvature=v.second,cubic=v.third,quartic=k4,
                tail_coefficient=model.tail_coefficient,tail_power=model.tail_power)


@pytest.mark.parametrize('N',[3,5])
@pytest.mark.parametrize('n',[4,6])
def test_inverse_spacing_and_fixed_roles(source,N,n):
    d=local_data(source);p=plan_sparse_inverse_radial(source.r0,d['curvature'],source.depth,sample_count=N,sampling_power=n)
    values=(source.r0/np.array(p.radii))**n
    assert np.max(abs(np.diff(values)-np.diff(values)[0]))<1e-12
    assert len(p.fit_indices)+len(p.check_indices)==N
    assert set(p.fit_indices).isdisjoint(p.check_indices)
    with pytest.raises(ValueError):replace(p,radii=tuple(r*1.01 for r in p.radii))


@pytest.mark.parametrize('N',[3,5])
def test_held_out_energies_never_change_fit(source,N):
    d=local_data(source);p=plan_sparse_inverse_radial(source.r0,d['curvature'],source.depth,sample_count=N)
    e=np.array([source.derivatives(r).energy for r in p.radii])
    a,diag=fit_sparse_inverse_radial(p,e,**d)
    altered=e.copy();altered[list(p.check_indices)]+=100.
    b,other=fit_sparse_inverse_radial(p,altered,**d)
    assert a==b
    assert diag['maximum_held_out_error']!=other['maximum_held_out_error']
    assert a.monotonicity_certificate()['passed']
    v=a.derivatives(a.r0)
    assert np.isclose(v.second,d['curvature'],rtol=1e-10)
    assert np.isclose(v.third,d['cubic'],rtol=1e-10)
    h=1e-5;k4=(a.derivatives(a.r0+h).third-a.derivatives(a.r0-h).third)/(2*h)
    assert np.isclose(k4,d['quartic'],rtol=1e-6)
    # Leading tail is fixed independently of the sampling exponent.
    assert np.isclose(a.gamma(1.),a.beta_infinity,rtol=1e-12)


@pytest.mark.parametrize('count',[0,4,6,True,5.0])
def test_invalid_budget(count):
    with pytest.raises(ValueError):plan_sparse_inverse_radial(1.4,1.,1.,sample_count=count)


def test_shape_certificate_detects_secondary_branches(source):
    bad=replace(source,beta_coefficients=(*source.beta_coefficients,1000.))
    assert not bad.monotonicity_certificate()['passed']


def test_no_acquisition_callback_or_budget_extension(source):
    d=local_data(source);p=plan_sparse_inverse_radial(source.r0,d['curvature'],source.depth)
    e=[source.derivatives(r).energy for r in p.radii]
    with pytest.raises(ValueError):fit_sparse_inverse_radial(p,e+[e[-1]],**d)
    with pytest.raises(ValueError):fit_sparse_inverse_radial(p,e,**dict(d,depth=source.depth*1.01))


def test_consistent_energy_unit_rescaling(source):
    d=local_data(source);p=plan_sparse_inverse_radial(source.r0,d['curvature'],source.depth)
    energies=[source.derivatives(r).energy for r in p.radii]
    model,_=fit_sparse_inverse_radial(p,energies,**d)
    scale=1/219474.6313705
    small={key:(value if key=='tail_power' else value*scale) for key,value in d.items()}
    pp=plan_sparse_inverse_radial(source.r0,small['curvature'],small['depth'])
    other,_=fit_sparse_inverse_radial(pp,np.array(energies)*scale,**small)
    assert np.allclose(p.radii,pp.radii,rtol=1e-13)
    assert np.allclose(model.beta_coefficients,other.beta_coefficients,atol=1e-7)
    assert np.isclose(other.derivatives(2.).energy,model.derivatives(2.).energy*scale,rtol=1e-9)


def test_physical_fourth_power_tail_is_independent_of_sixth_power_sampling():
    source=SparseInverseDistancePotential(40000.,1.4,4,2*40000.*1.4**4*exp(4),(-4.,0.,0.,0.,0.))
    d=local_data(source);p=plan_sparse_inverse_radial(source.r0,d['curvature'],source.depth,sampling_power=6)
    model,_=fit_sparse_inverse_radial(p,[source.derivatives(r).energy for r in p.radii],**d)
    assert model.tail_power==4 and p.sampling_power==6
    assert np.isclose(model.gamma(1.),model.beta_infinity,atol=1e-10)
