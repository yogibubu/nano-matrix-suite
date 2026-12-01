"""Coordinate and kinetic adapters used by a common full saddle field."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from matrix_smith.models import GICPrimitive, FrozenGIC
from matrix_smith.numerics import _primitive_value
from matrix_smith.differentiable_valence import valence_displacement_torch
from matrix_dvr.stereographic_bend import FourAtomBendingChart
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.differentiable_metric import internal_rotation_metric_torch, flat_measure_scalar_cm


def test_valence_values_and_high_derivative_at_periodic_seam():
    chart = FourAtomBendingChart((0,2,3,1)); q = np.array([.97,1.8,1.3,.8,.18,0.])
    x = chart.geometry(q)
    primitives = tuple(GICPrimitive(str(i),str(i),'TEST',kind,atoms)
        for i,(kind,atoms) in enumerate([('R',(1,2)),('A',(2,1,3)),('D',(2,1,3,4))]))
    rows = tuple(FrozenGIC(str(i),str(i),'TEST','A',str(i),'') for i in range(3))
    definition = SimpleNamespace(primitives=primitives,gics=rows)
    fn = valence_displacement_torch(definition,x)
    for delta in (-.03,.02):
        y = chart.geometry(q+np.array([delta,delta,0,0,0,delta]))
        expected = np.array([_primitive_value(p,y,reference_coords=x)
            -_primitive_value(p,x,reference_coords=x) for p in primitives])
        expected[-1] = np.arctan2(np.sin(expected[-1]),np.cos(expected[-1]))
        np.testing.assert_allclose(fn(torch.tensor(y)).numpy(),expected,atol=1e-12)
    qt = torch.tensor(q)
    derivative = lambda z:fn(chart.geometry_torch(z))
    for _ in range(4): derivative = torch.func.jacfwd(derivative)
    assert np.isfinite(derivative(qt).numpy()).all()
    bad = SimpleNamespace(primitives=(GICPrimitive('0','0','TEST','U',(1,2,3,4)),),gics=rows[:1])
    with pytest.raises(ValueError,match='R/A/D'):valence_displacement_torch(bad,x)


def test_full_metric_and_volume_match_independent_existing_owner():
    chart=FourAtomBendingChart((0,2,3,1)); q=np.array([.97,1.8,1.3,.8,.18,.07]); m=np.array([16.,1.,1.,1.])
    raw=chart.jet(q); expected=cartesian_internal_rotation_metric(raw['coordinates_angstrom'],m,
        raw['tangents'],raw['second_derivatives'])
    qt=torch.tensor(q)
    fn=lambda z:internal_rotation_metric_torch(chart.geometry_torch,m,z)
    g,l=fn(qt); g1,l1=torch.func.jacfwd(fn)(qt)
    np.testing.assert_allclose(g.numpy(),expected['kinetic_cm'],atol=1e-9)
    np.testing.assert_allclose(l1.numpy(),expected['log_volume_gradient'],atol=1e-10)
    np.testing.assert_allclose(l.numpy(),.5*np.linalg.slogdet(expected['covariant_metric'])[1],atol=1e-12)


def test_flat_measure_scalar_matches_expanded_one_dimensional_connection():
    # G(q)=2+3q, log rho(q)=4q+5q^2/2 at q=0.
    assert flat_measure_scalar_cm([[2.]],[[[3.]]],[4.],[[5.]]) == pytest.approx(9.5)
