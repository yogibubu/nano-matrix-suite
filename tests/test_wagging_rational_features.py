"""Finite-domain rational features extend the existing analytic E/G/H fitter."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest


def owner(tmp_path, monkeypatch):
    monkeypatch.setenv('FAM_CAMPAIGN_ROOT',str(tmp_path))
    path=Path(__file__).resolve().parents[1]/'benchmarks/formamide_se/fit_three_hydrogen_surface.py'
    spec=importlib.util.spec_from_file_location('finite_domain_fit_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_rational_analytic_derivatives_and_reference_jet(tmp_path,monkeypatch):
    fit=owner(tmp_path,monkeypatch)
    model=dict(dimension=1,powers=[[4],[6]],scale=[2.25],sample_extent_q=[2.25],
        reference_hessian_cm=[[159.5]],exponential_parameters=[.86],
        coefficients_cm=[200.,-10.],feature_family='rational')
    x=np.array([[-1.1],[0.],[1.1]]);h=1e-4
    actual=fit.evaluate(model,x)
    plus=fit.evaluate(model,x+h);minus=fit.evaluate(model,x-h)
    np.testing.assert_allclose((plus[0]-minus[0])/(2*h),actual[1],rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose((plus[1]-minus[1])/(2*h),actual[2],rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(actual[:,1],[0.,0.,159.5],atol=1e-12)
    np.testing.assert_allclose(actual[0,0],actual[0,2],atol=1e-12)
    with pytest.raises(ValueError,match='extrapolation'):
        fit.evaluate(model,np.array([[2.26]]))
    model['exponential_parameters']=[1.1]
    with pytest.raises(ValueError,match='pole'):
        fit.evaluate(model,np.array([[2.25]]))
