"""Checks independent of the fitted formaldehyde force constants."""
import importlib.util
from math import factorial
from pathlib import Path
import numpy as np

path=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031/inverse_coordinate_control.py'
spec=importlib.util.spec_from_file_location('inverse_coordinate_control',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_fractional_series_matches_known_binomial_coefficients():
    j=module.Jet(modes=2);a=j.constant(2.);a[1]=.3;a[2]=-.2
    actual=j.power(a,-.5)
    for i,(x,y) in enumerate(j.powers):
        n=int(x+y);factor=1.
        for k in range(n):factor*=(-.5-k)/(k+1)
        expected=2**(-.5-n)*factor*factorial(n)/factorial(int(x))/factorial(int(y))*.3**x*(-.2)**y
        np.testing.assert_allclose(actual[i],expected,atol=1e-15,rtol=1e-13)


def test_coordinate_jets_match_direct_geometry_through_fourth_order():
    xyz=np.array([[0.,0.,0.],[1.2,0.,0.],[-.5,.95,0.],[-.5,-.95,0.]])
    dx=np.random.default_rng(411).normal(size=(6,4,3))*.12
    jet,coefficients,scales=module.coordinate_jets(xyz,dx)
    direction=np.array([.2,-.4,.3,.7,-.1,.5])
    errors=[]
    for h in (.05,.025):
        q=h*direction
        monomials=np.prod(q[None,:]**jet.powers,axis=1)
        prediction=coefficients@monomials
        direct=module.values(xyz[None]+np.einsum('m,mac->ac',q,dx)[None],xyz,scales)[0]
        errors.append(np.max(abs(prediction-direct)))
    assert errors[0]<1e-6
    assert errors[1]<errors[0]/20
