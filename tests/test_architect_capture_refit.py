"""Isolated qualification of the new ARCHITECT owner; no native backend needed."""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest

source=Path(__file__).resolve().parents[1]/'packages/matrix-architect/src/matrix_architect/capture_refit.py'
spec=importlib.util.spec_from_file_location('_architect_capture_refit_qualification',source)
owner=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=owner
spec.loader.exec_module(owner)


def prior(radius,features):
    coefficient=2000*(1+.2*features[1])
    return np.array([-coefficient/radius**3,3*coefficient/radius**4,-12*coefficient/radius**5])


def test_five_node_fit_preserves_anisotropic_prior_tail_and_independent_validation():
    radii=owner.fixed_inverse_power_radii(3,8,power=6,count=5)
    sample_r=np.repeat(radii,2)
    features=np.tile([[1.,-.5],[1.,.8]],(5,1))
    exponents=np.array([.4,.8])
    coefficients=np.array([[4.,-2.],[.5,1.]])
    target=[]
    for radius,angular in zip(sample_r,features):
        basis=np.exp(-exponents*(radius-3))
        target.append(prior(radius,angular)+np.array([sum((angular@coefficients)*basis*(-exponents)**order) for order in range(3)]))
    fit=owner.fit_capture_refit(prior,sample_r,features,target,validation_indices=[4,5],
        provenance='synthetic exact finite-basis qualification',exponents_per_angstrom=exponents,
        tolerances=(1e-8,1e-8,1e-8))
    assert fit.qualification['qualified']
    np.testing.assert_allclose(fit.coefficients_cm,coefficients,atol=1e-9)
    np.testing.assert_allclose(fit.jets(200,[1,.4]),prior(200,[1,.4]),atol=1e-25)
    assert fit.qualification['new_source_evaluations']==0
    assert fit.qualification['validation_indices']==[4,5]


def test_underidentified_angular_fit_is_rejected():
    radii=np.arange(3.,8.)
    features=np.ones((5,2))
    with pytest.raises(ValueError,match='underdetermined'):
        owner.fit_capture_refit(prior,radii,features,[prior(r,a) for r,a in zip(radii,features)],
                                 validation_indices=[2],provenance='synthetic')


def test_radial_budget_is_fixed_at_no_more_than_five_nodes():
    with pytest.raises(ValueError,match='three to five'):
        owner.fixed_inverse_power_radii(3,8,power=6,count=25)
