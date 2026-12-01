import numpy as np
import pytest
from matrix_smith.constrained_profile import constrained_profile_derivative


def test_changing_coefficients_and_targets_both_enter_profile_derivative():
    t=.4;y=.3;lam=1.7;x=np.array([[t*t-t*y,y,0.]])
    values=lambda a,z:np.array([z[0,0]+a*z[0,1]-a*a])
    jac=lambda a,z:np.array([[1.,a,0.]])
    g=lam*jac(t,x)[0]
    result=constrained_profile_derivative(values,jac,t,x,g,[2.])
    assert result['energy_derivative']==pytest.approx(lam*(2*t-y),abs=1.e-11)
    assert result['mass_weighted_tangent_gradient_norm']<1.e-14
    assert result['derivative_step_difference']<1.e-11


def test_unrelaxed_tangent_force_is_reported():
    x=np.zeros((1,3));g=np.array([2.,3.,0.])
    result=constrained_profile_derivative(lambda a,z:np.array([z[0,0]-a]),
        lambda a,z:np.array([[1.,0.,0.]]),0.,x,g,[1.])
    assert result['energy_derivative']==pytest.approx(2.)
    assert result['mass_weighted_tangent_gradient_norm']==pytest.approx(3.)
