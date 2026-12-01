"""Bounded log-kernel interpolation uses invariant scalar switch weights."""
import numpy as np
import pytest
from matrix_architect.reaction_path_hessian_fit import blend_positive_native_hessians


def inputs():
    s=np.array([-.7,-.2,0.,.1,.4,.8]);h=np.array([[[2+x*x,.1*x],[.1*x,3+.3*x]] for x in s])
    return s,h


def test_exact_observations_positive_interiors_and_constant_exterior():
    s,h=inputs();fit=blend_positive_native_hessians(s,h,reference_index=2)
    for x,k in zip(s,h):np.testing.assert_allclose(fit.evaluate_position(x),k,atol=1e-13)
    for x in np.linspace(s[0],s[-1],151):assert np.linalg.eigvalsh(fit.evaluate_position(x)).min()>0
    np.testing.assert_allclose(fit.evaluate_position(-10),h[0],atol=1e-13)
    np.testing.assert_allclose(fit.evaluate_position(10),h[-1],atol=1e-13)
    for x in s:
        np.testing.assert_allclose((fit.evaluate_position(x+1e-5)-fit.evaluate_position(x-1e-5))/2e-5,0.,atol=1e-7)


def test_arbitrary_rotations_do_not_change_blend():
    s,h=inputs();theta=.37;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    a=blend_positive_native_hessians(s,h,reference_index=2)
    b=blend_positive_native_hessians(s,np.array([r@k@r.T for k in h]),reference_index=2)
    for x in np.linspace(-1.,1.,29):np.testing.assert_allclose(b.evaluate_position(x),r@a.evaluate_position(x)@r.T,atol=2e-13)


def test_negative_observation_is_never_repaired():
    s,h=inputs();h[0,0,0]=-1.
    with pytest.raises(ValueError,match='no curvature clipping'):blend_positive_native_hessians(s,h,reference_index=2)
