"""The rational response uses exactly five off-saddle observations and TS."""
import numpy as np
import pytest
from matrix_architect.reaction_path_hessian_fit import rational_positive_native_hessians


def data():
    s=np.array([-.5,-.15,-.05,0.,.15,.5]);h=np.array([[[2+u*u,.1*u],[.1*u,3+.3*u]] for u in s])
    return s,h


def test_all_six_kernels_exact_positive_between_and_saturated_outside():
    s,h=data();fit=rational_positive_native_hessians(s,h,reference_index=3)
    assert fit.report['rational_degree']==3<len(s)-1
    for u,k in zip(s,h):np.testing.assert_allclose(fit.evaluate_position(u),k,atol=2e-13)
    for u in np.linspace(s[0],s[-1],401):assert np.linalg.eigvalsh(fit.evaluate_position(u)).min()>0
    np.testing.assert_allclose(fit.evaluate_position(-10.),h[0],atol=2e-13)
    np.testing.assert_allclose(fit.evaluate_position(10.),h[-1],atol=2e-13)


def test_covariance_in_common_transverse_frame():
    s,h=data();theta=.7;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    a=rational_positive_native_hessians(s,h,reference_index=3)
    b=rational_positive_native_hessians(s,np.array([r@k@r.T for k in h]),reference_index=3)
    for u in np.linspace(-.5,.5,31):np.testing.assert_allclose(b.evaluate_position(u),r@a.evaluate_position(u)@r.T,atol=2e-13)


def test_no_silent_acquisition_budget_change():
    s,h=data()
    with pytest.raises(ValueError,match='five off-saddle'):
        rational_positive_native_hessians(s[:-1],h[:-1],reference_index=3)


def test_barycentric_formula_matches_independent_reference():
    import scipy.interpolate as interpolation
    if not hasattr(interpolation,'FloaterHormannInterpolator'):pytest.skip('independent reference requires recent SciPy')
    from scipy.linalg import expm
    s,h=data();fit=rational_positive_native_hessians(s,h,reference_index=3)
    independent=interpolation.FloaterHormannInterpolator(fit.positions,fit.logarithms,d=3)
    for u in np.linspace(-.5,.5,71):
        expected=fit.reference_half@expm(independent(u))@fit.reference_half
        np.testing.assert_allclose(fit.evaluate_position(u),expected,atol=2e-13)
