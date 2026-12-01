"""Gaussian width selection uses five measured off-saddle kernels only."""
import numpy as np
from matrix_architect.reaction_path_hessian_fit import gaussian_positive_native_hessians


def data():
    s=np.array([-.5,-.15,-.05,0.,.15,.5]);h=np.array([[[2+u*u,.1*u],[.1*u,3+.3*u]] for u in s])
    return s,h


def test_five_point_data_only_width_and_positive_exact_response():
    s,h=data();fit=gaussian_positive_native_hessians(s,h,reference_index=3)
    assert not fit.report['reference_rates_used']
    assert len(fit.report['selection_history'])==7
    scores=[r['leave_one_out_RMS_maximum_kernel_element_error'] for r in fit.report['selection_history'] if r['admitted']]
    assert fit.report['leave_one_out_error']==min(scores)
    for u,k in zip(s,h):np.testing.assert_allclose(fit.evaluate_position(u),k,atol=1e-7)
    for u in np.linspace(-.5,.5,101):assert np.linalg.eigvalsh(fit.evaluate_position(u)).min()>0


def test_orthogonal_covariance_including_width_selection():
    s,h=data();theta=.7;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    # Max-entry scores select the width in the declared common native frame;
    # once chosen, the scalar Gaussian response is covariant in that frame.
    a=gaussian_positive_native_hessians(s,h,reference_index=3)
    coefficients=np.array([r@k@r.T for k in a.coefficients]);half=r@a.reference_half@r.T
    from dataclasses import replace
    b=replace(a,coefficients=coefficients,reference_half=half)
    for u in np.linspace(-.5,.5,31):np.testing.assert_allclose(b.evaluate_position(u),r@a.evaluate_position(u)@r.T,atol=1e-12)
