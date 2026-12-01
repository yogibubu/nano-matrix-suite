"""Exact reduced responses, correlated penalties, bounds and joint uncertainty."""
from copy import deepcopy
import numpy as np
import pytest

from matrix_numerics.variable_projection import VariableProjection
from matrix_rovib import fit_native_spectral_profile
from pathlib import Path
import json
from matrix_rovib import read_lam_rotation_surface


def native_profile_configuration():
    root=Path(__file__).resolve().parents[1]
    surface=read_lam_rotation_surface(root/'docs/reports/lock_initial_assignment_20261020/surface.npz')
    return surface,json.loads((root/'examples/lock/spectral_profile_review/profile.json').read_text())


def separable_case(*,bounded=False,degenerate=False):
    t=np.linspace(-1,1,37);y=1.6*np.exp(.25*t)+.13+.015*np.cos(4*t)
    covariance=.03**2*(.8*np.eye(len(t))+.2*np.ones((len(t),len(t))))
    from matrix_numerics.least_squares import CovarianceWhitening
    white=CovarianceWhitening(np.full(len(t),.03),covariance)
    prior=CovarianceWhitening([.3,.5,.2],[[.09,.045,0.],[.045,.25,.025],[0.,.025,.04]])
    p=prior.apply(np.eye(3));mean=np.array([.2,1.5,.1])
    def linearize(x,linear,nonlinear):
        shape=np.exp(x[0]*t) if not degenerate else np.ones(len(t))
        response=t*shape if not degenerate else np.zeros(len(t))
        raw=np.column_stack([x[1]*response,shape,np.ones(len(t))])
        residual=np.r_[white.apply(x[1]*shape+x[2]-y),p@(x-mean)]
        j=np.vstack([white.apply(raw),p])
        mixed=np.zeros((len(residual),len(linear),len(nonlinear)))
        if len(nonlinear):mixed[:len(t),list(linear).index(1),0]=white.apply(response)
        if degenerate:return residual[:-3],j[:-3],mixed[:-3]
        return residual,j,mixed
    initial=np.array([.4,.6 if bounded else 1.,0.]);lo=np.array([-1.,.05,-2.]);hi=np.array([1.,.8 if bounded else 4.,2.])
    return VariableProjection(linearize,initial,[1,2],lo,hi),linearize


def test_exact_reduced_jacobian_with_nonzero_residual_and_correlated_qm():
    model,_=separable_case();point=np.array([.4]);state=model.evaluate(point)
    step=1e-6;numeric=(model.evaluate(point+step)['residual']-model.evaluate(point-step)['residual'])/(2*step)
    np.testing.assert_allclose(state['jacobian'][:,0],numeric,rtol=3e-7,atol=2e-7)
    assert np.linalg.norm(state['residual'])>1.
    # Dropping the residual-dependent term must differ for this nonstationary example.
    a=state['joint_jacobian'][:,[1,2]];b=state['joint_jacobian'][:,[0]]
    approximate=b-a@np.linalg.lstsq(a,b,rcond=None)[0]
    assert np.linalg.norm(state['jacobian']-approximate)>1e-3
    assert np.max(abs(state['linear_gradient']))<1e-9


def test_bound_active_set_response_and_linear_rank_guard():
    model,_=separable_case(bounded=True);state=model.evaluate([.4])
    assert state['active_linear_bounds'][0]==1 and state['values'][1]==pytest.approx(.8)
    h=1e-6;numeric=(model.evaluate([.4+h])['residual']-model.evaluate([.4-h])['residual'])/(2*h)
    np.testing.assert_allclose(state['jacobian'][:,0],numeric,rtol=2e-6,atol=1e-6)
    broken,_=separable_case(degenerate=True)
    with pytest.raises(ValueError,match='rank-deficient linear'):broken.evaluate([.4])


def correlated_request():
    surface,config=native_profile_configuration()
    # Correlate a physical QM predicate with an eliminated signal coefficient.
    config['fit_request']['variables'][0]['prior']={'value':.02,'sigma':.2}
    config['variables'][0]['prior']={'value':2.,'sigma':.4}
    config['fit_request']['prior_covariance']=[[.04,.032],[.032,.16]]
    config['fit_request']['predicates']=[{'path_pattern':'R.offset.1.*','value':.01,'sigma':.2},{'path':'profile.baseline','value':.03,'sigma':.1}]
    config['fit_request']['predicate_covariance']=[[.04,.006],[.006,.01]]
    # Native variable name is defined by the example, independent of its path.
    config['fit_request']['predicates'][0]['name']=config['fit_request']['variables'][1]['name']
    n=len(config['profile']['channels'])
    config['profile']['covariance']=(.002**2*(.9*np.eye(n)+.1*np.ones((n,n)))).tolist()
    config['max_nfev']=30
    return surface,config


def test_native_projected_and_joint_correlated_fits_and_full_covariance():
    surface,config=correlated_request()
    projected=fit_native_spectral_profile(surface,config)
    joint=fit_native_spectral_profile(surface,{**config,'variable_projection':False})
    assert projected['success'] and joint['success']
    assert projected['fit']['variable_projection']['nonlinear_dimension']==3
    assert projected['fit']['variable_projection']['full_dimension']==5
    np.testing.assert_allclose(projected['fit']['values'],joint['fit']['values'],rtol=1e-5,atol=3e-7)
    np.testing.assert_allclose(projected['fit']['parameter_covariance']['matrix'],joint['fit']['parameter_covariance']['matrix'],rtol=3e-5,atol=1e-10)
    cov=np.asarray(projected['fit']['parameter_covariance']['matrix'])
    assert cov.shape==(5,5) and np.any(abs(cov[:2,2:])>1e-12)
    assert projected['fit']['chi_square']<1e-7 and projected['fit']['rank']==5


def test_all_linear_native_profile_and_bound_covariance_scope():
    surface,config=native_profile_configuration()
    config=deepcopy(config);config['fit_request']['variables']=[]
    config['variables']=[v for v in config['variables'] if v['path']!='profile.gaussian_sigma_MHz']
    config['variables'][0]['upper']=1.95
    result=fit_native_spectral_profile(surface,config)
    assert result['success']
    vp=result['fit']['variable_projection']
    assert vp['nonlinear_dimension']==0 and vp['profile_evaluations']==1
    assert vp['linear_active_bounds'][0]==1
    assert result['fit']['parameter_covariance']['matrix'] is None
    assert result['fit']['parameter_covariance']['at_bounds'][0]
