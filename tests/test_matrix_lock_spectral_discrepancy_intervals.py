from copy import deepcopy
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib.spectral_discrepancy_intervals import (
    spectral_discrepancy_intervals,spectroscopic_discrepancy_features,
)


def example():
    x=np.linspace(0,4,9)[:,None];r=.4*np.sin(x[:,0])+1.
    known=.002*np.eye(9)+.001*np.ones((9,9))
    return x,r,known,np.full(9,100.)


def test_calibration_never_reads_validation_responses_and_preserves_physics():
    x,r,c,y=example();keys=np.arange(9)
    a=spectral_discrepancy_intervals(x,r,c,y,calibration_indices=[0,2,4,6,8],
        validation_indices=[1,3,5,7],block_keys=keys,numerical_envelope_MHz=np.full(9,.001))
    other=r.copy();other[[1,3,5,7]]+=100
    b=spectral_discrepancy_intervals(x,other,c,y,calibration_indices=[0,2,4,6,8],
        validation_indices=[1,3,5,7],block_keys=keys,numerical_envelope_MHz=np.full(9,.001))
    assert a['model_discrepancy_variance_MHz2']==b['model_discrepancy_variance_MHz2']
    np.testing.assert_array_equal(a['conditional_residual_mean_MHz'],b['conditional_residual_mean_MHz'])
    np.testing.assert_array_equal(a['conditional_intervals_MHz'],b['conditional_intervals_MHz'])
    np.testing.assert_array_equal(a['physical_predictions_MHz'],y)
    assert not a['physical_predictions_corrected'] and not a['coverage_guaranteed']
    assert a['validation']['status']=='retrospective'
    assert a['validation']['physical_centered_conditional_coverage_all']>b['validation']['physical_centered_conditional_coverage_all']


def test_joint_conditioning_keeps_parameter_discrepancy_cross_covariance():
    x,r,c,y=example()
    report=spectral_discrepancy_intervals(x,r,c,y,calibration_indices=[0,2,4,6,8],
        block_keys=np.arange(9),return_covariance=True)
    parts=[np.array(report[k]) for k in ['conditional_known_covariance_MHz2','conditional_model_covariance_MHz2','conditional_known_model_cross_covariance_MHz2']]
    np.testing.assert_allclose(sum(parts),report['conditional_covariance_MHz2'],atol=1e-12)
    assert np.max(abs(parts[-1]))>1e-7
    assert np.min(np.linalg.eigvalsh(report['conditional_covariance_MHz2']))>-1e-10
    np.testing.assert_allclose(np.array(report['model_error_conditional_mean_MHz'])+report['known_error_conditional_mean_MHz'],report['conditional_residual_mean_MHz'],atol=1e-12)


def test_extrapolation_and_finite_block_sample_limits_are_not_hidden():
    x=np.array([[0.,0.],[1.,1.],[2.,2.],[1.,0.],[1.,1.]])
    report=spectral_discrepancy_intervals(x,[1.,1.2,1.4,np.nan,np.nan],.01*np.eye(5),np.ones(5),
        calibration_indices=[0,1,2],block_keys=np.arange(5),groups=['a','a','a','a','new'])
    assert report['support_reasons'][3]=='outside_calibration_convex_support'
    assert report['support_reasons'][4]=='unseen_transition_family'
    assert report['supported_intervals_MHz'][3:] == [None,None]
    assert report['block_score_intervals_MHz'] is None
    assert report['block_calibration']['minimum_blocks_for_finite_interval']==19
    assert not report['complete']


def test_block_order_statistic_uses_no_interpolated_small_sample_quantile():
    x=np.arange(20)[:,None]
    report=spectral_discrepancy_intervals(x,np.arange(1,21),np.eye(20),np.zeros(20),
        calibration_indices=list(range(19)),validation_indices=[19],block_keys=np.arange(20))
    assert report['block_calibration']['finite_interval_available']
    assert report['block_calibration']['order_statistic']==19
    assert report['block_calibration']['quantile']==19
    assert report['block_score_intervals_MHz'][19]==[-19.,19.]


def test_row_block_memory_and_index_guards():
    x,r,c,y=example()
    for kwargs in [dict(calibration_indices=[0,1,2],validation_indices=[2]),
                   dict(calibration_indices=[0.,1.,2.]),
                   dict(calibration_indices=[0,1,2],training_indices=[2])]:
        with pytest.raises(ValueError):spectral_discrepancy_intervals(x,r,c,y,block_keys=np.arange(9),**kwargs)
    with pytest.raises(ValueError,match='blocks'):
        spectral_discrepancy_intervals(x,r,c,y,calibration_indices=[0,1,2],validation_indices=[3],block_keys=['shared']*9)
    with pytest.raises(MemoryError):
        spectral_discrepancy_intervals(x,r,c,y,calibration_indices=[0,1,2],block_keys=np.arange(9),memory_budget_bytes=1)


def test_features_and_native_fit_attachment_are_general():
    from matrix_rovib import api
    assert api.spectral_discrepancy_intervals is spectral_discrepancy_intervals
    obs=[dict(lower=dict(N=1,K=0,v=0),upper=dict(N=2,K=1,v=0))]
    with pytest.raises(ValueError,match='explicit'):
        spectroscopic_discrepancy_features([dict(components=[])])
    described=spectroscopic_discrepancy_features(obs)
    assert described['block_keys'].tolist()==['Jmax=2'] and 'upper.Kc' in described['unavailable_features']
    multi=spectroscopic_discrepancy_features([dict(obs[0],system='a'),dict(obs[0],system='b')])
    assert multi['groups'][0]!=multi['groups'][1] and multi['block_keys'][0]!=multi['block_keys'][1]
    from matrix_rovib import fit_global_lam_spectra
    systems,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_joint_parallel.py')))['problem']()
    local=request['datasets'][0]['request'];seed=deepcopy(local['observations'][0])
    for i in range(6):
        row=deepcopy(seed);row.update(role='validation',frequency_MHz=seed['frequency_MHz']+.02*np.sin(i/3))
        local['observations'].append(row)
    n=sum(len(d['request']['observations']) for d in request['datasets'])
    flat=[o for d in request['datasets'] for o in d['request']['observations']]
    keys=['fit' if o.get('role','training')=='training' else f'held-{i}' for i,o in enumerate(flat)]
    request['structured_discrepancy']=dict(features=np.arange(n)[:,None].tolist(),groups=['all']*n,
        block_keys=keys,lengthscales=[3.],
        calibration_indices=[2,3,4,5],validation_indices=[6,7],intervals=dict(validation_status='retrospective'))
    fit=fit_global_lam_spectra(systems,request)
    assert fit['success'] and fit['structured_discrepancy']['validation']['count']==2
    assert fit['structured_discrepancy']['original_calibration_indices']==[2,3,4,5]
